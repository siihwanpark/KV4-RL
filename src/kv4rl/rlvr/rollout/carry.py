"""Partial-rollout carry pool: prompt groups whose members resume across iterations under a staleness bound."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class CarryMember:
    generated_ids: Tensor                    # CPU int64, may be empty
    spans: list[tuple[int, int]]             # (start_tok_offset, gen_iter) per generation leg;
                                             # token-level staleness is computed from it
    complete: bool
    logprobs: Tensor | None = None           # behavior logprobs aligned with generated_ids


@dataclass
class CarryGroup:
    prompt: str
    ground_truth: str
    prompt_ids: Tensor                       # CPU int64, the original prompt boundary
    born_iter: int
    members: list[CarryMember]


@dataclass
class Submission:
    """One resume request: ``prompt + generated`` as a CPU int64 tensor, with the remaining budget."""
    group_idx: int
    member_idx: int
    tokens: Tensor
    budget: int


def _staleness_stats(popped: list[CarryGroup], iter_idx: int, max_staleness: int) -> dict:
    """Token-age stats of the popped groups; the single home of the hard staleness-bound assert."""
    wsum = 0
    count = 0
    max_age = 0
    for g in popped:
        for m in g.members:
            total = int(m.generated_ids.numel())
            for si, (start, gen_iter) in enumerate(m.spans):
                end = m.spans[si + 1][0] if si + 1 < len(m.spans) else total
                w = end - start
                if w <= 0:
                    continue
                age = iter_idx - gen_iter
                wsum += age * w
                count += w
                if age > max_age:
                    max_age = age
    assert max_age <= max_staleness, (
        f"staleness bound violated: token age {max_age} > eta {max_staleness} "
        f"(protected forcing or oldest-first selection broken)"
    )
    return {
        "staleness_mean": (wsum / count) if count else 0.0,
        "staleness_max": float(max_age),
        "forced_groups": sum(1 for g in popped if iter_idx - g.born_iter >= max_staleness),
    }


class CarryPool:
    """In-flight prompt groups between iterations. ``groups`` stays in born order, so oldest-first is a
    front scan; indices are stable within one collect (admit, submit, absorb, then pop)."""

    def __init__(self, num_generations: int, max_response_length: int):
        self.G = num_generations
        self.max_response = max_response_length
        self.groups: list[CarryGroup] = []
        # Tokens absorbed since the last pop, i.e. what this iteration generated (popped rows also
        # carry older legs). Not checkpointed.
        self.generated_tokens = 0

    @property
    def size(self) -> int:
        return len(self.groups)

    def admit_fresh(
        self, prompts: list[str], ground_truths: list[str],
        prompt_token_lists: list[list[int]], iter_idx: int,
    ) -> None:
        for p, gt, ids in zip(prompts, ground_truths, prompt_token_lists):
            self.groups.append(CarryGroup(
                prompt=p, ground_truth=gt,
                prompt_ids=torch.tensor(ids, dtype=torch.int64),
                born_iter=iter_idx,
                members=[
                    CarryMember(
                        generated_ids=torch.empty(0, dtype=torch.int64), spans=[], complete=False,
                    )
                    for _ in range(self.G)
                ],
            ))

    def pending_submissions(self) -> list[Submission]:
        """Every incomplete member as a resume request. Side effect: a member with no budget left is
        marked complete here and never reaches the engine."""
        subs: list[Submission] = []
        for gi, g in enumerate(self.groups):
            for mi, m in enumerate(g.members):
                if m.complete:
                    continue
                remaining = self.max_response - int(m.generated_ids.numel())
                if remaining <= 0:
                    m.complete = True
                    continue
                subs.append(Submission(
                    gi, mi, torch.cat([g.prompt_ids, m.generated_ids]), remaining,
                ))
        return subs

    def make_stop_condition(self, subs: list[Submission], quota: int, iter_idx: int,
                            max_staleness: int):
        """Engine stop closure: ``complete groups >= quota`` and no protected (age >= max_staleness) group
        pending. Sequences map back by ``seq_id``, which the engine sets to the submission index."""
        remaining: dict[int, int] = {}
        for s in subs:
            remaining[s.group_idx] = remaining.get(s.group_idx, 0) + 1
        complete = sum(1 for gi in range(len(self.groups)) if gi not in remaining)
        protected_pending = {
            gi for gi in remaining
            if iter_idx - self.groups[gi].born_iter >= max_staleness
        }
        sub_group = [s.group_idx for s in subs]
        state = {"seen": 0, "complete": complete}

        def stop(done: list) -> bool:
            for seq in done[state["seen"]:]:
                gi = sub_group[seq.seq_id]
                remaining[gi] -= 1
                if remaining[gi] == 0:
                    state["complete"] += 1
                    protected_pending.discard(gi)
            state["seen"] = len(done)
            return state["complete"] >= quota and not protected_pending

        return stop

    def absorb(
        self, subs: list[Submission], new_token_lists: list[Tensor],
        complete_flags: list[bool], iter_idx: int,
        new_logprobs: list[Tensor] | None = None,
    ) -> None:
        """Append each submission's new tokens (and behavior logprobs) to its member as one ledger leg."""
        for i, (s, new, done) in enumerate(
            zip(subs, new_token_lists, complete_flags, strict=True)
        ):
            m = self.groups[s.group_idx].members[s.member_idx]
            if new.numel():
                m.spans.append((int(m.generated_ids.numel()), iter_idx))
                self.generated_tokens += int(new.numel())
                m.generated_ids = torch.cat([m.generated_ids, new.to(torch.int64)])
                if new_logprobs is not None:
                    prev = (
                        m.logprobs if m.logprobs is not None
                        else torch.empty(0, dtype=torch.float32)
                    )
                    m.logprobs = torch.cat([prev, new_logprobs[i]])
            m.complete = bool(done)

    def take_generated_tokens(self) -> int:
        """Read and reset the per-iteration generated-token counter. Called where stats are published,
        so a collect that returns early keeps its count."""
        n, self.generated_tokens = self.generated_tokens, 0
        return n

    def pop_ready(
        self, quota: int, iter_idx: int, max_staleness: int,
    ) -> tuple[list[CarryGroup], dict]:
        """Pop up to ``quota`` complete groups oldest-first, so forced (protected) groups train this iteration."""
        ready_idx = [gi for gi, g in enumerate(self.groups)
                     if all(m.complete for m in g.members)][:quota]
        popped = [self.groups[gi] for gi in ready_idx]
        for gi in reversed(ready_idx):
            del self.groups[gi]
        stats = _staleness_stats(popped, iter_idx, max_staleness)
        stats["waiting_groups"] = sum(
            1 for g in self.groups if all(m.complete for m in g.members)
        )
        stats["pool_groups"] = len(self.groups)
        return popped, stats

    def state_dict(self) -> dict:
        """Per-rank checkpoint payload of CPU tensors and scalars; ``G`` is kept for the restore-side check."""
        return {
            "G": self.G,
            "groups": [
                {
                    "prompt": g.prompt, "ground_truth": g.ground_truth,
                    "prompt_ids": g.prompt_ids, "born_iter": g.born_iter,
                    "members": [
                        {"generated_ids": m.generated_ids, "spans": list(m.spans),
                         "complete": m.complete, "logprobs": m.logprobs}
                        for m in g.members
                    ],
                }
                for g in self.groups
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        """Inverse of :meth:`state_dict`; ``born_iter`` stays absolute because training resumes at the saved iteration."""
        assert state["G"] == self.G, (state["G"], self.G)
        self.groups = [
            CarryGroup(
                prompt=g["prompt"], ground_truth=g["ground_truth"],
                prompt_ids=g["prompt_ids"], born_iter=g["born_iter"],
                members=[
                    CarryMember(generated_ids=m["generated_ids"],
                                spans=[tuple(s) for s in m["spans"]],
                                complete=m["complete"], logprobs=m["logprobs"])
                    for m in g["members"]
                ],
            )
            for g in state["groups"]
        ]


class SpreadStopCoordinator:
    """Cross-rank quota stop for spread-G partial rollout, where a group is complete only when every rank's
    share is. Share bitmaps MIN-reduce every ``check_every`` steps so all ranks stop on the same round."""

    def __init__(self, pool: CarryPool, subs: list[Submission], quota: int, iter_idx: int,
                 max_staleness: int, allreduce_min, allreduce_min_async,
                 check_every: int = 32):
        self.pool = pool
        self.quota = quota
        self.allreduce_min = allreduce_min
        # At most one outstanding async round, harvested before the next post, keeps every rank's
        # collective sequence identical; the verdict lands one round late.
        self.allreduce_min_async = allreduce_min_async
        self.check_every = check_every
        n = pool.size
        self.remaining = [0] * n
        for s in subs:
            self.remaining[s.group_idx] += 1
        self.local = torch.tensor(
            [int(self.remaining[g] == 0) for g in range(n)], dtype=torch.int32)
        self.protected = [
            g for g in range(n) if iter_idx - pool.groups[g].born_iter >= max_staleness
        ]
        self.sub_group = [s.group_idx for s in subs]
        self.global_bitmap: Tensor | None = None
        self._seen = 0
        self._calls = 0
        self._stopped = False
        self._pending: tuple | None = None      # (work, buf) of the outstanding async round

    def _evaluate(self, reduced: Tensor) -> bool:
        self.global_bitmap = reduced
        done = int(reduced.sum())
        prot_ok = all(bool(reduced[g]) for g in self.protected)
        return done >= self.quota and prot_ok

    def _verdict(self) -> bool:
        return self._evaluate(self.allreduce_min(self.local.clone()))

    def step_check(self, completed: list) -> bool:
        """Engine stop_condition: fold completions into the local bitmap and, every ``check_every`` calls,
        harvest the outstanding round and post the next. Sticky once stopped."""
        if self._stopped:
            return True
        for seq in completed[self._seen:]:
            g = self.sub_group[seq.seq_id]
            self.remaining[g] -= 1
            if self.remaining[g] == 0:
                self.local[g] = 1
        self._seen = len(completed)
        self._calls += 1
        if self._calls % self.check_every:
            return False
        if self._pending is not None:
            work, buf = self._pending
            # Always wait, never poll is_completed(): a wall-clock poll could split the verdict between
            # lockstep tp-peers and deadlock the TP all-reduce.
            work.wait()
            self._pending = None
            if self._evaluate(buf):
                self._stopped = True
                return True
        buf = self.local.clone()
        self._pending = (self.allreduce_min_async(buf), buf)
        return False

    def settle(self) -> Tensor:
        """After the engine returns and ``absorb`` ran: fold final member states, then join rounds until the
        verdict. Every rank ends here with the same one-outstanding discipline, so collective sequences match."""
        for g, grp in enumerate(self.pool.groups):
            if all(m.complete for m in grp.members):
                self.local[g] = 1
        if self._pending is not None:
            work, buf = self._pending
            work.wait()
            self._pending = None
            if self._evaluate(buf):
                self._stopped = True
        while not self._stopped:
            self._stopped = self._verdict()
        return self.global_bitmap

    def pop_ready_global(self, iter_idx: int, max_staleness: int) -> tuple[list[CarryGroup], dict]:
        """Oldest-first selection against the settled global bitmap; identical on every rank, which keeps
        the gathered batch block-aligned for ``deinterleave_spread_g``."""
        bm = self.global_bitmap
        ready_idx = [g for g in range(len(bm)) if bm[g]][: self.quota]
        pool = self.pool
        popped = [pool.groups[g] for g in ready_idx]
        for g in reversed(ready_idx):
            del pool.groups[g]
        stats = _staleness_stats(popped, iter_idx, max_staleness)
        stats["waiting_groups"] = int(bm.sum()) - len(popped)
        stats["pool_groups"] = len(pool.groups)
        return popped, stats
