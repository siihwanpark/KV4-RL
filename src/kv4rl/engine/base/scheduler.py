"""Continuous-batching scheduler: admission, preemption and finish decisions the Runner applies."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence as TSeq
from dataclasses import dataclass, field
from typing import Deque

from .sequence import Sequence, Status


__all__ = ["DEFAULT_MAX_NUM_BATCHED_TOKENS", "Scheduler", "StepSchedule"]

# Tokens one step may carry, prefill chunks and decode rows together; module-level because the
# Engine sizes the model against it before a Scheduler exists.
DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192


@dataclass
class StepSchedule:
    """One step's plan over the post-preempt layout: survivors compact via ``finish_perm``, then admits append.
    ``all_decode`` marks the graph-eligible uniform decode step (no preempt, no admit, every slot DECODE)."""
    num_scheduled: list[int]         # tokens per post-preempt slot: decode=1, mid-prefill chunk>=1, deferred=0
    admit_seqs: list                 # list[Sequence], each placed in admit_slots[j]
    admit_slots: list[int]
    all_decode: bool
    preempt_slots: list[int] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(self.num_scheduled)


class Scheduler:
    """Page-budget-aware admission; ``schedule_step`` and ``finish_perm`` are pure decisions.
    Admission spends only pages left after the running set's decode growth, minus one request's watermark."""

    def __init__(
        self,
        max_num_seqs: int,
        device,
        page_table,
        tail_bucket_sizes: TSeq[int] = (),
        max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    ):
        self.max_num_seqs = max_num_seqs
        self.device = device
        self.page_table = page_table
        self.page_size = page_table.page_size
        # Shared per-step token budget: decode debits 1, a prefill chunk debits its length.
        self.max_num_batched_tokens = max_num_batched_tokens

        self._waiting: Deque[Sequence] = deque()
        self._completed: list[Sequence] = []
        # Pages held free at admission so a just-admitted seq can grow without forcing a preempt.
        self._admission_watermark: int = page_table.max_num_pages_per_request

        # Cached steady all-decode plan, replayed while membership holds; every lifecycle mutator and
        # any non-all-decode plan clear it.
        self._steady: StepSchedule | None = None

    def reset(self, sequences: TSeq[Sequence]) -> None:
        """Queue a fresh batch of sequences for generation."""
        self._waiting = deque(sequences)
        self._completed = []
        self._steady = None

    @property
    def completed(self) -> list[Sequence]:
        return self._completed

    def schedule_step(self, slot_table) -> StepSchedule:
        """Plan preempts, per-slot token counts and admits under the token and page budgets, mutating nothing.
        Prefill chunks and admits only spend pages left after decode growth; an unfittable chunk raises."""
        n_active = slot_table.n_active
        active = slot_table.seqs
        # Replay the cached plan while no admit is possible (nothing waits or every slot is full).
        slots_full = n_active >= self.max_num_seqs
        if (self._steady is not None
                and (not self._waiting or slots_full)
                and self.page_table.free_count >= n_active + self._admission_watermark):
            return self._steady

        cachelens = self.page_table.cachelens_cpu.tolist()

        preempt_slots, free_pages = self._preempt_to_fit(active, n_active, cachelens)
        sched = self._plan_with_preempts(slot_table, active, cachelens, preempt_slots, free_pages)
        # A 0-token plan would stall forever: preempt one more least-progress slot until a chunk fits.
        while sched.total_tokens == 0 and not sched.admit_seqs and n_active - len(preempt_slots) > 1:
            preempt_slots = self._add_forward_progress_victim(active, n_active, preempt_slots)
            free_pages = self._free_pages_after(cachelens, preempt_slots)
            sched = self._plan_with_preempts(slot_table, active, cachelens, preempt_slots, free_pages)
        # Still no progress with everything else evicted: one prefill chunk exceeds the pool.
        if sched.total_tokens == 0 and not sched.admit_seqs and (n_active > 0 or self._waiting):
            raise RuntimeError(
                "KV exhaustion: no token can be scheduled and no slot can be freed — a single "
                f"prefill chunk does not fit even after preempting every other sequence "
                f"(free_count={self.page_table.free_count}, n_active={n_active}, "
                f"waiting={len(self._waiting)}). Lower max_response_length, train_batch_size / "
                "num_generations / rollout_oversubscribe (which set max_num_seqs) or "
                "vram_auto_calibration_margin, or add GPUs."
            )
        # Cache only a steady plan (every active slot DECODE); any other plan will change membership
        # or a slot's phase, so it clears the cache.
        self._steady = (
            sched if sched.all_decode and all(active[i].status == Status.DECODE for i in range(n_active))
            else None
        )
        return sched

    def _plan_with_preempts(
        self, slot_table, active: list, cachelens: list[int],
        preempt_slots: list[int], free_pages: int,
    ) -> StepSchedule:
        """Per-survivor token counts and admits over the post-preempt layout."""
        n_active = slot_table.n_active
        survivors = self.finish_perm(n_active, preempt_slots)

        # Reserve decode rows before prefill chunks: decode tokens are mandatory, so spending them in
        # slot order after a budget-saturating chunk would overrun the budget.
        n_decode = sum(1 for old in survivors if active[old].status == Status.DECODE)
        token_budget = self.max_num_batched_tokens - n_decode
        # Pages prefill/admit may spend; non-negative because ``_preempt_to_fit`` made decode growth fit.
        surplus_pages = free_pages - sum(
            self._decode_growth(active[old], cachelens[old]) for old in survivors
        )

        num_scheduled = [0] * len(survivors)
        for i, old in enumerate(survivors):
            seq = active[old]
            if seq.status == Status.DECODE:
                num_scheduled[i] = 1          # already reserved above
                continue
            remaining = seq.prompt_len - seq.num_prefilled_tokens
            page_cap = self._max_tokens_for_pages(cachelens[old], surplus_pages)
            chunk = max(0, min(remaining, token_budget, page_cap))
            num_scheduled[i] = chunk
            token_budget -= chunk
            surplus_pages -= self._growth(cachelens[old], chunk)

        admit_seqs, admit_slots, admit_chunks = self._admit_with_budget(
            slot_table, survivors, token_budget, surplus_pages,
        )
        num_scheduled.extend(admit_chunks)

        # ``all_decode`` gates the decode-graph path; count == 1 alone also matches a capped prefill chunk.
        all_decode = (
            not preempt_slots and not admit_seqs
            and all(c == 1 for c in num_scheduled)
            and all(active[i].status == Status.DECODE for i in range(n_active))
        )
        return StepSchedule(num_scheduled, admit_seqs, admit_slots, all_decode, sorted(preempt_slots))

    def _add_forward_progress_victim(
        self, active: list, n_active: int, preempt_slots: list[int],
    ) -> list[int]:
        """Append the least-progress not-yet-preempted slot, in ``_preempt_to_fit``'s victim order."""
        chosen = set(preempt_slots)
        order = sorted(
            (s for s in range(n_active) if s not in chosen),
            key=lambda s: (active[s].num_generated_tokens, -s),
        )
        return preempt_slots + [order[0]]

    def _free_pages_after(self, cachelens: list[int], preempt_slots: list[int]) -> int:
        """Free-list count after evicting ``preempt_slots``; each victim frees ``pages - 1``."""
        free_pages = self.page_table.free_count
        for slot in preempt_slots:
            free_pages += self._num_pages_for(cachelens[slot]) - 1
        return free_pages

    def _preempt_to_fit(
        self, active: list, n_active: int, cachelens: list[int],
    ) -> tuple[list[int], int]:
        """Evict fewest-generated slots until survivors' decode growth fits; return ``(slots, free_pages)``.
        The last active slot is never preempted: if its growth still cannot fit, raise."""
        free_pages = self.page_table.free_count
        # Decode grows each slot by at most one page, so this bound already rules out any preempt.
        if free_pages >= n_active + self._admission_watermark:
            return [], free_pages
        demand = sum(self._decode_growth(active[i], cachelens[i]) for i in range(n_active))
        deficit = demand - free_pages
        if deficit <= 0:
            return [], free_pages

        # Least recompute lost first; slot index is not age after swap-remove, so ties go to the highest.
        order = sorted(range(n_active), key=lambda s: (active[s].num_generated_tokens, -s))
        preempt: list[int] = []
        for slot in order:
            if deficit <= 0 or n_active - len(preempt) <= 1:    # keep at least one active slot
                break
            pages = self._num_pages_for(cachelens[slot])
            relief = self._decode_growth(active[slot], cachelens[slot]) + (pages - 1)
            preempt.append(slot)
            free_pages += pages - 1
            deficit -= relief
        if deficit > 0:
            raise RuntimeError(
                "KV exhaustion: one decode step's page growth exceeds the whole pool even after "
                f"preempting every other sequence (free_count={self.page_table.free_count}, "
                f"demand={demand}). Lower max_response_length, train_batch_size / num_generations / "
                "rollout_oversubscribe (which set max_num_seqs) or vram_auto_calibration_margin, "
                "or add GPUs."
            )
        return sorted(preempt), free_pages

    def _admit_with_budget(
        self, slot_table, survivors: list[int], token_budget: int, surplus_pages: int,
    ) -> tuple[list[Sequence], list[int], list[int]]:
        """Admit waiting seqs into the post-preempt free slots ``[len(survivors), max_num_seqs)``.
        First-chunk pages debit ``surplus_pages`` (less the watermark while any survivor runs)."""
        k = len(survivors)
        free_slots = list(range(k, self.max_num_seqs))
        if not free_slots or not self._waiting or token_budget <= 0:
            return [], [], []

        has_running = k > 0
        if has_running:
            surplus_pages -= self._admission_watermark

        seqs: list[Sequence] = []
        slots: list[int] = []
        chunks: list[int] = []
        free = iter(free_slots)
        for seq in self._waiting:
            if token_budget <= 0:
                break
            grow = self._num_pages_for(seq.prompt_len) - 1     # first chunk's pages beyond the baseline
            if grow > surplus_pages:
                break
            slot = next(free, None)
            if slot is None:
                break
            chunk = min(seq.prompt_len, token_budget)
            seqs.append(seq)
            slots.append(slot)
            chunks.append(chunk)
            surplus_pages -= grow
            token_budget -= chunk
        return seqs, slots, chunks

    def finish_perm(self, n_active: int, finished: list[int]) -> list[int]:
        """Swap-remove permutation: ``perm[i]`` is the old slot of new slot ``i``, and ``perm[i] >= i``.
        Head holes are filled from the tail, last survivor first; both condense calls receive it."""
        fin = set(finished)
        k = n_active - len(fin)
        perm = list(range(k))
        holes = [h for h in range(k) if h in fin]
        tail = [t for t in range(k, n_active) if t not in fin]
        for h, t in zip(holes, reversed(tail)):
            perm[h] = t
        return perm

    def drop_admitted(self, admitted: list[Sequence]) -> None:
        """Pop the just-admitted seqs, which are always the front of the waiting queue."""
        for _ in admitted:
            self._waiting.popleft()
        if admitted:
            self._steady = None

    def record_finished(self, finished: list[Sequence]) -> None:
        """Mark finished seqs COMPLETE and add them to ``completed``."""
        for seq in finished:
            seq.status = Status.COMPLETE
            self._completed.append(seq)
        if finished:
            self._steady = None

    def requeue_preempted(self, seq: Sequence) -> None:
        """Re-queue a recompute-reset preempted seq at the head so it resumes before fresh work."""
        self._waiting.appendleft(seq)
        self._steady = None

    def loop_done(self, slot_table) -> bool:
        return not self._waiting and slot_table.n_active == 0

    def _decode_growth(self, seq: Sequence, cachelen: int) -> int:
        """Pages a DECODE slot's next token consumes; 0 for PREFILL, whose chunk is page-gated."""
        if seq.status != Status.DECODE:
            return 0
        return self._growth(cachelen, 1)

    def _growth(self, cachelen: int, n: int) -> int:
        """Pages inserting ``n`` tokens at ``cachelen`` consumes."""
        if n <= 0:
            return 0
        return self._num_pages_for(cachelen + n) - self._num_pages_for(cachelen)

    def _max_tokens_for_pages(self, cachelen: int, pages: int) -> int:
        """Most tokens insertable at ``cachelen`` within ``pages`` extra pages; ``<= 0`` when over-committed."""
        return (self._num_pages_for(cachelen) + pages) * self.page_size - cachelen

    def _num_pages_for(self, num_tokens: int) -> int:
        return max(1, (num_tokens + self.page_size - 1) // self.page_size)
