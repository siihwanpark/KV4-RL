"""Rollout collector: draw prompts, generate, and score."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor

from kv4rl.engine import Status
from kv4rl.logging import get_logger

from .batch import RolloutBatch
from .carry import CarryPool, SpreadStopCoordinator

logger = get_logger(__name__)


class Collector:
    def __init__(self, *, adapter, reward_fn, prompts_iter, batch_plan, cfg, sampling_params,
                 device, spread_group=None):
        self.adapter = adapter
        self.reward_fn = reward_fn
        self.prompts_iter = prompts_iter
        self.batch_plan = batch_plan
        self.cfg = cfg
        self.sampling_params = sampling_params
        self.device = device
        # gloo group for the spread-G quota stop; None when group-local or world == 1.
        self.spread_group = spread_group
        self.last_unparseable_frac = 0.0
        self.last_budget_abandoned = 0
        # Members per group are this rank's share: G, or G/dp under spread-G.
        self.carry = (
            CarryPool(batch_plan.rollout_num_generations, cfg.max_response_length)
            if cfg.partial_rollout else None
        )
        self.last_partial_stats: dict = {}

    def _allreduce_min(self, t):
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.spread_group)
        return t

    def _allreduce_min_async(self, t):
        """Post one async gloo MIN round; ``t`` is filled in place on completion."""
        return dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.spread_group, async_op=True)

    def collect(self, iter_idx: int):
        """Returns ``(rollout_batch, rewards)``, or ``None`` when there is nothing to train on."""
        return self._partial(iter_idx) if self.cfg.partial_rollout else self._simple()

    def _partial(self, iter_idx: int):
        """Quota-stop rollout over the carry pool: refill to the pool target, resume incomplete members, stop
        once ``T`` groups and every protected group are complete, then train the oldest ``T``; the rest carry."""
        cfg = self.cfg
        pool = self.carry
        spread = self.batch_plan.spread_g
        T = self.batch_plan.rollout_draw_prompts
        pool_target = self.batch_plan.rollout_pool_groups(cfg)
        self._admit_upto(pool, self._refill_need(pool, pool_target), iter_idx)
        if pool.size == 0:
            return None

        quota = min(T, pool.size)
        record_logprobs = cfg.rollout_correction != "none" or cfg.log_behavior_logprobs
        subs = pool.pending_submissions()
        if spread:
            coordinator = SpreadStopCoordinator(
                pool, subs, quota, iter_idx, cfg.max_staleness, self._allreduce_min,
                allreduce_min_async=self._allreduce_min_async,
            )
            stop = coordinator.step_check
            run = bool(subs)
        else:
            stop = pool.make_stop_condition(subs, quota, iter_idx, cfg.max_staleness)
            # Skip the engine when the verdict already holds: every prefix would be staged only to be discarded.
            run = bool(subs) and not stop([])
        if run:
            seqs = self.adapter.generate_token_lists(
                [s.tokens for s in subs], self.sampling_params,
                gen_lens=[s.budget for s in subs], stop_condition=stop,
            )
            pool.absorb(
                subs,
                [self.adapter.slice_response(q) for q in seqs],
                [q.status is Status.COMPLETE for q in seqs],
                iter_idx,
                new_logprobs=(
                    [self.adapter.slice_logprobs(q) for q in seqs] if record_logprobs else None
                ),
            )
        if spread:
            # Every rank settles, including one with no submissions: empty-work ranks must still
            # join the rendezvous or the gloo rounds deadlock.
            coordinator.settle()
            ready, stats = coordinator.pop_ready_global(iter_idx, cfg.max_staleness)
        else:
            ready, stats = pool.pop_ready(quota, iter_idx, cfg.max_staleness)
        stats["submitted"] = len(subs) if run else 0
        stats["preempted"] = sum(
            1 for g in pool.groups for m in g.members if not m.complete and m.generated_ids.numel()
        )
        stats["generated_tokens"] = pool.take_generated_tokens()
        self.last_partial_stats = stats
        logger.info(
            "partial iter %d: pool=%d waiting=%d forced=%d preempted=%d "
            "stale(mean=%.2f max=%.0f)",
            iter_idx, stats["pool_groups"], stats["waiting_groups"], stats["forced_groups"],
            stats["preempted"], stats["staleness_mean"], stats["staleness_max"],
        )
        if not ready:
            return None
        rollout_batch = self._assemble_groups(ready, with_logprobs=record_logprobs)
        rewards = self._score(rollout_batch)
        return rollout_batch, rewards

    def _assemble_groups(self, groups, with_logprobs: bool = False) -> RolloutBatch:
        """Flatten complete groups prompt-major. Decode the concatenated ids in one pass: BPE merges may
        cross a resume boundary."""
        tok = self.adapter.tokenizer
        prompts, completions, gts = [], [], []
        prompt_ids, response_ids, lens = [], [], []
        logprobs: list[Tensor] = []
        for g in groups:
            for m in g.members:
                prompts.append(g.prompt)
                gts.append(g.ground_truth)
                prompt_ids.append(g.prompt_ids)
                response_ids.append(m.generated_ids)
                lens.append(int(m.generated_ids.numel()))
                completions.append(tok.decode(m.generated_ids.tolist(), skip_special_tokens=True))
                if with_logprobs:
                    lp = (m.logprobs if m.logprobs is not None
                          else torch.empty(0, dtype=torch.float32))
                    assert int(lp.numel()) == int(m.generated_ids.numel()), (
                        f"behavior logprob legs out of sync with tokens "
                        f"({int(lp.numel())} vs {int(m.generated_ids.numel())})"
                    )
                    logprobs.append(lp)
        return RolloutBatch(
            prompts=prompts, completions=completions, ground_truths=gts,
            prompt_ids=prompt_ids, response_ids=response_ids,
            response_lengths=torch.tensor(lens, dtype=torch.int32),
            behavior_logprobs=logprobs if with_logprobs else None,
        )

    def _simple(self):
        """One synchronous rollout of this rank's draw; a partial fill is allowed."""
        new_prompts, new_gts = self._draw_prompts(self.batch_plan.rollout_draw_prompts)
        if not new_prompts:
            return None
        new_batch = self.adapter(
            prompts=new_prompts,
            ground_truths=new_gts,
            num_generations=self.batch_plan.rollout_num_generations,
            sampling_params=self.sampling_params,
        )
        new_rewards = self._score(new_batch)
        return new_batch, new_rewards

    @staticmethod
    def _refill_need(pool: CarryPool, pool_target: int) -> int:
        """Counted against the total pool size, waiting groups included, so waiters cannot ride outside the target."""
        return max(0, pool_target - pool.size)

    def _admit_upto(self, pool: CarryPool, n: int, iter_idx: int) -> None:
        """Draw up to ``n`` fresh prompts into the pool. The draw stream is rank-invariant, so pool indices
        stay aligned across ranks under spread-G."""
        if n <= 0:
            return
        fresh_prompts, fresh_gts = self._draw_prompts(n)
        if fresh_prompts:
            pool.admit_fresh(
                fresh_prompts, fresh_gts,
                [self.adapter.tokenize_prompt(p) for p in fresh_prompts], iter_idx,
            )

    def _draw_prompts(self, n: int) -> tuple[list[str], list[str]]:
        prompts: list[str] = []
        gts: list[str] = []
        for _ in range(n):
            try:
                p, gt = next(self.prompts_iter)
            except StopIteration:
                break
            prompts.append(p)
            gts.append(gt)
        return prompts, gts

    def _score(self, rollout_batch) -> Tensor:
        rewards_list = self.reward_fn(
            prompts=rollout_batch.prompts,
            completions=rollout_batch.completions,
            ground_truths=rollout_batch.ground_truths,
        )
        self.last_unparseable_frac = self.reward_fn.last_unparseable_frac
        self.last_budget_abandoned = self.reward_fn.last_budget_abandoned
        return torch.tensor(rewards_list, dtype=torch.float32, device=self.device)
