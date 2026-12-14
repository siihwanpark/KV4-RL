"""Per-rank batch geometry and token-budget micro-batch planning."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import torch
from torch import Tensor

if TYPE_CHECKING:
    from ..config import GRPOConfig

# Rollout slot-table width, independent of tp; a larger pool admits in waves.
ROLLOUT_ADMISSION_CAP = 1024


@dataclass(frozen=True)
class BatchPlan:
    """Per-rank geometry of the global (T, M) prompt batch. Rollout counts key on ``dp_size`` (tp-peers
    replicate data); ``train_*`` counts key on world size, since the reshard gives each rank a 1/world slice."""
    dp_size: int
    n_minibatches: int
    ppo_epochs: int
    steps_per_iter: int
    rollout_draw_prompts: int
    rollout_num_generations: int
    rollout_samples_per_rank: int
    spread_g: bool
    on_policy: bool
    train_mini_prompts_per_rank: int
    train_mini_samples: int

    def rollout_pool_groups(self, cfg: "GRPOConfig") -> int:
        """Same group-level rounding as the partial collector, including spread-G."""
        factor = 1.0 + cfg.rollout_oversubscribe if cfg.partial_rollout else 1.0
        return math.ceil(self.rollout_draw_prompts * factor)

    def rollout_slot_cap(self, cfg: "GRPOConfig") -> int:
        """Resolve before memory profiling: every possible pool member, capped at ROLLOUT_ADMISSION_CAP."""
        return min(ROLLOUT_ADMISSION_CAP, self.rollout_pool_groups(cfg) * self.rollout_num_generations)


def normalize_batch(cfg: "GRPOConfig", dp_size: int, train_dp_size: int) -> BatchPlan:
    """Resolve the rollout-side (``dp_size``) and train-side (``train_dp_size``) geometry;
    raises on any non-integer split."""
    T, M, G = cfg.train_batch_size, cfg.ppo_mini_batch_size, cfg.num_generations
    E = cfg.ppo_epochs

    def _req(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"batch config: {msg}")

    _req(T >= 1 and M >= 1 and G >= 1 and E >= 1,
         "train_batch_size, ppo_mini_batch_size, num_generations, "
         "ppo_epochs must all be >= 1")
    _req(T % dp_size == 0,
         f"train_batch_size ({T}) must be divisible by dp_size ({dp_size} = "
         f"world_size // rollout_tp_size)")
    _req(M % dp_size == 0,
         f"ppo_mini_batch_size ({M}) must be divisible by dp_size ({dp_size} = "
         f"world_size // rollout_tp_size)")
    _req(T % M == 0,
         f"train_batch_size ({T}) must be a multiple of ppo_mini_batch_size ({M})")

    prompts_per_rank = T // dp_size

    # Whole prompt groups never split across ranks, so train-side sizes key on prompt counts.
    _req(T % train_dp_size == 0,
         f"train_batch_size ({T}) must be divisible by train_dp_size ({train_dp_size} = world)")
    _req(M % train_dp_size == 0,
         f"ppo_mini_batch_size ({M}) must be divisible by train_dp_size ({train_dp_size} = world)")
    train_mini_prompts_per_rank = M // train_dp_size
    train_mini_samples = train_mini_prompts_per_rank * G

    # Under spread-G every DP group generates G//dp_size completions of all T prompts, so a hard
    # prompt's long generations spread across groups; the per-group sample count is unchanged.
    from ..rollout import spread_g_active
    spread_g = spread_g_active(cfg, dp_size)
    if spread_g:
        rollout_draw_prompts, rollout_num_generations = T, G // dp_size
    else:
        rollout_draw_prompts, rollout_num_generations = prompts_per_rank, G

    n_minibatches = T // M
    return BatchPlan(
        dp_size=dp_size,
        n_minibatches=n_minibatches,
        ppo_epochs=E,
        steps_per_iter=E * n_minibatches,
        rollout_draw_prompts=rollout_draw_prompts,
        rollout_num_generations=rollout_num_generations,
        rollout_samples_per_rank=rollout_draw_prompts * rollout_num_generations,
        spread_g=spread_g,
        on_policy=(n_minibatches == 1 and E == 1),
        train_mini_prompts_per_rank=train_mini_prompts_per_rank,
        train_mini_samples=train_mini_samples,
    )


def _karmarkar_karp_partition(seqlens: list[int], k: int) -> list[list[int]]:
    """Equal-size Karmarkar-Karp k-way partition (as in VeRL ``seqlen_balancing``)."""
    n = len(seqlens)
    assert n % k == 0, f"{n} % {k} != 0"
    if k == 1:
        return [list(range(n))]

    class _Set:
        __slots__ = ("sum", "items")
        def __init__(self):
            self.sum = 0
            self.items: list[tuple[int, int]] = []
        def add(self, idx: int, val: int):
            self.items.append((idx, val))
            self.sum += val
        def merge(self, other: "_Set"):
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val
        def __lt__(self, other):
            if self.sum != other.sum:
                return self.sum < other.sum
            return len(self.items) < len(other.items)

    class _State:
        __slots__ = ("k", "sets")
        def __init__(self, items, k):
            self.k = k
            self.sets = [_Set() for _ in range(k)]
            for i, (idx, seqlen) in enumerate(items):
                self.sets[i].add(idx=idx, val=seqlen)
            self.sets = sorted(self.sets, reverse=True)
        def merge(self, other):
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets = sorted(self.sets, reverse=True)
        @property
        def spread(self) -> int:
            return self.sets[0].sum - self.sets[-1].sum
        def __lt__(self, other):
            return self.spread > other.spread

    sorted_pairs = sorted([(seqlen, i) for i, seqlen in enumerate(seqlens)])
    pq: list[_State] = []
    for offset in range(0, n, k):
        items = []
        for i in range(k):
            seqlen, idx = sorted_pairs[offset + i]
            items.append((idx, seqlen))
        heapq.heappush(pq, _State(items=items, k=k))
    while len(pq) > 1:
        s0 = heapq.heappop(pq)
        s1 = heapq.heappop(pq)
        s0.merge(s1)
        heapq.heappush(pq, s0)
    final = pq[0]
    return [[idx for idx, _ in s.items] for s in final.sets]


def _calculate_workload(seqlen: int) -> int:
    """Per-sequence FLOP proxy (linear + quadratic attention term); micro-batches balance on this."""
    return 24576 * seqlen + seqlen * seqlen


def _ceildiv(a: int, b: int) -> int:
    return -(a // -b)


def num_token_micro_batches(seqlens: list[int], max_token_len: int) -> int:
    """``ceil(total_tokens / budget)`` capped at the sample count. Callers MAX-reduce it across DP
    ranks so every rank issues the same number of grad all-reduces."""
    n = len(seqlens)
    if n == 0:
        return 0
    return max(1, min(n, _ceildiv(sum(seqlens), max_token_len)))


def plan_token_micro_batches(
    seqlens: list[int], max_token_len: int, force_num_micro: int | None = None,
) -> list[list[int]]:
    """Partition sample indices into workload-balanced token-budget micro-batches; ``force_num_micro``
    pins the DP-synced count. Micros are reordered small-to-ends to shorten warm-up/cool-down bubbles."""
    n = len(seqlens)
    if n == 0:
        return []
    max_seq = max(seqlens)
    if max_token_len < max_seq:
        raise ValueError(
            f"max_token_len ({max_token_len}) < longest sequence ({max_seq}); "
            f"a single sequence would not fit in any micro-batch."
        )
    num_micro = (
        force_num_micro if force_num_micro is not None
        else num_token_micro_batches(seqlens, max_token_len)
    )
    num_micro = max(1, min(num_micro, n))
    workloads = [_calculate_workload(s) for s in seqlens]
    parts = _kk_balanced_partitions(workloads, num_micro)
    parts.sort(key=lambda p: (sum(workloads[i] for i in p), p[0] if p else 0), reverse=True)
    return parts[::2][::-1] + parts[1::2]


def _kk_balanced_partitions(workloads: list[int], k: int) -> list[list[int]]:
    """Variable-size Karmarkar-Karp k-way partition minimizing workload spread;
    returns k non-empty, disjoint, sorted index lists."""
    assert len(workloads) >= k, f"items {len(workloads)} < k {k}"

    class _Set:
        __slots__ = ("sum", "items")

        def __init__(self):
            self.sum = 0
            self.items: list[tuple[int, int]] = []

        def add(self, idx, val):
            self.items.append((idx, val))
            self.sum += val

        def merge(self, other):
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val

        def __lt__(self, other):
            if self.sum != other.sum:
                return self.sum < other.sum
            if len(self.items) != len(other.items):
                return len(self.items) < len(other.items)
            return self.items < other.items

    class _State:
        __slots__ = ("k", "sets")

        def __init__(self, idx, val, k):
            self.k = k
            self.sets = [_Set() for _ in range(k)]
            self.sets[0].add(idx, val)
            self.sets.sort(reverse=True)

        def merge(self, other):
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets.sort(reverse=True)

        @property
        def spread(self):
            return self.sets[0].sum - self.sets[-1].sum

        def __lt__(self, other):
            if self.spread != other.spread:
                return self.spread > other.spread
            return self.sets[0] > other.sets[0]

    pq: list[_State] = []
    for val, idx in sorted((w, i) for i, w in enumerate(workloads)):
        heapq.heappush(pq, _State(idx, val, k))
    while len(pq) > 1:
        s0 = heapq.heappop(pq)
        s1 = heapq.heappop(pq)
        s0.merge(s1)
        heapq.heappush(pq, s0)

    parts = [[idx for idx, _ in s.items] for s in pq[0].sets]
    seen: set[int] = set()
    for p in parts:
        assert p, "empty partition (items < k_partitions)"
        seen.update(p)
    assert seen == set(range(len(workloads))), "partition is not a disjoint cover"
    return [sorted(p) for p in parts]


@dataclass
class MicroBatch:
    """One slice of a RolloutBatch plus per-token policy-loss tensors, on the actor device."""
    prompt_ids: list[Tensor]
    response_ids: list[Tensor]
    response_lengths: Tensor            # [n] int32
    advantages: Tensor                  # [n, 1]
    logp_old: Tensor                    # [n, max_R] FP32, padding zeroed
    response_mask: Tensor               # [n, max_R]
    logp_ref: Tensor | None = None      # [n, max_R] FP32
    tis_weight: Tensor | None = None    # [n, max_R] FP32

    def __len__(self) -> int:
        return len(self.response_ids)


def iter_micro_batches(
    rollout_batch,                      # RolloutBatch (untyped to avoid a cyclic import)
    advantages: Tensor,                 # [B*G]
    logp_old: Tensor,                   # [B*G, max_R]
    response_mask: Tensor,              # [B*G, max_R]
    device: torch.device,
    logp_ref: Tensor | None = None,
    *,
    max_token_len: int,
    force_num_micro: int,
    tis_weight: Tensor | None = None,
) -> Iterator[MicroBatch]:
    """Yield the token-budget micro-batches of one minibatch; ``force_num_micro`` pins the DP-synced count."""
    N = len(rollout_batch)
    advantages_2d = advantages.view(-1, 1).to(device)
    seqlens = [
        int(rollout_batch.prompt_ids[i].numel()) + int(rollout_batch.response_lengths[i])
        for i in range(N)
    ]
    partitions = plan_token_micro_batches(seqlens, max_token_len, force_num_micro=force_num_micro)
    for idx in partitions:
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        yield MicroBatch(
            prompt_ids=[rollout_batch.prompt_ids[i] for i in idx],
            response_ids=[rollout_batch.response_ids[i] for i in idx],
            response_lengths=rollout_batch.response_lengths[idx_t].to(device),
            advantages=advantages_2d[idx_t],
            logp_old=logp_old[idx_t],
            response_mask=response_mask[idx_t],
            logp_ref=logp_ref[idx_t] if logp_ref is not None else None,
            tis_weight=tis_weight[idx_t] if tis_weight is not None else None,
        )
