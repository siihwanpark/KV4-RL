"""Cross-DP rollout reshard (verl ``collect`` + ``_balance_batch(equal_size=True)``)."""

from __future__ import annotations

import torch
from torch import Tensor

from ..core.micro_batch import _calculate_workload, _karmarkar_karp_partition
from .batch import RolloutBatch


def gather_global_rollout(
    local_batch: RolloutBatch,
    local_rewards: Tensor,
    *,
    dp_size: int,
    tp_size: int,
    world_size: int,
    group=None,
) -> tuple[RolloutBatch, Tensor]:
    """All-gather every rank's rollout, drop tp-replicas, and concat in dp_rank order; identical on every rank."""
    if world_size <= 1:
        return local_batch, local_rewards
    import torch.distributed as dist

    payload = (local_batch, local_rewards.detach().cpu())
    gathered: list[tuple[RolloutBatch, Tensor]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, payload, group=group)
    return dedup_and_concat(gathered, dp_size, tp_size)


def balanced_partition(
    global_batch: RolloutBatch,
    num_generations: int,
    world_size: int,
    rank: int,
) -> list[int]:
    """Split the global prompt groups into ``world_size`` equal-size, workload-balanced partitions;
    returns this rank's sorted group indices."""
    n_groups = len(global_batch) // num_generations
    group_workloads = [
        sum(
            _calculate_workload(
                int(global_batch.prompt_ids[g * num_generations + j].numel())
                + int(global_batch.response_lengths[g * num_generations + j])
            )
            for j in range(num_generations)
        )
        for g in range(n_groups)
    ]
    parts = _karmarkar_karp_partition(group_workloads, world_size)
    return sorted(parts[rank])


def deinterleave_spread_g(
    batch: RolloutBatch,
    rewards: Tensor,
    dp_size: int,
    num_generations: int,
) -> tuple[RolloutBatch, Tensor]:
    """Reorder a spread-G gathered batch from block-major ``[dp, T, G//dp]`` to prompt-major ``[T, G]``,
    so each prompt's G completions are contiguous for the group advantage and ``g*G+j`` indexing."""
    gpb = num_generations // dp_size
    T = len(batch) // num_generations
    order = [d * T * gpb + p * gpb + j
             for p in range(T) for d in range(dp_size) for j in range(gpb)]
    return batch.reindex(order), rewards[order]


def dedup_and_concat(
    gathered: list[tuple[RolloutBatch, Tensor]],
    dp_size: int,
    tp_size: int,
) -> tuple[RolloutBatch, Tensor]:
    """Keep the tp_rank 0 replica of each DP group and concat in dp_rank order. The mesh is
    dp-outer/tp-inner, so that replica is world rank ``dp * tp_size``."""
    reps = [gathered[dp * tp_size] for dp in range(dp_size)]
    batches = [b for b, _ in reps]
    rewards = [r for _, r in reps]
    return RolloutBatch.concat(batches), torch.cat(rewards, dim=0)
