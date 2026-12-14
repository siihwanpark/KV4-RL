"""Data-parallel collectives for the GRPO trainer."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def init_distributed() -> tuple[int, int, int]:
    """Initialize the NCCL process group; returns ``(world_size, rank, local_rank)``.
    A group is created even single-process because the actor is always FSDP2-sharded."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if not dist.is_available():
        raise RuntimeError(
            "torch.distributed is not available. Build PyTorch with distributed support."
        )
    if not dist.is_initialized():
        # Single-process runs have no torchrun rendezvous env; default to a local 1-rank group.
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    return world_size, rank, local_rank


def dp_reduce_metrics(
    metrics: dict,
    world_size: int,
    device: torch.device,
    *,
    max_keys=(),
    min_keys=(),
    sum_keys=(),
    skip_keys=(),
    group=None,
) -> dict:
    """MEAN-reduce scalar metrics over the DP ``group`` (SUM/MAX/MIN per ``*_keys``, ``skip_keys`` local).
    Scoped to DP so tp-replicas are not double-counted; every rank must pass the same key set."""
    if world_size <= 1:
        return metrics
    if not dist.is_initialized():
        raise RuntimeError(
            "dp_reduce_metrics called with world_size > 1 but torch.distributed not initialized."
        )
    max_keys, min_keys, sum_keys, skip_keys = (
        set(max_keys), set(min_keys), set(sum_keys), set(skip_keys),
    )

    def is_num(k):
        return isinstance(metrics[k], (int, float)) and not isinstance(metrics[k], bool)

    mean_keys = [
        k for k in metrics
        if is_num(k) and k not in max_keys and k not in min_keys
        and k not in sum_keys and k not in skip_keys
    ]
    out = dict(metrics)

    def _reduce(keys, op):
        keys = sorted(k for k in keys if k in metrics and is_num(k))
        if not keys:
            return keys, None
        t = torch.tensor([float(metrics[k]) for k in keys], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=op, group=group)
        return keys, t.tolist()

    mean_set = set(mean_keys)
    sk, sv = _reduce(mean_keys + sorted(sum_keys), dist.ReduceOp.SUM)
    if sv is not None:
        for k, v in zip(sk, sv):
            out[k] = v / world_size if k in mean_set else v
    mk, mv = _reduce(max_keys, dist.ReduceOp.MAX)
    if mv is not None:
        out.update(zip(mk, mv))
    nk, nv = _reduce(min_keys, dist.ReduceOp.MIN)
    if nv is not None:
        out.update(zip(nk, nv))
    return out


def all_reduce_max_int(value: int, world_size: int, device: torch.device) -> int:
    """Max across ranks; aligns the micro-batch count, since a mismatched grad all-reduce count deadlocks NCCL."""
    if world_size <= 1:
        return value
    if not dist.is_initialized():
        raise RuntimeError(
            "all_reduce_max_int called with world_size > 1 but "
            "torch.distributed not initialized."
        )
    t = torch.tensor([value], device=device, dtype=torch.long)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())


def all_reduce_min_int(value: int, world_size: int, device: torch.device) -> int:
    """Min across ranks; picks a token budget every rank can fit."""
    if world_size <= 1:
        return value
    if not dist.is_initialized():
        raise RuntimeError(
            "all_reduce_min_int called with world_size > 1 but "
            "torch.distributed not initialized."
        )
    t = torch.tensor([value], device=device, dtype=torch.long)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def gather_sharded_scores(
    local_scores: list[float],
    local_idx: list[int],
    total: int,
    world_size: int,
    device: torch.device,
    group=None,
) -> list[float]:
    """Reassemble a length-``total`` list from disjoint per-DP-rank shards via a SUM over the DP ``group``;
    a world SUM would count each index once per tp-peer, since tp-peers own the same indices."""
    full = torch.zeros(total, dtype=torch.float32, device=device)
    if local_idx:
        idx = torch.tensor(local_idx, device=device, dtype=torch.long)
        full[idx] = torch.tensor(local_scores, device=device, dtype=torch.float32)
    if world_size > 1:
        if not dist.is_initialized():
            raise RuntimeError(
                "gather_sharded_scores called with world_size > 1 but "
                "torch.distributed not initialized."
            )
        dist.all_reduce(full, op=dist.ReduceOp.SUM, group=group)
    return full.tolist()
