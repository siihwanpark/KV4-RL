"""Device meshes and the FSDP2 actor wrapper."""

from __future__ import annotations

import torch
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh


def build_actor_mesh(world_size: int, tp_size: int) -> DeviceMesh:
    """2D ``(dp, tp)`` mesh: rollout TP runs on ``tp``, data shards over ``dp``."""
    if world_size % tp_size != 0:
        raise ValueError(f"world_size {world_size} not divisible by tp_size {tp_size}")
    return init_device_mesh(
        "cuda", (world_size // tp_size, tp_size), mesh_dim_names=("dp", "tp"),
    )


def build_fsdp_mesh(world_size: int) -> DeviceMesh:
    """1D full-world mesh for the actor FSDP: parameters shard over all ranks, independent of rollout TP."""
    return init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))


def wrap_actor(model: torch.nn.Module, fsdp_mesh: DeviceMesh) -> torch.nn.Module:
    """Shard ``model`` with FSDP2; the training forward must go through the returned wrapper."""
    from .fsdp import apply_fsdp2
    return apply_fsdp2(model, fsdp_mesh)
