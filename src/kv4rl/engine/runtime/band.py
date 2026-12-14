"""Band index arithmetic in plain torch, shared by the native and Triton kernels."""
from __future__ import annotations

from ...quant.rollout import KVQuantSpec


def side_slot_count(spec: KVQuantSpec) -> int:
    """Split slots a band reserves at the front of each sequence's decode range.
    The split planner and the int4 decode both read it, so they agree."""
    return 1 if spec.sink or spec.window else 0
