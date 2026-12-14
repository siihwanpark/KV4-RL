"""Rollout quantization plan: the KV and weight quantization axes plus the engine-derived fields kernels read."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from kv4rl.quant.rollout import KVQuantSpec, WeightQuantSpec


@dataclass(frozen=True)
class RolloutQuantPlan:
    """Frozen because the engine, the model and every layer share one instance.
    ``weight_in_scales`` is this rank's slice of the awq fold; ``max_rows`` sizes the w4a8 stream-K workspace."""

    kv_quant: KVQuantSpec | None = None
    weight_quant: WeightQuantSpec | None = None
    kv_dtype: torch.dtype | None = None
    weight_in_scales: dict[str, Tensor] | None = None
    max_rows: int | None = None


UNQUANTIZED = RolloutQuantPlan()
