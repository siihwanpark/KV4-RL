"""Rollout adapter — drives the inference engine for the trainer."""

from .adapter import RolloutAdapter
from .batch import RolloutBatch
from .collector import Collector
from .layout import build_prompts_iter, spread_g_active

__all__ = ["RolloutBatch", "RolloutAdapter", "build_prompts_iter", "spread_g_active", "Collector"]
