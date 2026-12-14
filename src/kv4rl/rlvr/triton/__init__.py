"""Triton fused linear + cross-entropy that never materializes ``[nnz, V]`` logits (vendored from verl utils/kernel)."""
from .fused_linear_ce import linear_cross_entropy

__all__ = ["linear_cross_entropy"]
