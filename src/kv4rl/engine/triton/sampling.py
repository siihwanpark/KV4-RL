"""Sparse top-k filtering for the single-token sampling path."""

from __future__ import annotations

import torch


def filter_chain_topk_first(
    logits: torch.Tensor,          # [..., V] RAW
    temperature: float,
    top_k: int,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``topk -> /temperature -> softmax -> top_p renorm``; returns ``(indices int64, probs float32)``.
    Top-k on raw logits is safe because temperature is a positive monotone scale."""
    assert top_k > 0, "top_k must be > 0 for sparse sampling"
    assert temperature > 0, "temperature must be > 0 (greedy path handled upstream)"

    topk_values, topk_indices = torch.topk(logits, k=top_k, dim=-1)
    if temperature != 1.0:
        topk_values = topk_values / temperature
    topk_probs = torch.softmax(topk_values.float(), dim=-1)
    # topk output is already sorted descending — top_p mask runs on it directly.
    if top_p < 1.0:
        cumulative = topk_probs.cumsum(dim=-1)
        keep = (cumulative - topk_probs) < top_p
        topk_probs = torch.where(keep, topk_probs, topk_probs.new_zeros(()))
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(topk_probs.dtype).tiny
        )

    return topk_indices, topk_probs
