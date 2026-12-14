"""Inductor-fusable norm, activation and RoPE math matching vLLM's ``forward_native``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def rmsnorm_native(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm over the last dim: f32 accumulate, weight applied after the downcast."""
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x.to(orig_dtype)
    return x * weight


def add_rmsnorm_native(
    x: Tensor, residual: Tensor, weight: Tensor, eps: float,
) -> tuple[Tensor, Tensor]:
    """``(rmsnorm(x + residual), x + residual)``, the pre-norm sum in ``residual``'s dtype."""
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    x = x + residual
    residual_out = x.to(residual.dtype)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x.to(orig_dtype)
    return x * weight, residual_out


def qk_norm_native(x_flat: Tensor, weight: Tensor, eps: float, n_heads: int, head_dim: int) -> Tensor:
    """Per-head RMSNorm over head_dim. ``x_flat`` [nnz, n_heads*head_dim]."""
    nnz = x_flat.shape[0]
    normed = rmsnorm_native(x_flat.view(nnz, n_heads, head_dim), weight, eps)
    return normed.reshape(nnz, n_heads * head_dim)


def rope_native(
    positions: Tensor, q_flat: Tensor, k_flat: Tensor, head_dim: int, cos_sin_cache: Tensor,
) -> tuple[Tensor, Tensor]:
    """Neox RoPE, out-of-place, rotated in the activation dtype.

    ``cos_sin_cache`` fp32 [max_pos, head_dim], [:half]=cos / [half:]=sin."""
    positions = positions.flatten()
    num_tokens = positions.shape[0]
    cos, sin = cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)   # each [nnz, head_dim//2]
    return (
        _apply_rope_native(q_flat, cos, sin, num_tokens, head_dim),
        _apply_rope_native(k_flat, cos, sin, num_tokens, head_dim),
    )


def _apply_rope_native(
    x_flat: Tensor, cos: Tensor, sin: Tensor, num_tokens: int, head_dim: int,
) -> Tensor:
    x = x_flat.view(num_tokens, -1, head_dim)
    c = cos.unsqueeze(-2).to(x.dtype)            # [nnz, 1, head_dim//2]
    s = sin.unsqueeze(-2).to(x.dtype)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    out = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    return out.reshape(x_flat.shape)


def silu_and_mul_native(gate_up: Tensor) -> Tensor:
    """silu(gate) * up where [gate; up] is split at the midpoint."""
    d = gate_up.shape[-1] // 2
    return F.silu(gate_up[..., :d]) * gate_up[..., d:]


def build_rope_cos_sin_cache(
    max_seq_len: int, head_dim: int, rope_theta: float, device,
) -> Tensor:
    """fp32 ``[max_seq_len, head_dim]`` cache, ``[0:half]=cos`` and ``[half:]=sin``."""
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)            # [max_seq, half]
    cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)
    return cache.contiguous()
