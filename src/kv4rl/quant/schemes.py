"""Round-to-nearest weight quantization to unsigned ``int32[out, in]`` codes plus per-group scales."""

from __future__ import annotations

import torch


def _reshape_groups(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int, int, int]:
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features={in_features} not divisible by group_size={group_size}"
        )
    num_groups = in_features // group_size
    grouped = weight.reshape(out_features, num_groups, group_size).to(torch.float32)
    return grouped, out_features, in_features, num_groups


def rtn_quantize_weight(
    weight: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Per-group RTN returning ``(codes, scales, qzeros)``; ``qzeros`` is None when symmetric."""
    if bits != 4 or group_size != 128:
        raise ValueError(f"rtn serves 4-bit codes in groups of 128, got bits={bits} "
                         f"group_size={group_size}")

    grouped, out_features, in_features, _ = _reshape_groups(weight, group_size)

    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        offset = 1 << (bits - 1)
        absmax = grouped.abs().amax(dim=-1, keepdim=True)
        scales = absmax / qmax
        safe_scales = scales.clamp(min=1e-8)
        q_signed = torch.round(grouped / safe_scales).clamp(qmin, qmax)
        q_unsigned = (q_signed + offset).to(torch.int32)
        return (
            q_unsigned.reshape(out_features, in_features),
            scales.squeeze(-1).to(weight.dtype),
            None,
        )

    qmax = (1 << bits) - 1
    w_min = grouped.amin(dim=-1, keepdim=True)
    w_max = grouped.amax(dim=-1, keepdim=True)
    scales = (w_max - w_min) / qmax
    safe_scales = scales.clamp(min=1e-8)
    # zp = unsigned value that maps to 0 in real space.
    zp = torch.round(-w_min / safe_scales).clamp(0, qmax)
    q_unsigned = torch.round(grouped / safe_scales + zp).clamp(0, qmax).to(torch.int32)
    return (
        q_unsigned.reshape(out_features, in_features),
        scales.squeeze(-1).to(weight.dtype),
        zp.squeeze(-1).to(torch.int8),
    )
