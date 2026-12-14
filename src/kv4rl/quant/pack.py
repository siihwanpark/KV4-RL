"""Pack unsigned int4 values into int32 along the last axis, low bits first (GPTQ layout)."""

from __future__ import annotations

import torch


def pack_to_int32(unsigned: torch.Tensor, bits: int) -> torch.Tensor:
    """``[*, N]`` → ``[*, N // pack_factor]`` int32; values in ``[0, 2^bits-1]``."""
    if bits != 4:
        raise ValueError(f"pack_to_int32 packs 4-bit codes, got bits={bits}")
    pack_factor = 32 // bits
    mask = (1 << bits) - 1

    orig_shape = unsigned.shape
    n_last = orig_shape[-1]
    if n_last % pack_factor != 0:
        raise ValueError(
            f"last axis {n_last} not divisible by pack_factor={pack_factor}"
        )

    vals = unsigned.to(torch.int32) & mask
    grouped = vals.reshape(*orig_shape[:-1], n_last // pack_factor, pack_factor)
    shifts = torch.arange(pack_factor, device=unsigned.device, dtype=torch.int32) * bits
    return (grouped << shifts).sum(dim=-1).to(torch.int32)
