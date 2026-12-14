"""Triton kernels for the continuous-batching hot path."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_decode_tokens_kernel(
    content_ptrs_ptr,
    cur_pos_ptr,
    tokens_ptr,
    active_ptr,
):
    row = tl.program_id(0)
    if tl.load(active_ptr + row) == 0:
        return
    base = tl.load(content_ptrs_ptr + row)
    pos = tl.load(cur_pos_ptr + row)
    token = tl.load(tokens_ptr + row)
    tl.store(base.to(tl.pointer_type(tl.int32)) + pos + 1, token)


def scatter_decode_tokens(
    content_ptrs: torch.Tensor,
    cur_pos: torch.Tensor,
    tokens: torch.Tensor,
    active: torch.Tensor,
) -> None:
    """``content[slot][cur_pos[slot] + 1] = tokens[slot]`` for active slots
    (``cur_pos`` advances later in the completion-sync path)."""
    batch_size = content_ptrs.shape[0]
    _scatter_decode_tokens_kernel[(batch_size,)](
        content_ptrs_ptr=content_ptrs,
        cur_pos_ptr=cur_pos,
        tokens_ptr=tokens,
        active_ptr=active,
    )
