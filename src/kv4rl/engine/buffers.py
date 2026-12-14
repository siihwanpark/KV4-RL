"""Fixed-address step buffers (captured graphs bind their pointers) and the model geometry."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class StepBuffers:
    """Per-step inputs, ``[max_seqs]`` wide and sliced to ``n_active``.
    ``next_tokens_i32`` is the int32 scratch sampled tokens are scattered from into ``Sequence.content``."""

    input_ids: Tensor
    positions: Tensor
    kv_positions: Tensor
    kv_batch_indices: Tensor
    next_tokens_i32: Tensor

    @classmethod
    def alloc(cls, max_seqs: int, device) -> "StepBuffers":
        return cls(
            input_ids=torch.zeros(max_seqs, dtype=torch.int64, device=device),
            positions=torch.zeros(max_seqs, dtype=torch.int64, device=device),
            kv_positions=torch.zeros(max_seqs, dtype=torch.int32, device=device),
            kv_batch_indices=torch.arange(max_seqs, dtype=torch.int32, device=device),
            next_tokens_i32=torch.zeros(max_seqs, dtype=torch.int32, device=device),
        )


@dataclass
class OutputSlots:
    """Per-slot scatter targets for committing sampled tokens into each ``Sequence``'s buffers.
    Refreshed only on membership change; ``cur_positions`` advances in place between changes."""

    content_ptrs: Tensor       # Sequence.content base address
    logprob_ptrs: Tensor       # Sequence.token_logprobs base address
    cur_positions: Tensor
    active_mask: Tensor

    @classmethod
    def alloc(cls, max_seqs: int, device) -> "OutputSlots":
        return cls(
            content_ptrs=torch.zeros(max_seqs, dtype=torch.int64, device=device),
            logprob_ptrs=torch.zeros(max_seqs, dtype=torch.int64, device=device),
            cur_positions=torch.zeros(max_seqs, dtype=torch.int32, device=device),
            active_mask=torch.zeros(max_seqs, dtype=torch.int32, device=device),
        )


@dataclass
class DecodeKvLens:
    """Decode KV insert lengths, updated incrementally: the active prefix is rewritten only when
    ``layout`` (n, s) changes, and None forces a full reconfigure."""

    insert_lens: Tensor
    insert_lens_cpu: Tensor
    layout: tuple[int, int] | None = None

    @classmethod
    def alloc(cls, max_seqs: int, device) -> "DecodeKvLens":
        return cls(
            insert_lens=torch.zeros(max_seqs, dtype=torch.int32, device=device),
            insert_lens_cpu=torch.zeros(max_seqs, dtype=torch.int32, pin_memory=True),
        )


@dataclass
class MixedStepPlan:
    """Mixed-step KV insert lengths and a compact KV plan for the eager forward, kept private so the
    page-table buffers the decode graph wrappers are bound to stay untouched."""

    insert_lens: Tensor
    insert_lens_cpu: Tensor
    plan_indptr: Tensor
    plan_indices: Tensor
    plan_num_pages: Tensor

    @classmethod
    def alloc(cls, max_seqs: int, device, max_pages_per_req: int) -> "MixedStepPlan":
        return cls(
            insert_lens=torch.zeros(max_seqs, dtype=torch.int32, device=device),
            insert_lens_cpu=torch.zeros(max_seqs, dtype=torch.int32, device="cpu"),
            plan_indptr=torch.zeros(max_seqs + 1, dtype=torch.int32, device=device),
            plan_indices=torch.zeros(max_seqs * max_pages_per_req, dtype=torch.int32, device=device),
            plan_num_pages=torch.zeros(max_seqs, dtype=torch.int32, device=device),
        )


@dataclass
class ModelDims:
    """Model and paged-KV geometry the step loop reads.
    ``dtype`` is the query dtype and ``kv_dtype`` the KV pool's element type; they differ under KV quant."""

    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    kv_dtype: torch.dtype
    page_size: int
    attn_sm_scale: float
    max_pages_per_req: int
