"""Process-global forward context from which the attention ops recover per-step state by layer name."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch



@dataclass
class AppendMetadata:
    """Paged-KV indexing for ``flashinfer.append_paged_kv_cache``; one instance serves every layer."""
    kv_indptr: torch.Tensor          # [B+1]  int32
    kv_indices: torch.Tensor         # [num_used_pages] int32
    kv_last_page_len: torch.Tensor   # [B]    int32
    batch_indices: torch.Tensor      # [nnz]  int32
    positions: torch.Tensor          # [nnz]  int32


@dataclass
class KVBandPlan:
    """Layer-invariant band state for one step. The CSR is the source one truncated to the quantized
    range ``[sink, cold_end)``; the side kernel covers the exact ends."""
    slots: torch.Tensor              # [batch] int32, side-pool row of each decode-group sequence
    write_slots: torch.Tensor        # [max_num_seqs] int32, side-pool row of each write-CSR slot
    end: torch.Tensor                # [batch] int32, length after this step's write
    cold_end: torch.Tensor           # [batch] int32, where the window opens = end - active
    active: torch.Tensor             # [batch] int32, window positions the side read covers
    kv_indptr: torch.Tensor          # [batch+1] int32
    kv_indices: torch.Tensor         # [<= source pages] int32
    kv_last_page_len: torch.Tensor   # [batch] int32


@dataclass
class RawPrefillPlan:
    """Prefill group reading its current chunk from the layer's own bf16 K/V.
    ``key``/``value`` are None when no request has a prefix; otherwise they are staging the assemble fills."""
    wrapper: Any
    kv_indptr: torch.Tensor          # [n_prefill+1] int32, the destination and the wrapper's KV CSR
    qo_indptr: torch.Tensor          # [n_prefill+1] int32
    prefix_lens: torch.Tensor        # [n_prefill] int32, pre-append length
    page_indptr: torch.Tensor        # [n_prefill+1] int32
    page_indices: torch.Tensor       # [<= plan pages] int32
    slots: torch.Tensor              # [n_prefill] int32, side-pool row of each request
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None


@dataclass
class PackedKVPlan:
    """What the attention op needs to serve one step off the packed INT-b pools.
    Rows ``[0, first_decode_row)`` are prefill, the rest decode; buffers of an empty group are None."""
    sm_scale: float
    first_decode_row: int = 0
    kv_indptr: torch.Tensor | None = None
    kv_indices: torch.Tensor | None = None
    kv_last_page_len: torch.Tensor | None = None
    partial_out: torch.Tensor | None = None
    partial_lse: torch.Tensor | None = None
    split_plan: torch.Tensor | None = None
    # (codes, grid) of the q8 query, one layout per reader (see q8_snap.cuh): ``q8_query`` in the int4
    # decode's k order with sm_scale folded in, ``q8_query_natural`` in plain dim order, unscaled.
    q8_query: tuple[torch.Tensor, torch.Tensor] | None = None
    # None when the step has no prefill rows.
    raw_prefill: RawPrefillPlan | None = None
    q8_query_natural: tuple[torch.Tensor, torch.Tensor] | None = None
    band: KVBandPlan | None = None


@dataclass
class ForwardContext:
    no_compile_layers: dict[str, Any]
    attn_metadata: dict[str, Any]
    append_metadata: dict[str, AppendMetadata]
    packed_kv: PackedKVPlan | None


_forward_context: ForwardContext | None = None


def get_forward_context() -> ForwardContext:
    assert _forward_context is not None, (
        "Forward context is not set. Use set_forward_context to set it."
    )
    return _forward_context


class set_forward_context:
    """Save/restore the process-global context around a forward."""

    def __init__(
        self,
        no_compile_layers: dict[str, Any],
        attn_metadata: dict[str, Any],
        append_metadata: dict[str, AppendMetadata],
        packed_kv: PackedKVPlan | None = None,
    ):
        self._ctx = ForwardContext(
            no_compile_layers=no_compile_layers,
            attn_metadata=attn_metadata,
            append_metadata=append_metadata,
            packed_kv=packed_kv,
        )

    def __enter__(self):
        global _forward_context
        self._prev = _forward_context
        _forward_context = self._ctx
        return self._ctx

    def __exit__(self, *exc):
        global _forward_context
        _forward_context = self._prev
