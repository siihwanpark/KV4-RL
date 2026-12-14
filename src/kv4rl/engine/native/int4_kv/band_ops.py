"""Python entry points for the band (sink + window) kernels in the ``kv4rl_int4_kv`` extension."""

from __future__ import annotations

import functools

import torch

from kv4rl.quant.rollout import KVQuantSpec

from . import ops

SIDE_DTYPE = torch.int8
# A spare row above the sequences: the read slices it off and the write discards out-of-band tokens
# there instead of branching.
SIDE_SPARE_ROW = 1
# (score, value) arithmetic: int8 rows score on the integer tensor core; the value dot stays bf16
# because tf32 cannot hold an int8 row's ``code x fp16 scale`` exactly.
BAND_ARITHMETIC = ("int8", "bf16")


def band_write(k, v, codes_pool, meta_pool, batch_indices, positions, kv_indices, kv_indptr,
               kv_last_page_len, spec: KVQuantSpec, *, side, side_scale, slots) -> None:
    """Quantize ``k``/``v`` ``[nnz, kv_heads, head_dim]`` into the INT4 pools and the side pool rows."""
    nnz, kv_heads, head_dim = k.shape
    if spec.bits != 4 or spec.group != head_dim:
        raise ValueError(
            f"the band write is INT4 with one group per head, got bits={spec.bits} "
            f"group={spec.group} head_dim={head_dim}")
    band = spec.sink + spec.window
    if side.shape[0] != 2 or side.shape[2:] != (band, kv_heads, head_dim):
        raise ValueError(
            f"side pool {tuple(side.shape)} does not hold K and V over {band} = sink "
            f"{spec.sink} + window {spec.window} rows of {kv_heads} heads x {head_dim}")
    if side.shape[1] < slots.numel() + SIDE_SPARE_ROW:
        raise ValueError(f"side pool holds {side.shape[1]} rows for {slots.numel()} sequences, "
                         "leaving no discard row above them")
    if side_scale.shape != side.shape[:4]:
        raise ValueError(f"scale ring {tuple(side_scale.shape)} does not hold one scale per "
                         f"(K or V, row, band position, kv head) of {tuple(side.shape[:4])}")
    if nnz == 0:
        return
    _load_extension()
    torch.ops.kv4rl_int4_kv.band_write(
        k, v, codes_pool, meta_pool, batch_indices, positions, kv_indices, kv_indptr,
        kv_last_page_len, side, side_scale, slots, ops._inv_sqrt(head_dim), spec.sink, spec.window,
        spec.rotate_k)


def band_attention(q, side_k, side_v, side_scale_k, side_scale_v, slots, end, cold_end,
                   sink: int, window: int, sm_scale, partial_out, partial_lse, split_plan, *,
                   rotate_q: bool, q8_query) -> None:
    """Score rows ``[0, min(sink, end))`` and ``[cold_end, end)`` into each sequence's reserved slot,
    before the int4 decode. No defaults: a missed ``rotate_q`` would score silently wrong.
    """
    batch, qo_heads, head_dim = q.shape
    kv_heads = side_k.shape[2]
    band = sink + window
    if band <= 0:
        raise ValueError("side attention has no rows to score; this rung names no band")
    if q.dtype != torch.bfloat16 or head_dim != 128:
        raise ValueError(f"band attention takes a bf16 query of head_dim 128, got {q.dtype} "
                         f"and {head_dim}")
    if side_k.dtype != SIDE_DTYPE or side_v.dtype != side_k.dtype:
        raise ValueError(f"the band is stored as {SIDE_DTYPE}, got {side_k.dtype} / {side_v.dtype}")
    if side_k.shape[1:] != (band, kv_heads, head_dim) or side_v.shape != side_k.shape:
        raise ValueError(
            f"side pool {tuple(side_k.shape)} / {tuple(side_v.shape)} does not hold "
            f"{band} = sink {sink} + window {window} rows of {kv_heads} heads x {head_dim}")
    if side_k.stride() != side_v.stride():
        # One stride set covers both halves, which holds while they are views of one [2, ...] pool.
        raise ValueError(f"side pool halves are laid out differently: {side_k.stride()} vs "
                         f"{side_v.stride()}")
    if qo_heads % kv_heads or qo_heads // kv_heads not in (4, 8):
        raise ValueError(f"{qo_heads} q heads over {kv_heads} kv heads is not one of the group "
                         "widths the band kernel is instantiated for (4, 8)")
    _check_scales(side_scale_k, side_scale_v, side_k.shape[:3])
    # The kernel indexes the last axes without strides and stages rows with 16 B copies; a strided
    # view such as a fused-qkv slice would read a neighbouring projection as plausible attention.
    if (q.stride(2) != 1 or side_k.stride(3) != 1 or partial_out.stride(2) != 1
            or partial_lse.stride(1) != 1):
        raise ValueError(
            f"band attention needs a contiguous last axis on q {q.stride()}, the side pool "
            f"{side_k.stride()} and partial_out {partial_out.stride()}, and on partial_lse's heads "
            f"{partial_lse.stride()}")
    if q.data_ptr() % 16 or q.stride(0) % 8 or q.stride(1) % 8:
        raise ValueError(f"band attention stages a head's quarter with 16 B loads; q at "
                         f"{q.data_ptr():#x} strides {q.stride()} is not aligned for them")
    if side_k.data_ptr() % 16 or (side_k.stride(1) * side_k.element_size()) % 16:
        raise ValueError(f"band attention copies a pool row 16 B at a time; the side pool at "
                         f"{side_k.data_ptr():#x} stride {side_k.stride()} is not aligned for it")

    _load_extension()
    torch.ops.kv4rl_int4_kv.band_attention(
        q, side_k, side_v, side_scale_k, side_scale_v, slots, end, cold_end, sink, window,
        sm_scale, partial_out, partial_lse, split_plan, *q8_query, bool(rotate_q),
        ops._inv_sqrt(head_dim))


def _check_scales(side_scale_k, side_scale_v, rows) -> None:
    for name, scale in (("k", side_scale_k), ("v", side_scale_v)):
        if scale is None:
            raise ValueError(f"an int8 band's {name} rows are codes; they need their scale pool")
        if scale.dtype != torch.float16 or tuple(scale.shape) != tuple(rows):
            raise ValueError(f"int8 side scale {name} is {scale.dtype} {tuple(scale.shape)}, not "
                             f"fp16 {tuple(rows)}")
        if scale.stride(2) != 1:
            raise ValueError(f"int8 side scale {name} needs a contiguous kv-head axis, got "
                             f"{scale.stride()}")


def band_publish(kv_indptr, kv_indices, kv_last_page_len, batch: int, page_size: int, sink: int,
                 window: int, out_indptr, out_indices, out_last_page_len, out_end, out_cold_end,
                 out_active) -> None:
    """Truncate the decode CSR to the int4 keys ``[sink, cold_end)`` and publish each sequence's
    ``end``, ``cold_end`` and ``active`` band window, in one capturable launch.
    """
    if sink % page_size:
        raise ValueError(f"the band's sink {sink} must be a whole number of {page_size}-page(s) "
                         "for the truncated CSR to open at a page boundary")
    _load_extension()
    torch.ops.kv4rl_int4_kv.band_publish(
        kv_indptr, kv_indices, kv_last_page_len, out_indptr, out_indices, out_last_page_len,
        out_end, out_cold_end, out_active, batch, page_size, sink, window)


def prefill_assemble(codes_pool, meta_pool, side, side_scale, k, v, key, value, kv_indptr,
                     qo_indptr, prefix_lens, page_indptr, page_indices, slots,
                     spec: KVQuantSpec) -> None:
    """Build the prefill group's ragged KV into ``key``/``value``: restored prefix, then raw chunk.

    ``prefix_lens`` are PRE-append; ``kv_indptr`` indexes the destination, ``qo_indptr`` the chunk.
    """
    kv_heads, head_dim = k.shape[1], k.shape[2]
    if spec.bits not in (4, 8) or spec.group != head_dim or (spec.bits == 8 and not spec.integer):
        raise ValueError(
            f"the prefill assemble restores 4- or 8-bit INTEGER codes with one group per head, "
            f"got bits={spec.bits} integer={spec.integer} "
            f"group={spec.group} head_dim={head_dim}")
    band = spec.sink + spec.window
    if (side is not None) != bool(band):
        raise ValueError(f"a band of {band} rows {'needs' if side is None else 'has no use for'} "
                         "a side pool")
    if (side_scale is not None) != (side is not None):
        raise ValueError("an int8 band needs a scale ring" if side_scale is None
                         else "a rung with no band takes no scale ring")
    if key.shape[1:] != (kv_heads, head_dim) or value.shape != key.shape:
        raise ValueError(f"assemble destination {tuple(key.shape)} / {tuple(value.shape)} does not "
                         f"hold {kv_heads} heads x {head_dim} the raw chunk is shaped in")
    _load_extension()
    torch.ops.kv4rl_int4_kv.prefill_assemble(
        codes_pool, meta_pool, side, side_scale, k, v, key, value, kv_indptr, qo_indptr,
        prefix_lens, page_indptr, page_indices, slots, spec.sink, spec.window,
        ops._inv_sqrt(head_dim), spec.rotate_k)



def _load_extension() -> None:
    ops.load()
    _register_fakes()


@functools.cache
def _register_fakes() -> None:
    # Not folded into ``ops``'s callback: ``Extension.load`` runs it only on first load, so an
    # ops-first process would leave these unregistered.
    torch.library.register_fake("kv4rl_int4_kv::band_attention", _band_attention_fake)
    torch.library.register_fake("kv4rl_int4_kv::band_write", _band_write_fake)
    torch.library.register_fake("kv4rl_int4_kv::band_publish", _band_publish_fake)
    torch.library.register_fake("kv4rl_int4_kv::prefill_assemble", _prefill_assemble_fake)


def _band_write_fake(k, v, codes, meta, batch_indices, positions, kv_indices, kv_indptr,
                     kv_last_page_len, side, side_scale, slots, inv_sqrt_dim, sink, window,
                     rotate_k) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""


def _band_publish_fake(kv_indptr, kv_indices, kv_last_page_len, out_indptr, out_indices,
                       out_last_page_len, out_end, out_cold_end, out_active, batch_size, page_size,
                       sink, window) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""


def _prefill_assemble_fake(codes, meta, side, side_scale, raw_k, raw_v, key, value, kv_indptr,
                           qo_indptr, prefix_lens, page_indptr, page_indices, slots, sink, window,
                           inv_sqrt_dim, rotate_k) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""


def _band_attention_fake(q, side_k, side_v, side_scale_k, side_scale_v, slots, end, cold_end,
                         sink, window, sm_scale, partial_out, partial_lse, split_plan, q8_code,
                         q8_grid, rotate_q, inv_sqrt_dim) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""
