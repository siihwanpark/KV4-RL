"""Triton rotate + quantize write of new K/V tokens into the paged integer code and meta pools."""
from __future__ import annotations

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...quant.rollout import KVQuantSpec


@triton.jit
def _fwht(x, DIM: tl.constexpr, LOG: tl.constexpr, INV_SQRT_DIM: tl.constexpr):
    """Orthonormal Walsh-Hadamard over the last axis.
    Stage ``s`` pairs ``i`` with ``i ^ 2**s``; the fixed add order and normalization-last keep codes reproducible."""
    i = tl.arange(0, DIM)
    for s in tl.static_range(0, LOG):
        partner = tl.gather(x, i ^ (1 << s), 0)
        x = tl.where(((i >> s) & 1) == 0, x + partner, partner - x)
    return x * INV_SQRT_DIM


@triton.jit
def _rotate_quantize_write_kernel(
    k_ptr, v_ptr, codes_ptr, meta_ptr,
    batch_indices_ptr, positions_ptr, kv_indices_ptr, kv_indptr_ptr,
    stride_kt, stride_kh, stride_vt, stride_vh,
    stride_cp, stride_ckv, stride_cs, stride_ch,
    stride_mp, stride_mkv, stride_ms, stride_mh, stride_mg,
    HEAD_DIM: tl.constexpr, LOG_DIM: tl.constexpr, INV_SQRT_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr, BITS: tl.constexpr, GROUP: tl.constexpr, ROTATE_K: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.load(batch_indices_ptr + token)
    pos = tl.load(positions_ptr + token)
    page = tl.load(kv_indices_ptr + tl.load(kv_indptr_ptr + seq) + pos // PAGE_SIZE).to(tl.int64)
    slot = pos % PAGE_SIZE

    offs_d = tl.arange(0, HEAD_DIM)
    k = tl.load(k_ptr + token * stride_kt + head * stride_kh + offs_d).to(tl.float32)
    v = tl.load(v_ptr + token * stride_vt + head * stride_vh + offs_d).to(tl.float32)
    if ROTATE_K:
        k = _fwht(k, HEAD_DIM, LOG_DIM, INV_SQRT_DIM)

    codes = codes_ptr + page * stride_cp + slot * stride_cs + head * stride_ch
    meta = meta_ptr + page * stride_mp + slot * stride_ms + head * stride_mh
    row = tl.arange(0, HEAD_DIM * BITS // 8)
    if BITS == 8:
        # Eight-bit codes are integer only; K and V land in the order the decode's integer passes read.
        _encode_store(k, codes, _k_q8_offsets(HEAD_DIM), meta, stride_mg, HEAD_DIM, BITS, GROUP)
        _encode_store(v, codes_ptr + page * stride_cp + stride_ckv + head * stride_ch,
                      _v_fragment_offsets8(slot, stride_cs, HEAD_DIM), meta + stride_mkv,
                      stride_mg, HEAD_DIM, BITS, GROUP)
    else:
        _encode_store(k, codes, row, meta, stride_mg, HEAD_DIM, BITS, GROUP)
        _encode_store(v, codes_ptr + page * stride_cp + stride_ckv + head * stride_ch,
                      _v_fragment_offsets(slot, stride_cs, HEAD_DIM), meta + stride_mkv,
                      stride_mg, HEAD_DIM, BITS, GROUP)


@triton.jit
def _v_fragment_offsets(slot, stride_slot, HEAD_DIM: tl.constexpr):
    """Byte offsets of token ``slot``'s V codes laid out as the CUDA decode's value-mma A fragment.
    ``ldmatrix`` cannot gather nibbles; each byte has one owning token, so concurrent writers never share one."""
    j = tl.arange(0, HEAD_DIM // 2)
    tile_row = (2 * (j // 16) + (j % 2)) * 8 + ((j // 2) % 8)
    addr = tile_row * 16 + ((slot % 8) // 2) * 4 + (slot // 8) + 2 * (slot % 2)
    return (addr // 64) * stride_slot + (addr % 64)


@triton.jit
def _k_q8_offsets(HEAD_DIM: tl.constexpr):
    """Byte offsets of eight-bit K codes in the order the decode's integer score pass reads its mma A operand.
    At four bits the nibble unpack yields this order for free."""
    d = tl.arange(0, HEAD_DIM)
    q = d // 32
    t = (d % 32) // 8
    r = d % 8
    return 32 * t + 8 * q + 4 * (r % 2) + ((r // 2) % 4)


@triton.jit
def _v_fragment_offsets8(slot, stride_slot, HEAD_DIM: tl.constexpr):
    """:func:`_v_fragment_offsets` at one code per byte: each lane's word widens to eight bytes,
    even dims in the low half and odd dims in the high half."""
    d = tl.arange(0, HEAD_DIM)
    j = d // 2
    tile_row = (2 * (j // 16) + (j % 2)) * 8 + ((j // 2) % 8)
    addr = tile_row * 16 + ((slot % 8) // 2) * 4 + (slot // 8) + 2 * (slot % 2)
    off = addr % 64
    wide = (addr // 64) * 128 + 8 * (off // 4) + (off % 4) + 4 * (d % 2)
    return (wide // 128) * stride_slot + (wide % 128)


@triton.jit
def _encode_store(x, codes_ptr, code_offs, meta_ptr, stride_meta_group,
                  HEAD_DIM: tl.constexpr, BITS: tl.constexpr, GROUP: tl.constexpr):
    """One (token, head) fp32 vector -> packed codes at ``code_offs`` + fp16 (scale, min) meta.
    ``min`` is rounded to fp16 before ``scale`` is derived; both divides are spelled out to fix their rounding."""
    QMAX: tl.constexpr = float((1 << BITS) - 1)
    INV_QMAX: tl.constexpr = 1.0 / QMAX
    PER: tl.constexpr = 8 // BITS
    NUM_GROUPS: tl.constexpr = HEAD_DIM // GROUP

    xg = tl.reshape(x, [NUM_GROUPS, GROUP])
    mn = tl.min(xg, 1).to(tl.float16)
    mn_f = mn.to(tl.float32)
    scale = ((tl.max(xg, 1) - mn_f) * INV_QMAX).to(tl.float16)
    s = tl.maximum(scale.to(tl.float32), 1e-8)
    q = libdevice.rint(libdevice.div_rn(xg - mn_f[:, None], s[:, None]))
    q = tl.minimum(tl.maximum(q, 0.0), QMAX).to(tl.int32)

    codes = tl.sum(tl.reshape(q, [HEAD_DIM // PER, PER]) << (BITS * tl.arange(0, PER))[None, :], 1)
    tl.store(codes_ptr + code_offs, codes.to(tl.uint8))
    offs_group = tl.arange(0, NUM_GROUPS) * stride_meta_group
    tl.store(meta_ptr + offs_group, scale)
    tl.store(meta_ptr + offs_group + 1, mn)


def kv_quant_write_triton(k, v, codes_pool, meta_pool, batch_indices, positions,
                          kv_indices, kv_indptr, spec: KVQuantSpec) -> None:
    """Quantize ``k``/``v`` ``[nnz, kv_heads, head_dim]`` into the paged code + meta pools.
    Append indexing follows ``flashinfer.append_paged_kv_cache`` (``batch_indices``, ``positions``)."""
    _check_pools(codes_pool, meta_pool, spec)
    nnz, kv_heads, head_dim = k.shape
    if nnz == 0:
        return
    log_dim, inv_sqrt = _rotation_constants(head_dim)
    _rotate_quantize_write_kernel[(nnz, kv_heads)](
        k, v, codes_pool, meta_pool,
        batch_indices, positions, kv_indices, kv_indptr,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        codes_pool.stride(0), codes_pool.stride(1), codes_pool.stride(2), codes_pool.stride(3),
        meta_pool.stride(0), meta_pool.stride(1), meta_pool.stride(2), meta_pool.stride(3),
        meta_pool.stride(4),
        HEAD_DIM=head_dim, LOG_DIM=log_dim, INV_SQRT_DIM=inv_sqrt,
        PAGE_SIZE=codes_pool.shape[2], BITS=spec.bits, GROUP=spec.group,
        ROTATE_K=spec.rotate_k, num_warps=1,
    )


@lru_cache(maxsize=None)
def _rotation_constants(dim: int) -> tuple[int, float]:
    """``(log2(dim), 1/sqrt(dim))`` with the reciprocal rounded as ATen's scalar divide rounds it.
    Cached to keep the CPU tensor round trip and sync off every launch."""
    return (int(math.log2(dim)),
            (torch.tensor(1.0) / torch.tensor(math.sqrt(dim), dtype=torch.float32)).item())


def _check_pools(codes_pool, meta_pool, spec: KVQuantSpec) -> None:
    if spec.bits not in (4, 8) or (spec.bits == 8 and not spec.integer):
        raise ValueError(f"paged INT-b pools carry 4 or 8 bit codes and eight only as the "
                         f"INTEGER rung; got bits={spec.bits} integer={spec.integer}")
    head_dim = codes_pool.shape[4] * (8 // spec.bits)
    if head_dim % spec.group:
        raise ValueError(f"head_dim {head_dim} not divisible by group {spec.group}")
    if meta_pool.shape[4] != head_dim // spec.group or meta_pool.shape[5] != 2:
        raise ValueError(
            f"meta pool {tuple(meta_pool.shape)} does not carry (scale, min) per "
            f"{head_dim // spec.group} group(s) of head_dim {head_dim}"
        )
    if meta_pool.stride(5) != 1:
        # The kernels read min one element past scale rather than through a stride of its own.
        raise ValueError("meta pool's (scale, min) pair must be adjacent, stride is "
                         f"{meta_pool.stride(5)}")
