"""Python entry points for the CUDA INT4 paged-KV decode extension (``kv4rl_int4_kv``)."""

from __future__ import annotations

import functools
import math
from pathlib import Path

import torch

from kv4rl.quant.rollout import KVQuantSpec

from ...runtime.band import side_slot_count
from ..jit import Extension

# The decode kernel is register-bound, so residency is a thread count per SM whatever the block
# shape; the fragment layout's narrow blocks take the spill-free count. Four threads per q head.
RESIDENT_THREADS_PER_SM = 512
SPILL_FREE_THREADS_PER_SM = 384
THREADS_PER_QO_HEAD = 4


def resident_ctas_per_sm(num_qo_heads: int, num_kv_heads: int) -> int:
    """Decode CTAs one SM holds at these head counts; the split budget is one wave of them.

    GQA-4 blocks narrower than 128 threads need more registers, so they get the spill-free budget.
    """
    threads = THREADS_PER_QO_HEAD * num_qo_heads
    narrow = num_qo_heads // num_kv_heads == 4 and threads < 128
    return (SPILL_FREE_THREADS_PER_SM if narrow else RESIDENT_THREADS_PER_SM) // threads


_EXTENSION_NAME = "kv4rl_int4_kv"
_CSRC = Path(__file__).resolve().parent / "csrc"
_CUDA_FLAGS = ["-O3", "-std=c++17", "--use_fast_math", "--expt-relaxed-constexpr", "-Xptxas", "-v"]
_HOST_FLAGS = ["-O3"]
# Hash all of csrc, headers included, so a header edit invalidates the cached build.
_EXTENSION = Extension(name=_EXTENSION_NAME, sources=sorted(_CSRC.glob("*.cu")),
                       hash_inputs=lambda: sorted(_CSRC.iterdir()), host_flags=_HOST_FLAGS,
                       cuda_flags=_CUDA_FLAGS, op="decode")


def int4_paged_decode_attention_cuda(q_rot, codes_pool, meta_pool, kv_indptr, kv_indices,
                                     kv_last_page_len, spec: KVQuantSpec, sm_scale, out,
                                     partial_out, partial_lse, split_plan, *,
                                     rotate_q: bool = False, q8) -> None:
    """Split-KV paged decode off the INT4 pools, one query per sequence; ``q_rot`` is pre-rotated
    unless ``rotate_q``. Needs this step's published ``split_plan``; with a band, the truncated CSR.
    """
    head_dim = q_rot.shape[-1]
    if spec.bits not in (4, 8) or spec.group != head_dim or (spec.bits == 8 and not spec.integer):
        raise ValueError(
            f"int decode attention serves 4 or 8 bit INTEGER codes with one group per head, got "
            f"bits={spec.bits} integer={spec.integer} group={spec.group} head_dim={head_dim}"
        )
    _check_pools(codes_pool, meta_pool, spec, head_dim)
    load()
    torch.ops.kv4rl_int4_kv.decode(
        q_rot, codes_pool, meta_pool, kv_indptr, kv_indices, kv_last_page_len,
        out, partial_out, partial_lse, split_plan, sm_scale, _inv_sqrt(head_dim),
        bool(rotate_q and spec.rotate_k), side_slot_count(spec), *q8)


def q8_snap_cuda(q, q8, q8_natural, sm_scale, rotate_q: bool) -> None:
    """Snap the query onto the q8 grid once, in the decode's k order (``q8``) and in dim order
    (``q8_natural``, step not scaled by ``sm_scale``); bitwise equal to the in-kernel snap.
    """
    load()
    torch.ops.kv4rl_int4_kv.q8_snap(q, *q8, *q8_natural, sm_scale, _inv_sqrt(q.shape[-1]),
                                   bool(rotate_q))


def alloc_q8_snap(batch: int, num_qo_heads: int, head_dim: int, device):
    """Allocate ``((code, grid), (natural_code, natural_grid))`` for :func:`q8_snap_cuda`."""
    def pair():
        return (torch.empty(batch, num_qo_heads, head_dim, dtype=torch.int8, device=device),
                torch.empty(batch, num_qo_heads, 2, dtype=torch.float32, device=device))
    return pair(), pair()


def publish_decode_split_plan(kv_indptr, kv_last_page_len, partial_out, split_plan, batch,
                              page_size: int, side_slots: int = 0) -> None:
    """Fill ``split_plan`` once per step, before any layer decodes; it depends only on the depths.

    ``side_slots`` reserves the band's partials per sequence and must match the side grid exactly.
    """
    load()
    torch.ops.kv4rl_int4_kv.plan_splits(kv_indptr, kv_last_page_len, split_plan, batch,
                                       partial_out.shape[0], page_size, side_slots)


def plan_decode_splits(batch, num_qo_heads, num_kv_heads, head_dim, device, side_slots: int = 0):
    """Allocate flat-slot stage-1 partials (``1 + side_slots`` per sequence plus one CTA wave) and
    the plan: ``batch + 1`` offsets, then cold-work owners and output slots, each ``-1``-padded.
    """
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    reserved = (1 + side_slots) * batch
    slots = reserved + resident_ctas_per_sm(num_qo_heads, num_kv_heads) * sms
    return (torch.empty(slots, num_qo_heads, head_dim, dtype=torch.float32, device=device),
            torch.empty(slots, num_qo_heads, dtype=torch.float32, device=device),
            torch.empty(batch + 1 + 2 * slots, dtype=torch.int32, device=device))


def view_decode_splits(workspace, batch: int, max_batch: int, side_slots: int = 0):
    """View a max-width workspace at ``batch`` with the geometry a native allocation would have.

    Graphs sharing one workspace must run serially; passing the full one would change the splits.
    """
    if not 0 < batch <= max_batch or side_slots < 0:
        raise ValueError("require 0 < batch <= max_batch and nonnegative side_slots")
    partial_out, partial_lse, plan = workspace
    slots = partial_out.shape[0] - (1 + side_slots) * (max_batch - batch)
    return partial_out[:slots], partial_lse[:slots], plan[:batch + 1 + 2 * slots]


def _check_pools(codes_pool, meta_pool, spec: KVQuantSpec, head_dim: int) -> None:
    """Refuse a pool the kernel would silently index with the wrong strides."""
    if codes_pool.shape[4] * (8 // spec.bits) != head_dim:
        raise ValueError(
            f"code pool {tuple(codes_pool.shape)} does not carry {head_dim} codes of "
            f"{spec.bits} bits per (token, head)")
    if meta_pool.shape[4] != head_dim // spec.group or meta_pool.shape[5] != 2:
        raise ValueError(
            f"meta pool {tuple(meta_pool.shape)} does not carry (scale, min) per "
            f"{head_dim // spec.group} group(s) of head_dim {head_dim}")


@functools.lru_cache(maxsize=None)
def _inv_sqrt(dim: int) -> float:
    """fp32 ``1 / sqrt(dim)`` as the pool writer's rotation multiplies by; see
    ``triton.kv_quant._rotation_constants`` for why it is not ``1 / math.sqrt(dim)``.
    """
    return (torch.tensor(1.0) / torch.tensor(math.sqrt(dim), dtype=torch.float32)).item()



def load() -> None:
    _EXTENSION.load(_register_fakes)


def _register_fakes() -> None:
    torch.library.register_fake(f"{_EXTENSION_NAME}::q8_snap", _q8_snap_fake)
    torch.library.register_fake(f"{_EXTENSION_NAME}::decode", _decode_fake)
    torch.library.register_fake(f"{_EXTENSION_NAME}::plan_splits", _plan_splits_fake)


def _plan_splits_fake(kv_indptr, kv_last_page_len, plan, batch_size, slots, page_size,
                      side_slots) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""


def _q8_snap_fake(q, code, grid, natural, natural_grid, sm_scale, inv_sqrt_dim,
                  rotate_q) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""


def _decode_fake(q, codes, meta, kv_indptr, kv_indices, kv_last_page_len, out, partial_out,
                 partial_lse, plan, sm_scale, inv_sqrt_dim, rotate_q, side_slots, q8_code,
                 q8_grid) -> None:
    """Mutation-only op: the tracer needs the signature, not a shape computation."""
