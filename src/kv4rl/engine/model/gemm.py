"""Quantized GEMM paths and in-place refreshed weight copies for the rollout model."""
from __future__ import annotations

import bisect
import functools
import time
from collections.abc import Iterable
from typing import NamedTuple

import torch
import torch.library
import vllm._custom_ops  # noqa: F401 — its import is what registers torch.ops._C
# Registers torch.ops.vllm.padded_cutlass.
import vllm.model_executor.layers.quantization.utils.fp8_utils  # noqa: F401
from torch import Tensor
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32)
from vllm.scalar_type import scalar_types

from kv4rl.engine.native.w4a8 import ops as w4a8_ops
from kv4rl.engine.native.w8a8 import ops as w8a8_ops
from kv4rl.quant.pack import pack_to_int32
from kv4rl.quant.rollout import DEFAULT_ROT_BLOCK, E4M3_MAX, WA_BLOCK, fp8_group_scales
from kv4rl.quant.schemes import rtn_quantize_weight

# Row count at which the int4 dispatch switches from Marlin to Machete.
MACHETE_MIN_M = 64
# Tuned Machete schedule per exact (rows, in, out, asymmetric).
_TUNED_SCHEDULES: dict[tuple[int, int, int, bool], str] = {}
# Per (in, out, asymmetric): the tuned widths and, per gap, the schedule both ends agree on, else None.
# The winning tile is not monotone in M, so a gap whose ends disagree keeps the heuristic.
_TUNED_SPANS: dict[tuple[int, int, bool], tuple[list[int], list[str | None]]] = {}
# Calls per captured graph (amortising host launch as a captured step does), warmups and replays.
TUNE_CHAIN, TUNE_WARMUPS, TUNE_REPLAYS = 4, 2, 10
# A schedule displaces the incumbent only by more than the timer's repeat spread; ties keep the heuristic.
TUNE_MARGIN = 0.02
# The w8a8 op's operand grid (``element``) for each 8-bit W/A format.
W8A8_ELEMENTS = {"fp8": "fp8", "int8-rot": "int8"}


class Rotation(NamedTuple):
    """Block-Hadamard width of one projection's ``int8-rot`` rotation; per rung because the TP shard
    bounds the largest block that tiles it."""
    block: int = DEFAULT_ROT_BLOCK


def quantized_linear(x: Tensor, derived: "DerivedWeights") -> Tensor:
    """``x @ w.T`` against a derived copy, in whichever format that copy holds."""
    if derived.fmt == "fp8":
        return fp8_linear(x, derived)
    if derived.fmt == "fp8-blk":
        return fp8_blk_linear(x, derived)
    if derived.fmt == "int8-rot":
        return int8_linear(x, derived)
    if derived.fmt == "int4-g128-fp8s":
        return w4a8_linear(x, derived)
    return int4_linear(x, derived)


def fp8_linear(x: Tensor, derived: "DerivedWeights") -> Tensor:
    """The kernel wants a column-major right operand, which ``.t()`` of the contiguous copy gives."""
    x_fp8, x_scale = quantize_rowwise(x)
    return w8a8_ops.w8a8_mm(x_fp8, derived.fp8.t(), x_scale, derived.fp8_scale.t(),
                            derived.workspace)


def quantize_rowwise(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row e4m3 codes and their fp32 scale."""
    scale = x.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / E4M3_MAX
    return (x / scale).to(torch.float8_e4m3fn), scale


def fp8_blk_linear(x: Tensor, derived: "DerivedWeights") -> Tensor:
    """DeepGEMM when available (quantizes the activation in-kernel), else our prologue + CUTLASS.

    ``use_deep_gemm_e8m0`` is pinned False: True rounds scales to powers of two, a different grid."""
    if _deepgemm_blockscale_available():
        return torch.ops.vllm.flashinfer_fp8_blockscale_gemm(
            input=x, weight=derived.blk_fp8, weight_scale=derived.blk_scale,
            group_size=WA_BLOCK, use_deep_gemm_e8m0=False)
    codes, scale = quantize_blockwise(x)
    return torch.ops.vllm.padded_cutlass(codes, derived.blk_fp8, scale, derived.blk_scale,
                                         [WA_BLOCK, WA_BLOCK], x.dtype)


@torch.compiler.assume_constant_result
def _deepgemm_blockscale_available() -> bool:
    """Baked in at trace time: tracing the query reaches ``find_spec``, which fullgraph refuses."""
    return _query_deepgemm_blockscale()


@functools.cache
def _query_deepgemm_blockscale() -> bool:
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    return bool(fp8_utils.is_flashinfer_fp8_blockscale_gemm_supported())


def quantize_blockwise(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-128-group e4m3 codes and fp32 scales, the scales column-major as CUTLASS reads them."""
    groups = x.shape[-1] // WA_BLOCK
    xf = x.float().reshape(-1, groups, WA_BLOCK)
    scale = xf.abs().amax(-1).clamp_min(1e-12) / E4M3_MAX
    codes = (xf / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(x.shape)
    return codes, scale.t().contiguous().t()


def tune_w8a8_schedules(derived: Iterable["DerivedWeights"], widths: Iterable[int]) -> float:
    """Time every compiled w8a8 config per (grid, shape, width) into the op's table; returns seconds.

    Workspaces are re-reserved for stream-K winners here, before capture fixes their pointers."""
    started = time.perf_counter()
    copies = [d for d in derived if d.fmt in W8A8_ELEMENTS]
    rows = sorted(set(widths))
    if not copies or not rows:
        return 0.0
    candidates = ([(schedule, False) for schedule in w8a8_ops.schedules()]
                  + [(schedule, True) for schedule in w8a8_ops.schedules(stream_k=True)])
    # Cleared so every candidate is ranked against the op's rule, not a previous tune's winner.
    w8a8_ops.clear_tuned_schedules()
    pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
    anchor = _pool_anchor(pool, copies[0].w8a8_codes.device)   # noqa: F841 -- held, not read
    for d in _w8a8_shapes(copies):
        element = W8A8_ELEMENTS[d.fmt]
        workspace = _probe_workspace(d, rows, candidates)
        x = torch.randn(rows[-1], d.size_k, device=d.w8a8_codes.device, dtype=torch.bfloat16)
        # Timing depends only on operand width, so the plain prologue stands in for the rotated one.
        codes, scale = quantize_rowwise(x) if d.fmt == "fp8" else quantize_rowwise_int8(x)
        for m in rows:
            best = _time_w8a8(codes[:m], scale[:m], d, None, None, workspace, pool, stream)
            winner = None
            for schedule, stream_k in candidates:
                took = _time_w8a8(codes[:m], scale[:m], d, schedule, stream_k, workspace, pool,
                                  stream)
                if took < best * (1.0 - TUNE_MARGIN):
                    best, winner = took, (schedule, stream_k)
            if winner is not None:
                w8a8_ops.set_tuned_schedule(m, d.size_n, d.size_k, *winner, element=element)
    for d in copies:
        d.reserve_w8a8_workspace(rows)
    return time.perf_counter() - started


def _w8a8_shapes(copies: list["DerivedWeights"]) -> list["DerivedWeights"]:
    """One copy per distinct (grid, weight shape); the first wins for determinism."""
    by_shape: dict[tuple[str, int, int], "DerivedWeights"] = {}
    for d in copies:
        by_shape.setdefault((W8A8_ELEMENTS[d.fmt], d.size_n, d.size_k), d)
    return list(by_shape.values())


def _probe_workspace(d: "DerivedWeights", rows: list[int], candidates: list[tuple[str, bool]]
                     ) -> Tensor:
    """Tune-only stream-K scratch sized for the worst candidate at any width."""
    element = W8A8_ELEMENTS[d.fmt]
    most = max(w8a8_ops.workspace_bytes(d.size_n, d.size_k, m, schedule=schedule,
                                        stream_k=stream_k, element=element)
               for m in rows for schedule, stream_k in candidates)
    return torch.empty(most, dtype=torch.uint8, device=d.w8a8_codes.device)


def _time_w8a8(codes: Tensor, scale: Tensor, d: "DerivedWeights", schedule: str | None,
               stream_k: bool | None, workspace: Tensor, pool, stream) -> float:
    """us per call for one config on the grid ``d`` holds; ``None`` times the op's per-width rule."""
    if d.fmt == "fp8":
        return _time_captured(
            lambda: w8a8_ops.w8a8_mm(codes, d.fp8.t(), scale, d.fp8_scale.t(), workspace,
                                     schedule=schedule, stream_k=stream_k),
            pool, stream)
    return _time_captured(
        lambda: w8a8_ops.int8_mm(codes, d.int8.t(), scale, d.int8_scale.t(), workspace,
                                 schedule=schedule, stream_k=stream_k),
        pool, stream)


def int8_linear(x: Tensor, derived: "DerivedWeights") -> Tensor:
    """``x W^T = (xH)(WH)^T`` with ``WH`` folded at derive time; the prologue kernel rotates and
    quantizes the activation in one pass."""
    codes, scale = w8a8_ops.rotate_quantize_rowwise(x, derived.rotation.block)
    return w8a8_ops.int8_mm(codes, derived.int8.t(), scale, derived.int8_scale.t(),
                            derived.workspace)


def quantize_rowwise_int8(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row symmetric INT8 codes and their unfloored fp32 scale, so an all-zero row dequantizes to
    zero; the floor guards only the divide."""
    scale = x.float().abs().amax(-1, keepdim=True) / 127
    codes = torch.round(x.float() / scale.clamp_min(1e-12)).clamp_(-127, 127)
    return codes.to(torch.int8), scale


def int4_linear(x: Tensor, derived: "DerivedWeights") -> Tensor:
    """The awq fold divides the activation rather than the weight, outside the op so Inductor can fuse
    it into the producer."""
    if derived.in_scale_recip is not None:
        x = x * derived.in_scale_recip
    return torch.ops.kv4rl.int4_gemm(
        x, derived.marlin_q, derived.marlin_s, derived.marlin_qz, derived.workspace,
        derived.machete_q, derived.machete_s, derived.machete_zp)


@torch.library.custom_op("kv4rl::int4_gemm", mutates_args=("workspace",))
def int4_gemm(x: Tensor, marlin_q: Tensor, marlin_s: Tensor, marlin_qz: Tensor | None,
              workspace: Tensor, machete_q: Tensor | None, machete_s: Tensor | None,
              machete_zp: Tensor | None) -> Tensor:
    """Marlin below :data:`MACHETE_MIN_M` rows or for a copy without a Machete layout, Machete
    otherwise. An opaque op so the row test runs per call; inside the guard-free compiled forward it
    would be answered once at the first width."""
    asymmetric = marlin_qz is not None
    b_type = scalar_types.uint4 if asymmetric else scalar_types.uint4b8
    size_n = marlin_s.shape[1]
    if machete_q is None or uses_fused_marlin(x):
        return torch.ops._C.marlin_gemm(
            x, None, marlin_q, None, marlin_s, None, None, marlin_qz, None, None, workspace,
            b_type.id, x.shape[0], size_n, x.shape[1], True, False, True, False)
    schedule = tuned_schedule(x.shape[0], x.shape[1], size_n, asymmetric)
    return torch.ops._C.machete_mm(
        x, machete_q, b_type.id, None, machete_s, machete_zp, 128, None, None, schedule)


@int4_gemm.register_fake
def _(x: Tensor, marlin_q: Tensor, marlin_s: Tensor, marlin_qz: Tensor | None,
      workspace: Tensor, machete_q: Tensor | None, machete_s: Tensor | None,
      machete_zp: Tensor | None) -> Tensor:
    return x.new_empty(x.shape[0], marlin_s.shape[1])


def tuned_schedule(rows: int, size_k: int, size_n: int, asymmetric: bool) -> str | None:
    """The tuned Machete schedule: exact row count first, else the enclosing span; ``None`` means the
    kernel's heuristic."""
    exact = _TUNED_SCHEDULES.get((rows, size_k, size_n, asymmetric))
    if exact is not None:
        return exact
    span = _TUNED_SPANS.get((size_k, size_n, asymmetric))
    if span is None:
        return None
    widths, schedules = span
    index = bisect.bisect_right(widths, rows) - 1
    return schedules[index] if index >= 0 else None


def uses_fused_marlin(x: Tensor) -> bool:
    """Which side of ``int4_gemm``'s M split a 2-D ``x`` resolves to."""
    return x.shape[0] < MACHETE_MIN_M


def w4a8_linear(x: Tensor, derived: "DerivedWeights") -> Tensor:
    """Int4 codes with an e4m3 group scale. The activation quantization stays elementwise so Inductor
    folds it into the producer; tile and scheduler are chosen inside the op, as in :func:`int4_gemm`."""
    x_fp8, x_scale = quantize_rowwise(x)
    return w4a8_ops.w4a8_mm(x_fp8, derived.w4a8_q, derived.w4a8_s, derived.w4a8_chan,
                            x_scale.view(-1), derived.w4a8_workspace)


def prefill_widths(widest: int, above: int) -> tuple[int, ...]:
    """Two widths per octave in ``(above, widest]``: a span is served only where its ends agree, so a
    finer ladder leaves narrower gaps undecided."""
    candidates = (m for octave in range(1, widest.bit_length() + 1)
                  for m in (1 << octave, 3 << (octave - 1)))
    return tuple(sorted({m for m in candidates if above < m <= widest}))


def tune_machete_schedules(derived: Iterable["DerivedWeights"], widths: Iterable[int]) -> float:
    """Fill the exact and span tables by timing every Machete schedule per (shape, width); returns
    seconds. Widths below :data:`MACHETE_MIN_M` go to Marlin and are skipped."""
    started = time.perf_counter()
    rows = sorted(m for m in set(widths) if m >= MACHETE_MIN_M)
    shapes = _tunable_shapes(derived)
    if not rows or not shapes:
        return 0.0
    # Cleared first for the reason :func:`tune_w8a8_schedules` gives at its own clear.
    _TUNED_SCHEDULES.clear()
    _TUNED_SPANS.clear()
    # One pool and one warmup stream for all captures: the allocator pins freed blocks to their
    # stream, so a fresh stream per candidate would strand every warmup's output.
    pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
    anchor = _pool_anchor(pool, shapes[0].machete_q.device)    # noqa: F841 -- held, not read
    for d in shapes:
        # Without the zeros dtype the query answers for a zero-point-free kernel, and the asymmetric
        # grid would get an empty schedule list.
        schedules = torch.ops._C.machete_supported_schedules(
            torch.bfloat16, d.b_type_id, torch.bfloat16,
            None if d.machete_zp is None else torch.bfloat16, None, None, None)
        x = torch.randn(rows[-1], d.size_k, device=d.machete_q.device, dtype=torch.bfloat16)
        winners: list[str | None] = []
        for m in rows:
            incumbent, winner = _time_machete(x[:m], d, None, pool, stream), None
            for schedule in schedules:
                candidate = _time_machete(x[:m], d, schedule, pool, stream)
                if candidate < incumbent * (1.0 - TUNE_MARGIN):
                    incumbent, winner = candidate, schedule
            winners.append(winner)
            if winner is not None:
                _TUNED_SCHEDULES[(m, d.size_k, d.size_n, d.machete_zp is not None)] = winner
        # The last width closes no gap, so it carries None.
        _TUNED_SPANS[(d.size_k, d.size_n, d.machete_zp is not None)] = (
            rows, [lo if lo == hi else None for lo, hi in zip(winners, winners[1:])] + [None])
    return time.perf_counter() - started


def _tunable_shapes(derived: Iterable["DerivedWeights"]) -> list["DerivedWeights"]:
    """One Machete-backed copy per distinct (shape, grid); the first wins for determinism."""
    by_key: dict[tuple[int, int, bool], "DerivedWeights"] = {}
    for d in derived:
        if d.machete_q is not None:
            by_key.setdefault((d.size_k, d.size_n, d.machete_zp is not None), d)
    return list(by_key.values())


def _time_machete(x: Tensor, d: "DerivedWeights", schedule: str | None, pool, stream) -> float:
    """us per call for one Machete schedule; ``None`` times the kernel's own heuristic."""
    return _time_captured(
        lambda: torch.ops._C.machete_mm(x, d.machete_q, d.b_type_id, None, d.machete_s,
                                        d.machete_zp, 128, None, None, schedule),
        pool, stream)


def _pool_anchor(pool, device) -> "torch.cuda.CUDAGraph":
    """A graph held for a tune's lifetime so the shared pool's use count never reaches zero: under
    ``expandable_segments`` a released pool trips an allocator assert on the next capture."""
    probe = torch.zeros(1, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        probe.add_(1)
    return graph


def _time_captured(call, pool, stream) -> float:
    """us per call under CUDA-graph replay, as a captured step runs it. Outputs stay alive for the
    chain so the calls do not write into each other's freed blocks."""
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(TUNE_WARMUPS):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        outputs = [call() for _ in range(TUNE_CHAIN)]           # noqa: F841 -- held, not read
    for _ in range(TUNE_WARMUPS):
        graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(TUNE_REPLAYS):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / TUNE_REPLAYS / TUNE_CHAIN * 1e3


@torch.no_grad()
def int4_codes(w: Tensor, in_scale: Tensor | None) -> tuple[Tensor, Tensor, Tensor | None]:
    """Int4-g128 RTN codes of a [out, in] weight. ``in_scale`` selects the asymmetric awq grid over
    ``w * in_scale``, and the caller owes the activation the matching division."""
    if in_scale is None:
        return rtn_quantize_weight(w, bits=4, group_size=128, symmetric=True)
    return rtn_quantize_weight(w.float() * in_scale, bits=4, group_size=128, symmetric=False)


def pack_int4_marlin(q: Tensor, scales: Tensor, zp: Tensor | None, size_k: int,
                     size_n: int) -> tuple[Tensor, Tensor, Tensor | None]:
    """Codes → Marlin's tile layout."""
    return _marlin_prepare(pack_to_int32(q, 4), scales.to(torch.bfloat16), zp, size_k, size_n)


def _marlin_prepare(qweight_native: Tensor, scales_native: Tensor, qzeros_native: Tensor | None,
                    size_k: int, size_n: int) -> tuple[Tensor, Tensor, Tensor | None]:
    """Native ``[N, K // 8]`` int32 codes, ``[N, num_groups]`` scales and, for the asymmetric grid,
    ``[N, num_groups]`` unsigned zero points -> the three operands ``marlin_gemm`` reads."""
    # Transpose to GPTQ layout [K // pf, N] before the repack.
    b_q_gptq = qweight_native.T.contiguous()
    marlin_qweight = torch.ops._C.gptq_marlin_repack(
        b_q_gptq, torch.empty(0, dtype=torch.int32, device=b_q_gptq.device), size_k, size_n, 4, False)

    scales_gptq = scales_native.T.contiguous()
    marlin_scales = _marlin_permute_scales(scales_gptq, size_k, size_n, 128)

    if qzeros_native is None:
        return marlin_qweight, marlin_scales, None
    qzeros_gptq = qzeros_native.T.contiguous()
    marlin_qzeros = _marlin_permute_zero_points(qzeros_gptq, size_k, size_n, 128)
    return marlin_qweight, marlin_scales, marlin_qzeros


# Permutation tables match vLLM's marlin_utils.get_scale_perms; zero points additionally take an
# MMA-fragment interleave before packing.


def _build_scale_perm() -> list[int]:
    perm: list[int] = []
    for i in range(8):
        perm.extend([i + 8 * j for j in range(8)])
    return perm


def _build_scale_perm_single() -> list[int]:
    perm: list[int] = []
    for i in range(4):
        perm.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return perm


_SCALE_PERM = _build_scale_perm()
_SCALE_PERM_SINGLE = _build_scale_perm_single()


_ZP_INTERLEAVE_4 = [0, 2, 4, 6, 1, 3, 5, 7]


def _scale_perm_for(size_k: int, group_size: int) -> list[int]:
    is_grouped = group_size != -1 and group_size < size_k
    return _SCALE_PERM if is_grouped else _SCALE_PERM_SINGLE


def _marlin_permute_scales(
    scales_gptq: Tensor,
    size_k: int,
    size_n: int,
    group_size: int,
) -> Tensor:
    """Marlin's scale fragment permutation on GPTQ-layout ``[num_groups, N]`` scales."""
    perm = _scale_perm_for(size_k, group_size)
    s = scales_gptq.reshape(-1, len(perm))[:, perm]
    return s.reshape(-1, size_n).contiguous()


def _marlin_permute_zero_points(
    qzeros_gptq: Tensor,
    size_k: int,
    size_n: int,
    group_size: int,
) -> Tensor:
    """Port of vLLM's ``marlin_zero_points`` (GPTQ path): unsigned ``[num_groups, N]`` zero points ->
    permuted, interleaved and packed int32 ``[num_groups, N / 8]``."""
    qz = qzeros_gptq.to(torch.int32)

    perm = _scale_perm_for(size_k, group_size)
    qz = qz.reshape(-1, len(perm))[:, perm]

    interleave_t = torch.tensor(_ZP_INTERLEAVE_4, dtype=torch.long, device=qz.device)
    qz = qz.reshape(-1, len(interleave_t))[:, interleave_t].flatten()

    qz = qz.reshape(-1, size_n).contiguous()
    return pack_to_int32(qz, 4)


def pack_int4_machete(q: Tensor, scales: Tensor,
                      zp: Tensor | None) -> tuple[Tensor, Tensor, Tensor | None]:
    """Codes → Machete operands: int32 [in/8, out], bf16 group scales [in/128, out] and, for the
    asymmetric grid, zeros pre-multiplied as ``-scale * zp``."""
    b_type = scalar_types.uint4 if zp is not None else scalar_types.uint4b8
    packed = pack_quantized_values_into_int32(q.t().contiguous(), b_type, packed_dim=0)
    group_scales = scales.t().contiguous().to(torch.bfloat16)
    group_zeros = None if zp is None else -group_scales * zp.t().contiguous().to(torch.bfloat16)
    return packed, group_scales, group_zeros


def prepack_machete(packed: Tensor, b_type_id: int) -> Tensor:
    """CUTLASS's interleaved reorder of the packed codes; the double transpose materialises the
    column-major layout the prepack demands."""
    return torch.ops._C.machete_prepack_B(
        packed.t().contiguous().t(), torch.bfloat16, b_type_id, torch.bfloat16)


def pack_int4_w4a8(q: Tensor, scales: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Codes → CUTLASS w4a8 operands: signed int4 (the kernel subtracts no offset) packed int32
    [in/8, out], e4m3 group scale [in/128, out] and fp32 per-output-channel scale [out]."""
    packed = pack_quantized_values_into_int32(
        (q - 8).t().contiguous(), scalar_types.int4, packed_dim=0)
    group, chan = fp8_group_scales(scales)
    return packed, group.t().contiguous(), chan


def reorder_w4a8(packed: Tensor, group: Tensor) -> tuple[Tensor, Tensor]:
    """CUTLASS layouts for the codes and the e4m3 table ``code * scale`` over the eight negative codes.
    Cannot saturate: ``fp8_group_scales`` bounds the scale at 56, and 56 x 8 is e4m3's 448."""
    codes = torch.arange(-8, 0, device=group.device, dtype=torch.float32)
    return (_encode_int4_w4a8(packed),
            (group.float().unsqueeze(-1) * codes).to(torch.float8_e4m3fn).reshape(-1))


def _encode_int4_w4a8(packed: Tensor) -> Tensor:
    """vLLM's int4 encode + reorder, ordered against the caller's stream. Its CUTLASS host helpers
    take no stream and run on the default one, so events bracket the call there."""
    current = torch.cuda.current_stream(packed.device)
    default = torch.cuda.default_stream(packed.device)
    produced = torch.cuda.Event()
    produced.record(current)
    with torch.cuda.stream(default):
        default.wait_event(produced)
        out = torch.ops._C.cutlass_encode_and_reorder_int4b(packed.t().contiguous().t())
        encoded = torch.cuda.Event()
        encoded.record(default)
    current.wait_event(encoded)
    # Allocated on the default stream but read on the caller's; without record_stream the allocator
    # may reuse the block as soon as this tensor is freed.
    out.record_stream(current)
    return out


class DerivedWeights:
    """One module's weight quantized into one format, refreshed in place so captured pointers stay valid.
    The int4 formats hold the Marlin and, on Hopper, the Machete layout of the same codes; the dispatch
    picks by M."""

    def __init__(self, fmt: str, w: Tensor, in_scale: Tensor | None = None,
                 max_rows: int | None = None, rotation: Rotation = Rotation(),
                 device: torch.device | None = None):
        if (fmt == "int4-g128-awq") != (in_scale is not None):
            raise ValueError(f"DerivedWeights({fmt!r}): the awq format needs an input-channel scale "
                             f"and no other format takes one (got in_scale={in_scale is not None})")
        self.fmt = fmt
        self.rotation = rotation
        self.size_n, self.size_k = w.shape
        storage_device = device if device is not None else w.device
        if w.is_meta and (fmt not in ("fp8", "fp8-blk", "int8-rot") or device is None):
            raise ValueError("Shape-only source weights require an explicit device and an 8-bit format")
        self.b_type_id = None      # Machete's ScalarType id
        self.fp8 = None
        self.fp8_scale = None
        self.blk_fp8 = None
        self.blk_scale = None
        self.int8 = None
        self.int8_scale = None
        self.marlin_q = None
        self.marlin_s = None
        self.marlin_qz = None
        self.workspace = None
        self.machete_q = None
        self.machete_s = None
        self.machete_zp = None
        self.w4a8_q = None
        self.w4a8_s = None
        self.w4a8_chan = None
        self.w4a8_workspace = None
        self.in_scale = None
        self.in_scale_recip = None
        if fmt == "fp8":
            # Not zeros_like: that inherits w's strides, and a transposed shard would then hand the
            # GEMM a right operand it rejects.
            self.fp8 = torch.zeros(w.shape, dtype=torch.float8_e4m3fn, device=storage_device)
            self.fp8_scale = torch.ones(self.size_n, 1, dtype=torch.float32, device=storage_device)
            self.workspace = torch.empty(
                w8a8_ops.workspace_bytes(self.size_n, self.size_k), dtype=torch.uint8,
                device=storage_device)
            if not w.is_meta:
                self.refresh(w)
        elif fmt == "fp8-blk":
            # One scale per 128x128 weight block, so the shard itself must tile into blocks.
            if self.size_n % WA_BLOCK or self.size_k % WA_BLOCK:
                raise ValueError(
                    f"fp8-blk needs out and in divisible by {WA_BLOCK}, got [{self.size_n}, "
                    f"{self.size_k}]")
            self.blk_fp8 = torch.zeros(w.shape, dtype=torch.float8_e4m3fn, device=storage_device)
            self.blk_scale = torch.ones(self.size_n // WA_BLOCK, self.size_k // WA_BLOCK,
                                        dtype=torch.float32, device=storage_device)
            if not w.is_meta:
                self.refresh(w)
        elif fmt == "int8-rot":
            self.int8 = torch.zeros(w.shape, dtype=torch.int8, device=storage_device)
            self.int8_scale = torch.ones(self.size_n, 1, dtype=torch.float32, device=storage_device)
            self.workspace = torch.empty(
                w8a8_ops.workspace_bytes(self.size_n, self.size_k, element="int8"),
                dtype=torch.uint8, device=storage_device)
            if not w.is_meta:
                self.refresh(w)
        elif fmt in ("int4-g128", "int4-g128-awq"):
            self.b_type_id = (scalar_types.uint4 if in_scale is not None
                              else scalar_types.uint4b8).id
            if in_scale is not None:
                self.in_scale = in_scale.to(w.device, torch.float32)
                # bf16 like the activation it multiplies: the source weight may be the fp32 master.
                self.in_scale_recip = (1.0 / self.in_scale).to(torch.bfloat16)
            # The repack kernels own the tile shapes, so packing is also what allocates.
            q, scales, zp = int4_codes(w, self.in_scale)
            self.marlin_q, self.marlin_s, self.marlin_qz = pack_int4_marlin(
                q, scales, zp, self.size_k, self.size_n)
            # vLLM builds Machete for sm_90a only, so elsewhere every width runs on Marlin.
            if torch.cuda.get_device_capability(w.device) == (9, 0):
                packed, self.machete_s, self.machete_zp = pack_int4_machete(q, scales, zp)
                self.machete_q = prepack_machete(packed, self.b_type_id)
            self.workspace = torch.zeros(256, dtype=torch.int32, device=w.device)
        elif fmt == "int4-g128-fp8s":
            # Off the 128 grid the kernel silently returns wrong values; K is also caught by the group
            # size, N only here.
            if self.size_n % 128 or self.size_k % 128:
                raise ValueError(
                    f"int4-g128-fp8s needs K and N divisible by 128, got [{self.size_n}, "
                    f"{self.size_k}]: the w4a8 kernel computes silently wrong values off that grid")
            # Both reorders allocate: their output shapes belong to the kernels.
            q, scales, _ = int4_codes(w, None)
            packed, group, chan = pack_int4_w4a8(q, scales)
            self.w4a8_q, self.w4a8_s = reorder_w4a8(packed, group)
            self.w4a8_chan = chan
            if max_rows is None:
                raise ValueError(
                    "int4-g128-fp8s needs max_rows: the stream-K workspace is reserved once, before"
                    " capture, and the dispatch has to know how wide a call it can decompose")
            # Stream-K partials for every width up to max_rows, fixed before capture; a wider call
            # takes the persistent family, which needs none.
            self.w4a8_workspace = torch.empty(
                max(w4a8_ops.reserve_bytes(self.size_n, self.size_k, max_rows), 1),
                dtype=torch.uint8, device=w.device)
        else:
            raise ValueError(f"DerivedWeights: unsupported format {fmt!r}")

    @torch.no_grad()
    def refresh(self, w: Tensor, row_start: int = 0) -> None:
        """Refresh served operands in place; W8 accepts output-row shards from streamed resync."""
        if w.is_meta:
            raise RuntimeError("A streamed projection must be refreshed from the incoming real weight")
        if w.ndim != 2 or w.shape[1] != self.size_k or not 0 <= row_start <= self.size_n - w.shape[0]:
            raise ValueError(f"Weight shape {tuple(w.shape)} at row {row_start} does not fit "
                             f"derived [{self.size_n}, {self.size_k}]")
        rows = slice(row_start, row_start + w.shape[0])
        if self.fmt == "fp8":
            scale = w.abs().amax(1, keepdim=True).float().clamp_min(1e-12) / E4M3_MAX
            self.fp8_scale[rows].copy_(scale)
            self.fp8[rows].copy_(w / scale)
            return
        if self.fmt == "int8-rot":
            # The activation's map applied per output channel, so both sides share one grid.
            codes, scale = w8a8_ops.rotate_quantize_rowwise(w, self.rotation.block)
            self.int8[rows].copy_(codes)
            self.int8_scale[rows].copy_(scale)
            return
        if self.fmt == "fp8-blk":
            # A shard that split a 128-row band would rescale it by part of its absmax; fused offsets
            # are head or intermediate counts, which are multiples of the block.
            if row_start % WA_BLOCK or w.shape[0] % WA_BLOCK:
                raise ValueError(f"fp8-blk refreshes whole {WA_BLOCK}-row bands, got {w.shape[0]} "
                                 f"rows at {row_start}")
            tiles = w.float().reshape(w.shape[0] // WA_BLOCK, WA_BLOCK,
                                      self.size_k // WA_BLOCK, WA_BLOCK)
            scale = tiles.abs().amax((1, 3)).clamp_min(1e-12) / E4M3_MAX
            bands = slice(row_start // WA_BLOCK, (row_start + w.shape[0]) // WA_BLOCK)
            self.blk_scale[bands].copy_(scale)
            codes = (tiles / scale[:, None, :, None]).reshape(w.shape)
            self.blk_fp8[rows].copy_(codes.to(torch.float8_e4m3fn))
            return
        if row_start != 0 or w.shape[0] != self.size_n:
            raise ValueError("Partial row refresh is only supported for rowwise 8-bit formats")
        if self.fmt == "int4-g128-fp8s":
            q, scales, _ = int4_codes(w, None)
            packed, group, chan = pack_int4_w4a8(q, scales)
            codes, group_scales = reorder_w4a8(packed, group)
            self.w4a8_q.copy_(codes)
            self.w4a8_s.copy_(group_scales)
            self.w4a8_chan.copy_(chan)
            return
        q, scales, zp = int4_codes(w, self.in_scale)
        marlin_q, marlin_s, marlin_qz = pack_int4_marlin(q, scales, zp, self.size_k, self.size_n)
        self.marlin_q.copy_(marlin_q)
        self.marlin_s.copy_(marlin_s)
        if zp is not None:
            self.marlin_qz.copy_(marlin_qz)
        if self.machete_q is None:
            return
        packed, machete_s, machete_zp = pack_int4_machete(q, scales, zp)
        self.machete_q.copy_(prepack_machete(packed, self.b_type_id))
        self.machete_s.copy_(machete_s)
        if zp is not None:
            self.machete_zp.copy_(machete_zp)

    @property
    def w8a8_codes(self) -> Tensor:
        """The 8-bit weight operand, on whichever grid this copy holds."""
        return {"fp8": self.fp8, "fp8-blk": self.blk_fp8}.get(self.fmt, self.int8)

    @property
    def w8a8_scale(self) -> Tensor:
        """The scale those codes are read against — per output row, or per 128x128 block."""
        return {"fp8": self.fp8_scale, "fp8-blk": self.blk_scale}.get(self.fmt, self.int8_scale)

    def reserve_w8a8_workspace(self, widths: Iterable[int]) -> None:
        """Grow the stream-K buffer to cover every width a tune could have seated, not only the op's
        default scan. Before capture only: afterwards the pointer is in a graph."""
        element = W8A8_ELEMENTS[self.fmt]
        needed = max(w8a8_ops.workspace_bytes(self.size_n, self.size_k, m, element=element)
                     for m in widths)
        if needed > self.workspace.numel():
            self.workspace = torch.empty(needed, dtype=torch.uint8,
                                         device=self.w8a8_codes.device)
