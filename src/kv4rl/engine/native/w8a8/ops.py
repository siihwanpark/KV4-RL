"""Python entry points for the CUDA 8-bit (fp8 / int8) rowwise GEMM extension."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from ..jit import CUTLASS_DIR, VLLM_CSRC_DIR, Extension

_EXTENSION_NAME = "kv4rl_w8a8"
_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = sorted(_CSRC.glob("*.cu")) + sorted(_CSRC.glob("*.cpp"))
# sm_90a: the wgmma mainloop is rejected by portable sm_90. NDEBUG compiles out the mainloop's
# CUTLASS_ASSERTs, as vLLM's Release build does; 20012/20014 are CUTLASS's own remarks.
_CUDA_FLAGS = ["-O3", "-std=c++17", "-DNDEBUG", "--expt-relaxed-constexpr", "--threads", "4",
               "-diag-suppress", "20012,20014", "-gencode", "arch=compute_90a,code=sm_90a"]
_HOST_FLAGS = ["-O3", "-std=c++17", "-DNDEBUG"]
# Hash all of csrc, headers included, so a header edit invalidates the cached build.
_EXTENSION = Extension(
    name=_EXTENSION_NAME, sources=_SOURCES, hash_inputs=lambda: sorted(_CSRC.iterdir()),
    host_flags=_HOST_FLAGS, cuda_flags=_CUDA_FLAGS, op="mm",
    include_paths=[_CSRC, CUTLASS_DIR / "include", CUTLASS_DIR / "tools" / "util" / "include",
                   VLLM_CSRC_DIR],
    required_dirs=[CUTLASS_DIR, VLLM_CSRC_DIR],
    hint="; a few dozen CUTLASS instantiations, a few minutes")


def w8a8_mm(x_fp8: Tensor, w_fp8_t: Tensor, x_scale: Tensor, w_scale_t: Tensor,
            workspace: Tensor, *, schedule: str | None = None,
            stream_k: bool | None = None) -> Tensor:
    """``x_fp8`` [m, k] @ column-major ``w_fp8_t`` [k, n], fp32-scaled per token and per channel.

    Does not load the extension (it runs inside a compiled forward); :func:`workspace_bytes` does.
    """
    return torch.ops.kv4rl_w8a8.mm(x_fp8, w_fp8_t, x_scale, w_scale_t, workspace, schedule, stream_k)


def int8_mm(x_int8: Tensor, w_int8_t: Tensor, x_scale: Tensor, w_scale_t: Tensor,
            workspace: Tensor, *, schedule: str | None = None,
            stream_k: bool | None = None) -> Tensor:
    """:func:`w8a8_mm` on int8 codes, accumulated exactly in int32."""
    return torch.ops.kv4rl_w8a8.mm_int8(x_int8, w_int8_t, x_scale, w_scale_t, workspace, schedule,
                                       stream_k)


def rotate_quantize_rowwise(x: Tensor, block: int) -> tuple[Tensor, Tensor]:
    """Per-row int8 codes and fp32 scales of the ``block``-wide block-Hadamard of ``x`` [m, k].

    Serves activations and [out, in] weights alike.
    """
    return torch.ops.kv4rl_w8a8.rotate_quantize_rowwise(x, block)


def workspace_bytes(size_n: int, size_k: int, rows: int | None = None, *,
                    schedule: str | None = None, stream_k: bool | None = None,
                    element: str = "fp8") -> int:
    """Stream-K workspace bytes for an [``size_n``, ``size_k``] weight at ``rows`` rows.

    With ``rows=None``, the maximum over all decode widths: what to reserve once before capture.
    """
    _load_extension()
    return torch.ops.kv4rl_w8a8.workspace_bytes(size_n, size_k, rows, schedule, stream_k, element)


def schedules(*, stream_k: bool = False) -> list[str]:
    """The compiled tile configurations, in table order, that can carry this tile scheduler."""
    _load_extension()
    return torch.ops.kv4rl_w8a8.schedules(stream_k)


def set_tuned_schedule(rows: int, size_n: int, size_k: int, schedule: str, stream_k: bool,
                       element: str = "fp8") -> None:
    """Serve ``schedule`` to ``rows``-row calls on an [``size_n``, ``size_k``] ``element`` weight.

    Setup-time only: an already captured graph keeps the schedule it captured.
    """
    _load_extension()
    torch.ops.kv4rl_w8a8.set_tuned_schedule(rows, size_n, size_k, schedule, stream_k, element)


def clear_tuned_schedules() -> None:
    """Drop every tuned schedule on both grids, restoring the op's per-width rule."""
    _load_extension()
    torch.ops.kv4rl_w8a8.clear_tuned_schedules()



def _load_extension() -> None:
    _EXTENSION.load(_register_fakes)


def _register_fakes() -> None:
    torch.library.register_fake(f"{_EXTENSION_NAME}::mm", _mm_fake)
    torch.library.register_fake(f"{_EXTENSION_NAME}::mm_int8", _mm_fake)
    torch.library.register_fake(f"{_EXTENSION_NAME}::rotate_quantize_rowwise",
                                _rotate_quantize_fake)


def _mm_fake(a, b, a_scales, b_scales, workspace, schedule, stream_k) -> Tensor:
    return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.bfloat16)


# ``block`` has no default here or in the schema: a traced call passing a schema default is
# normalised away, so the width would come from the dispatcher instead of the caller.
def _rotate_quantize_fake(x, block) -> tuple[Tensor, Tensor]:
    return (x.new_empty(x.shape, dtype=torch.int8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32))
