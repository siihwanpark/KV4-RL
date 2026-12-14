"""Python entry points for the CUDA W4A8 (int4 weight x e4m3 activation) GEMM extension."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from ..jit import CUTLASS_DIR, VLLM_CSRC_DIR, Extension

_EXTENSION_NAME = "kv4rl_w4a8"
_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = sorted(_CSRC.glob("*.cu")) + sorted(_CSRC.glob("*.cpp"))
# Headers are hashed too, so a header edit invalidates the cached build.
_HEADERS = sorted(_CSRC.glob("*.cuh")) + sorted(_CSRC.glob("*.hpp"))
# sm_90a: the wgmma mainloop is rejected by portable sm_90. NDEBUG compiles out the mainloop's
# CUTLASS_ASSERTs, as vLLM's Release build does; 20012/20014 are CUTLASS's own remarks.
_CUDA_FLAGS = ["-O3", "-std=c++17", "-DNDEBUG", "--expt-relaxed-constexpr", "--threads", "4",
               "-diag-suppress", "20012,20014", "-gencode", "arch=compute_90a,code=sm_90a"]
_HOST_FLAGS = ["-O3", "-std=c++17", "-DNDEBUG"]
_EXTENSION = Extension(
    name=_EXTENSION_NAME, sources=_SOURCES, hash_inputs=lambda: _SOURCES + _HEADERS,
    host_flags=_HOST_FLAGS, cuda_flags=_CUDA_FLAGS, op="mm",
    include_paths=[_CSRC, CUTLASS_DIR / "include", CUTLASS_DIR / "tools" / "util" / "include",
                   VLLM_CSRC_DIR],
    required_dirs=[CUTLASS_DIR, VLLM_CSRC_DIR],
    hint=f"; {len(_SOURCES) - 1} translation units of CUTLASS, a few minutes")


def w4a8_mm(x_fp8: Tensor, codes: Tensor, group_scales: Tensor, channel_scales: Tensor,
            token_scales: Tensor, workspace: Tensor) -> Tensor:
    """``x_fp8 @ codes``, group size 128, on the op's per-width schedule dispatch.

    Does not load the extension (it runs inside a compiled forward); :func:`reserve_bytes` does.
    """
    return torch.ops.kv4rl_w4a8.mm(x_fp8, codes, group_scales, 128, channel_scales, token_scales,
                                  workspace)


def reserve_bytes(size_n: int, size_k: int, max_rows: int) -> int:
    """Stream-K workspace bytes to reserve before capture for calls of up to ``max_rows`` rows.

    A wider call is not refused: the dispatch falls back to the persistent family, which needs none.
    """
    _load_extension()
    return torch.ops.kv4rl_w4a8.reserve_bytes(size_n, size_k, max_rows)



def _load_extension() -> None:
    _EXTENSION.load(_register_fakes)


def _register_fakes() -> None:
    torch.library.register_fake(f"{_EXTENSION_NAME}::mm", _mm_fake)


def _mm_fake(A, B, group_scales, group_size, channel_scales, token_scales, workspace) -> Tensor:
    return A.new_empty((A.shape[0], B.shape[1]), dtype=torch.bfloat16)
