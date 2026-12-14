"""Graph-capturable tensor-parallel collectives for the rollout engine."""
from __future__ import annotations
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
import os
import torch
import torch.library
import torch.distributed as dist
import vllm.envs as vllm_envs
import vllm.distributed.device_communicators.all_reduce_utils as p2p_utils
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

from kv4rl.logging import get_logger

logger = get_logger(__name__)

# A custom op cannot take a communicator argument, so the active handles live at module scope
# (one TP group per process).
_ACTIVE_PYNCCL: PyNcclCommunicator | None = None
_ACTIVE_CUSTOM_AR: CustomAllreduce | None = None


@torch.library.custom_op("kv4rl::tp_all_reduce", mutates_args=())
def tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Out-of-place SUM all_reduce over the active TP group, opaque to Dynamo.
    Custom-AR first; pynccl covers whatever it declines, so a captured graph always holds a real collective."""
    ca = _ACTIVE_CUSTOM_AR
    if ca is not None and ca.should_custom_ar(x):
        out = ca.custom_all_reduce(x)               # None when not applicable: fall through to pynccl
        if out is not None:
            return out
    comm = _ACTIVE_PYNCCL
    if comm is None:
        return x.clone()                            # clone keeps the op out-of-place
    return comm.all_reduce(x)


@tp_all_reduce.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@dataclass
class TPCommContext:
    tp_group: dist.ProcessGroup
    tp_rank: int
    tp_size: int
    pynccl: PyNcclCommunicator = field(init=False)
    custom_ar: CustomAllreduce | None = field(init=False, default=None)
    capture_cm: AbstractContextManager | None = field(init=False, default=None)

    def __post_init__(self):
        global _ACTIVE_PYNCCL, _ACTIVE_CUSTOM_AR
        dev = torch.device("cuda", torch.cuda.current_device())
        self.pynccl = PyNcclCommunicator(group=self.tp_group, device=dev)
        _ACTIVE_PYNCCL = self.pynccl
        self.custom_ar = _build_custom_ar(self.tp_group, dev, self.tp_rank, self.tp_size)
        _ACTIVE_CUSTOM_AR = self.custom_ar

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return t
        return torch.ops.kv4rl.tp_all_reduce(t)

    def all_gather_logits(self, local: torch.Tensor) -> torch.Tensor:
        # local [M, V/tp] -> full [M, V]; a copy, so every rank holds bit-identical logits.
        if self.tp_size == 1:
            return local
        m, vloc = local.shape
        gathered = torch.empty(self.tp_size, m, vloc, dtype=local.dtype, device=local.device)
        self.pynccl.all_gather(gathered, local)
        return gathered.permute(1, 0, 2).reshape(m, self.tp_size * vloc)

    def warmup(self) -> None:
        """Touch NCCL and custom-AR buffers lazily allocated on first call, then self-verify custom-AR.
        Must run before any cuda-graph capture that contains a collective."""
        if self.tp_size == 1:
            return
        x = torch.zeros(8, 8, dtype=torch.bfloat16, device=torch.device("cuda", torch.cuda.current_device()))
        self.all_reduce(x.clone())
        self.all_gather_logits(x.clone())
        torch.cuda.synchronize()
        self.verify_custom_ar()

    def verify_custom_ar(self) -> None:
        """Bit-compare custom-AR's captured all_reduce against pynccl and a closed-form integer sum.
        Any mismatch or exception disables custom-AR."""
        global _ACTIVE_CUSTOM_AR
        if self.custom_ar is None:
            logger.info("TP all_reduce vehicle = pynccl floor (custom-AR not built: no P2P)")
            return
        dev = torch.device("cuda", torch.cuda.current_device())
        known_sum = float(self.tp_size * (self.tp_size + 1) // 2)
        try:
            x = torch.full((8, 8), float(self.tp_rank + 1), dtype=torch.bfloat16, device=dev)
            ref = self.pynccl.all_reduce(x.clone())          # eager floor reference
            in_buf = x.clone()
            out = torch.empty_like(x)
            # Warm on a side stream so the capture sees no lazy buffer allocation.
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                in_buf.copy_(x); torch.ops.kv4rl.tp_all_reduce(in_buf)
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            self.begin_capture()
            with torch.cuda.graph(g):
                out.copy_(torch.ops.kv4rl.tp_all_reduce(in_buf))
            self.end_capture()
            in_buf.copy_(x)
            g.replay(); torch.cuda.synchronize()
            ok = torch.equal(out, ref) and torch.equal(out, torch.full_like(out, known_sum))
        except Exception as exc:
            logger.warning("TP all_reduce vehicle = pynccl floor | custom-AR self-verify THREW (%s) "
                           "→ custom-AR disabled", exc)
            self.custom_ar = None
            _ACTIVE_CUSTOM_AR = None
            return
        if not ok:
            logger.warning("TP all_reduce vehicle = pynccl floor | custom-AR self-verify bit-compare: "
                           "MISMATCH (out != pynccl/known-sum) → custom-AR disabled")
            self.custom_ar = None
            _ACTIVE_CUSTOM_AR = None
            return
        logger.info("TP all_reduce vehicle = custom-AR (vLLM CustomAllreduce, one-shot P2P over NVLink) | "
                    "self-verify bit-compare vs pynccl floor: EXACT")

    def begin_capture(self) -> None:
        """Enter custom-AR's capture context; its graph buffers are registered in end_capture."""
        if self.custom_ar is None:
            return
        self.capture_cm = self.custom_ar.capture()
        self.capture_cm.__enter__()

    def end_capture(self) -> None:
        if self.capture_cm is None:
            return
        self.capture_cm.__exit__(None, None, None)
        self.capture_cm = None


@contextmanager
def _raw_alloc_for_ipc():
    """Allocate with ``expandable_segments`` off so ``cudaIpcGetMemHandle`` works (cuMem VAs are rejected)."""
    if torch.cuda.get_allocator_backend() != "native":
        yield
        return
    prior_on = "expandable_segments:true" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").lower()
    torch.cuda.synchronize()
    torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
    try:
        yield
    finally:
        torch.cuda.synchronize()
        torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{prior_on}")


def _build_custom_ar(group: dist.ProcessGroup, device: torch.device, rank: int,
                     world_size: int) -> CustomAllreduce | None:
    """vLLM's CustomAllreduce on ``group``, or None when unavailable (the op then stays on pynccl)."""
    try:
        # Each rank sees only its own device, so vLLM's peer-access check fails on global ranks even though
        # the IPC kernel works; seed its P2P cache instead. verify_custom_ar establishes correctness.
        vllm_envs.VLLM_SKIP_P2P_CHECK = False
        p2p_utils.envs.VLLM_SKIP_P2P_CHECK = False
        if p2p_utils._gpu_p2p_access_cache is None:
            p2p_utils._gpu_p2p_access_cache = {}
        p2p_utils._gpu_p2p_access_cache.update({f"{rank}->{i}": True for i in range(world_size)})
        with _raw_alloc_for_ipc():
            ca = CustomAllreduce(group=group, device=device, max_size=8 * 1024 * 1024)
        if ca.disabled:
            logger.info("custom-AR disabled by vLLM (no NVLink/P2P); TP all_reduce stays on pynccl floor")
            return None
        return ca
    except Exception as exc:
        logger.warning("custom-AR construction failed (%s); TP all_reduce stays on pynccl floor", exc)
        return None
