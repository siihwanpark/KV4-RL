"""Optimizer and engine residency at the rollout/update phase boundary."""

from __future__ import annotations

import time

import torch

from kv4rl.logging import get_logger

from .resync import resync_engine_weights
from ..distributed.fsdp import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu

logger = get_logger(__name__)


class PhaseSwitch:
    """Moves optimizer state, FSDP params, engine weight arena and KV pool across the phase boundary.
    The step order in ``to_engine``/``to_actor`` is load-bearing: reordering co-locates them and OOMs."""

    def __init__(self, *, optimizer, engine, actor_module, hf_model, device):
        self.optimizer = optimizer
        self.engine = engine
        self.actor_module = actor_module
        self.hf_model = hf_model
        self.device = device
        self.optimizer_offloaded = False
        self._resync_n_params = 0
        self.last_resync_s = 0.0

    def offload_optimizer_for_rollout(self) -> None:
        """Move the Adam state to CPU; the params stay, since the engine resyncs from them."""
        if self.optimizer_offloaded:
            return
        self.optimizer.zero_grad(set_to_none=True)
        from ..distributed.fsdp import offload_fsdp_optimizer
        offload_fsdp_optimizer(self.optimizer)
        self.optimizer_offloaded = True

    def _load_optimizer_for_update(self) -> None:
        if not self.optimizer_offloaded:
            return
        from ..distributed.fsdp import load_fsdp_optimizer
        load_fsdp_optimizer(self.optimizer, self.device)
        self.optimizer_offloaded = False

    def to_engine(self) -> None:
        """Optimizer out, engine arena mapped, weights resynced, FSDP params out, KV pool in.
        The optimizer must leave before resync, or its state, the FSDP params and the arena coexist and OOM."""
        # Dynamo cannot trace this hook's requires_grad_() inside the rollout's compiled forward.
        self.hf_model.disable_input_require_grads()
        self.offload_optimizer_for_rollout()
        # Eval leaves the actor on CPU; the resync gather needs it GPU-resident.
        load_fsdp_model_to_gpu(self.actor_module)
        # cuMemCreate allocates outside torch's caching allocator, so flush torch-reserved memory
        # before mapping the arena or the map OOMs.
        torch.cuda.empty_cache()
        self.engine.map_weight_pool()
        # Once per iteration, so the bracketing syncs are cheap.
        torch.cuda.synchronize()
        t_resync = time.time()
        resync_engine_weights(self.actor_module, self.engine)
        torch.cuda.synchronize()
        self.last_resync_s = time.time() - t_resync
        if self._resync_n_params == 0:
            base = getattr(self.actor_module, "module", self.actor_module)
            self._resync_n_params = sum(1 for _ in base.named_parameters())
            logger.info(
                "resync: streamed %d actor params -> engine in %.3fs (%.1f us/param)",
                self._resync_n_params, self.last_resync_s,
                self.last_resync_s / self._resync_n_params * 1e6,
            )
        offload_fsdp_model_to_cpu(self.actor_module)
        torch.cuda.empty_cache()
        self.engine.acquire_kv()

    def to_actor(self) -> None:
        """KV pool out, engine arena unmapped, FSDP params in, optimizer in.
        The arena's physical pages go before the params return; its VA survives, so captured graphs stay valid."""
        self.engine.release_kv()
        torch.cuda.empty_cache()
        self.engine.unmap_weight_pool()
        load_fsdp_model_to_gpu(self.actor_module)
        self._load_optimizer_for_update()
        self.hf_model.enable_input_require_grads()
