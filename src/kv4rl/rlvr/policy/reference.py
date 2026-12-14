"""Frozen, FSDP-sharded KL reference policy, parked on CPU between forwards."""

from __future__ import annotations

import torch
from torch import Tensor

from .actor import ActorForward


class ReferencePolicy:
    def __init__(self, model, temperature: float = 1.0):
        self.model = model
        # KL compares against temperature-scaled actor logprobs, so the reference uses the same temperature.
        self.actor = ActorForward(model, temperature=temperature)
        # Park on CPU between forwards to free GPU memory at the actor peak.
        self._gpu_device = self.actor.device
        self.model.to("cpu")
        self.actor.device = torch.device("cpu")

    def forward_logprobs(
        self,
        prompt_ids: list[Tensor],
        response_ids: list[Tensor],
        response_lengths: Tensor,
        *,
        max_R: int,
        max_token_len: int,
        force_num_micro: int,
    ) -> Tensor:
        """Per-token reference logprobs; ``force_num_micro`` must be DP-synced (see ``ActorForward.forward_logprobs``)."""
        self.model.to(self._gpu_device)
        self.actor.device = self._gpu_device
        try:
            # no_grad, not inference_mode: see ActorForward.forward_logprobs.
            with torch.no_grad():
                logp, _mask = self.actor.forward_logprobs(
                    prompt_ids_list=prompt_ids,
                    response_ids_list=response_ids,
                    response_lengths=response_lengths,
                    max_R=max_R,
                    max_token_len=max_token_len,
                    force_num_micro=force_num_micro,
                )
        finally:
            self.model.to("cpu")
            self.actor.device = torch.device("cpu")
            torch.cuda.empty_cache()
        return logp


def build_reference_policy(
    snapshot,
    temperature: float = 1.0,
    *,
    fsdp_mesh,
) -> ReferencePolicy:
    """Freeze and FSDP-shard ``snapshot`` in place. It must be copied before the actor is wrapped,
    since DTensors forbid deepcopy."""
    snapshot.eval()
    for p in snapshot.parameters():
        p.requires_grad_(False)
    from kv4rl.rlvr.distributed import wrap_actor
    frozen = wrap_actor(snapshot, fsdp_mesh)
    return ReferencePolicy(model=frozen, temperature=temperature)
