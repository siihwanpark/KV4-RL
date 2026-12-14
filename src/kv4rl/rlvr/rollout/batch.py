"""Flat prompt-major rollout batch passed from the rollout to the trainer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class RolloutBatch:
    """Prompt-major ``[B*G]`` rollout; tensors stay on CPU until the actor moves each micro-batch."""

    prompts: list[str]
    completions: list[str]
    ground_truths: list[str]

    prompt_ids: list[Tensor]
    response_ids: list[Tensor]
    response_lengths: Tensor            # [B*G] int32
    # Per-token behavior logprobs, when the sampler returned them.
    behavior_logprobs: list[Tensor] | None = None

    def __len__(self) -> int:
        return len(self.completions)

    @classmethod
    def concat(cls, batches: list[RolloutBatch]) -> RolloutBatch:
        if not batches:
            raise ValueError("concat requires at least one batch")
        has_lp = batches[0].behavior_logprobs is not None
        return cls(
            prompts=sum((b.prompts for b in batches), []),
            completions=sum((b.completions for b in batches), []),
            ground_truths=sum((b.ground_truths for b in batches), []),
            prompt_ids=sum((b.prompt_ids for b in batches), []),
            response_ids=sum((b.response_ids for b in batches), []),
            response_lengths=torch.cat([b.response_lengths for b in batches], dim=0),
            behavior_logprobs=(
                sum((b.behavior_logprobs for b in batches), []) if has_lp else None
            ),
        )

    def select_groups(self, group_indices: list[int], num_generations: int) -> RolloutBatch:
        """Keep whole prompt groups; rows ``[g*G : (g+1)*G]`` belong to prompt ``g``."""
        flat: list[int] = []
        for g in group_indices:
            flat.extend(range(g * num_generations, (g + 1) * num_generations))
        return self.reindex(flat)

    def reindex(self, order: list[int]) -> RolloutBatch:
        return RolloutBatch(
            prompts=[self.prompts[i] for i in order],
            completions=[self.completions[i] for i in order],
            ground_truths=[self.ground_truths[i] for i in order],
            prompt_ids=[self.prompt_ids[i] for i in order],
            response_ids=[self.response_ids[i] for i in order],
            response_lengths=self.response_lengths[order],
            behavior_logprobs=(
                [self.behavior_logprobs[i] for i in order]
                if self.behavior_logprobs is not None else None
            ),
        )
