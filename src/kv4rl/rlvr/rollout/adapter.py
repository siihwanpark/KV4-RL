"""Tokenize prompts, run ``Engine.generate``, and repackage the output as a :class:`RolloutBatch`."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from kv4rl.engine import Engine, SamplingParams, Sequence
from kv4rl.logging import get_logger

from ..data import to_prompt_ids
from .batch import RolloutBatch

logger = get_logger(__name__)


class RolloutAdapter:
    def __init__(self, engine: Engine, tokenizer):
        self.engine = engine
        self.tokenizer = tokenizer
        self.vocab_size = engine.hf_model.config.vocab_size
        self.pad_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )

    def tokenize_prompt(self, prompt: str) -> list[int]:
        """The same ids ``__call__`` would submit."""
        return to_prompt_ids(self.tokenizer, prompt)

    def slice_response(self, seq: Sequence) -> Tensor:
        """Validated CPU int64 tokens past ``orig_prompt_len``; on a resumed request that covers the
        whole resubmitted prefix, so only the new tokens are returned."""
        P = seq.orig_prompt_len
        R = seq.num_generated_tokens
        return self._validate_ids(seq.content[P : P + R].to("cpu", dtype=torch.int64), "response", seq)

    def slice_logprobs(self, seq: Sequence) -> Tensor:
        """Behavior logprobs aligned with ``slice_response``; NaN unless the request set ``return_logprobs``."""
        P = seq.orig_prompt_len
        R = seq.num_generated_tokens
        return seq.token_logprobs[P : P + R].to("cpu", dtype=torch.float32)

    def generate_token_lists(
        self,
        token_lists: list[list[int]],
        sampling_params: SamplingParams,
        gen_lens: list[int] | None = None,
        stop_condition: Callable[[list[Sequence]], bool] | None = None,
    ) -> list[Sequence]:
        """Submit pre-built token prefixes as-is (no G-replication). On a resume ``orig_prompt_len`` covers
        the resubmitted prefix, so splicing against the original boundary is the caller's job."""
        return self.engine.generate(
            token_lists, sampling_params, gen_lens=gen_lens, stop_condition=stop_condition,
        )

    def __call__(
        self,
        prompts: list[str],
        ground_truths: list[str],
        num_generations: int,
        sampling_params: SamplingParams,
    ) -> RolloutBatch:
        """Generate ``G`` completions per prompt; returns prompt-major ``[B*G]``."""
        if len(prompts) != len(ground_truths):
            raise ValueError(
                f"prompts ({len(prompts)}) / ground_truths ({len(ground_truths)}) "
                "length mismatch"
            )

        prompt_token_lists = [to_prompt_ids(self.tokenizer, p) for p in prompts]

        # Prompt-major layout relies on the engine preserving submission order.
        replicated_token_ids: list[list[int]] = []
        replicated_prompts: list[str] = []
        replicated_truths: list[str] = []
        for p_idx, (p_text, gt) in enumerate(zip(prompts, ground_truths)):
            for _ in range(num_generations):
                replicated_token_ids.append(prompt_token_lists[p_idx])
                replicated_prompts.append(p_text)
                replicated_truths.append(gt)

        sequences = self.engine.generate(replicated_token_ids, sampling_params)

        if len(sequences) != len(replicated_token_ids):
            raise RuntimeError(
                f"Engine.generate returned {len(sequences)} sequences "
                f"but received {len(replicated_token_ids)} prompts."
            )

        completions: list[str] = []
        response_ids_list: list[Tensor] = []
        prompt_ids_list: list[Tensor] = []
        response_lens: list[int] = []
        for seq in sequences:
            # orig_prompt_len, not prompt_len: recompute preemption grows prompt_len, but the response
            # always starts at the original boundary.
            resp_slice = self.slice_response(seq)
            prompt_slice = self._validate_ids(
                seq.content[: seq.orig_prompt_len].to("cpu", dtype=torch.int64), "prompt", seq)
            completions.append(
                self.tokenizer.decode(resp_slice.tolist(), skip_special_tokens=True)
            )
            response_ids_list.append(resp_slice)
            prompt_ids_list.append(prompt_slice)
            response_lens.append(int(resp_slice.numel()))

        return RolloutBatch(
            prompts=replicated_prompts,
            completions=completions,
            ground_truths=replicated_truths,
            prompt_ids=prompt_ids_list,
            response_ids=response_ids_list,
            response_lengths=torch.tensor(response_lens, dtype=torch.int32),
            behavior_logprobs=(
                [self.slice_logprobs(seq) for seq in sequences]
                if sampling_params.return_logprobs else None
            ),
        )

    def _validate_ids(self, ids: Tensor, kind: str, seq: Sequence) -> Tensor:
        """Replace out-of-range ids (an unwritten slot reads the -1 sentinel) with pad and log them, before
        they reach the actor's unmasked embedding as a device-side assert far downstream."""
        if ids.numel() == 0:
            return ids
        bad = (ids < 0) | (ids >= self.vocab_size)
        if bool(bad.any()):
            offs = bad.nonzero().flatten().tolist()
            logger.error(
                "OOB token id from engine buffer -> neutralized to pad. seq=%s kind=%s "
                "orig_prompt_len=%d prompt_len=%d num_generated=%d status=%s "
                "bad_offsets=%s bad_values=%s id_range=[%d,%d]",
                seq.seq_id, kind, seq.orig_prompt_len, seq.prompt_len,
                seq.num_generated_tokens, seq.status,
                offs[:32], ids[bad].tolist()[:32], int(ids.min()), int(ids.max()),
            )
            ids = torch.where(bad, torch.full_like(ids, self.pad_id), ids)
        return ids
