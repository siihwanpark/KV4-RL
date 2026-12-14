"""Single-token sampling + ``SamplingParams`` for paged-KV decode."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ..triton import filter_chain_topk_first


# top_k <= 0 with top_p < 1 still needs a sorted prefix; capping it at K_FALLBACK makes the top_p
# cumsum O(K) instead of O(V).
K_FALLBACK = 1024


@dataclass(frozen=True)
class SamplingParams:
    """Filter chain ``top_k → /temperature → softmax → top_p``; ``temperature <= 0`` is greedy.
    ``eos_token_id=-1`` with no ``stop_token_ids`` disables early stop."""

    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    max_gen_len: int = 2048
    eos_token_id: int | None = None
    stop_token_ids: Sequence[int] | None = None
    # Record each sampled token's behavior logprob into Sequence.token_logprobs, as the full-vocab
    # temperature-softmax density before top-k/top-p truncation.
    return_logprobs: bool = False


def resolve_stop_token_ids(hf_model, tokenizer) -> list[int]:
    """Union of ``generation_config.eos_token_id`` and the tokenizer EOS, order-preserving."""
    out: list[int] = []
    seen: set[int] = set()

    def _push(x):
        if x is None:
            return
        if isinstance(x, (list, tuple)):
            for v in x:
                _push(v)
            return
        v = int(x)
        if v not in seen:
            seen.add(v)
            out.append(v)

    gen_cfg = getattr(hf_model, "generation_config", None)
    if gen_cfg is not None:
        _push(getattr(gen_cfg, "eos_token_id", None))
    if tokenizer is not None:
        _push(getattr(tokenizer, "eos_token_id", None))
    return out


def sample_tokens(
    logits: Tensor,                   # [*, V]  RAW pre-filter
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> Tensor:                          # [*, 1]  long
    """Multinomial sample via top-K filter + Gumbel-max; greedy when ``temperature <= 0``."""
    if params.temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)

    V = logits.shape[-1]
    # No filter: exact full-vocab Gumbel-max, skipping the top-K sort.
    if params.top_k <= 0 and params.top_p >= 1.0:
        probs = torch.softmax(logits.float() / params.temperature, dim=-1)
        draws = torch.empty_like(probs)
        draws.exponential_(generator=generator)
        return probs.div_(draws).argmax(dim=-1, keepdim=True)

    effective_top_k = min(params.top_k, V) if params.top_k > 0 else min(K_FALLBACK, V)

    topk_indices, topk_probs = filter_chain_topk_first(
        logits,
        temperature=params.temperature,
        top_k=effective_top_k,
        top_p=params.top_p,
    )  # [*, K]

    # Gumbel-max: ``argmax(p / Exp(1))`` samples ``Categorical(p)``; the in-place ``div_`` is safe
    # because only the indices are used.
    exp_draws = torch.empty_like(topk_probs)
    exp_draws.exponential_(generator=generator)
    pos = topk_probs.div_(exp_draws).argmax(dim=-1, keepdim=True)
    return topk_indices.gather(-1, pos)


def sample_tokens_logprobs(
    logits: Tensor,                   # [*, V]  RAW pre-filter
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """:func:`sample_tokens` plus each token's behavior logprob from the same draws.
    The no-filter arm recovers ``p[tok]`` as ``winning value * draw[tok]``, avoiding a second full-vocab pass."""
    assert params.temperature > 0, "recording requires temperature > 0 (engine guard)"
    if params.top_k <= 0 and params.top_p >= 1.0:
        probs = torch.softmax(logits.float() / params.temperature, dim=-1)
        draws = torch.empty_like(probs)
        draws.exponential_(generator=generator)
        vals, tokens = probs.div_(draws).max(dim=-1, keepdim=True)
        lp = (vals * draws.gather(-1, tokens)).clamp_min(
            torch.finfo(torch.float32).tiny).log().view(-1)
        return tokens, lp
    tokens = sample_tokens(logits, params, generator)
    return tokens, sampled_logprobs(logits, tokens.view(-1), params.temperature)


def sampled_logprobs(logits: Tensor, tokens: Tensor, temperature: float) -> Tensor:
    """Behavior logprob of each token under the full-vocab temperature softmax, before truncation.
    Greedy (``temperature <= 0``) reports the T=1 density by convention."""
    t = temperature if temperature > 0 else 1.0
    # ``dtype=`` fuses the f32 upcast into the kernel, avoiding an ``[n, V]`` f32 temporary.
    if t == 1.0:
        logp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    else:
        logp = torch.log_softmax(logits.float() / t, dim=-1)
    return logp.gather(-1, tokens.view(-1, 1).to(torch.int64)).view(-1)
