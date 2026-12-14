"""Stream the actor's weights into the engine's TP buffers one gathered param at a time (peak = largest param)."""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.distributed.tensor import DTensor


def resync_engine_weights(actor_model, engine) -> None:
    base = _actor_base(actor_model)
    bufs = engine.model.tp_weight_buffers
    param_names = {n for n, _ in base.named_parameters()}
    # Tied embeddings: HF yields only embed_tokens, but the engine owns a separate lm_head buffer
    # sliced by the same rule, so feed it from the same source.
    tied = getattr(base.config, "tie_word_embeddings", False) and "lm_head.weight" not in param_names
    if tied:
        param_names = param_names | {"lm_head.weight"}
    # A name mismatch would make load_tp_weights skip buffers silently; fail before streaming.
    missing = set(bufs) - param_names
    if missing:
        raise RuntimeError(
            f"resync: {len(missing)} engine weight buffers have no matching actor param "
            f"(name mismatch -- wrapper prefix?): e.g. {sorted(missing)[:3]}")
    # Conversely, an actor param with no engine buffer (e.g. an attention bias) would be dropped silently.
    dropped = param_names - set(bufs)
    if dropped:
        raise RuntimeError(
            f"resync: {len(dropped)} actor params have no engine weight buffer and would be silently "
            f"dropped from the rollout weights (owned attention/MLP is built bias-free; a biased actor "
            f"needs owned-bias support): e.g. {sorted(dropped)[:3]}")
    engine.load_tp_weights(_named_full_stream(base, tied_lm_head=tied))


def _actor_base(actor_model):
    """FSDP2 shards in place, so the model itself yields HF names matching ``tp_weight_buffers``."""
    return getattr(actor_model, "module", actor_model)


def _named_full_stream(
    base, *, tied_lm_head: bool = False,
) -> Iterable[tuple[str, torch.Tensor]]:
    # full_tensor() is a collective; named_parameters() order is identical across ranks, so the
    # gathers stay in lockstep.
    for name, p in base.named_parameters():
        full = _gather_full(p.detach())
        yield name, full
        # Emit lm_head right after embed while the gathered tensor is live; no extra collective.
        if tied_lm_head and name == "model.embed_tokens.weight":
            yield "lm_head.weight", full
        del full


def _gather_full(param: torch.Tensor) -> torch.Tensor:
    full = param.full_tensor() if isinstance(param, DTensor) else param
    return full.to(torch.bfloat16)
