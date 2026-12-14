"""Train-prompt stream and the cross-rank ``spread_g`` predicate."""

from __future__ import annotations

from typing import Iterator

from ..data import load_dapo_math, prompts_iter


def spread_g_active(cfg, dp_size: int) -> bool:
    """True when each prompt's G completions split evenly across DP groups, so a hard prompt does not
    strand one group. Single source of truth for the trainer's layout and the prompt stream."""
    return dp_size > 1 and cfg.num_generations % dp_size == 0


def build_prompts_iter(cfg, dp_rank: int, dp_size: int) -> Iterator[tuple[str, str]]:
    """Shard by DP rank, not world rank: tp-peers must draw identical prompts to stay in lockstep."""
    examples = load_dapo_math(split="train")
    # Under spread-G every DP group draws the same global batch, then generates a disjoint slice
    # of each prompt's G completions.
    if spread_g_active(cfg, dp_size):
        return prompts_iter(examples, seed=cfg.seed, rank=0, world_size=1)
    return prompts_iter(examples, seed=cfg.seed, rank=dp_rank, world_size=dp_size)
