"""Binary math reward via ``math_verify`` (port of verl ``reward_score/math_verify.py``)."""

from __future__ import annotations

import logging
import time
from functools import lru_cache

from kv4rl.logging import get_logger

logger = get_logger(__name__)

DEFAULT_BATCH_BUDGET_S = 120.0

# Per-sample extraction warnings are summarized by MathVerify.last_unparseable_frac instead.
logging.getLogger("math_verify").setLevel(logging.ERROR)


@lru_cache(maxsize=1)
def _verify_func():
    """verl's asymmetric extraction: gold as LaTeX only, prediction as expression or LaTeX."""
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    return math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )


def _grade(completion: str, ground_truth: str) -> tuple[float, bool]:
    """``(reward, unparseable)``; ``unparseable`` means no prediction was extracted.
    A sympy timeout or malformed LaTeX scores 0 but is not counted as unparseable."""
    try:
        # The gold must be boxed: a bare parse of e.g. ``\pi`` returns [] and zeroes a correct answer.
        score, extracted = _verify_func()(["\\boxed{" + str(ground_truth) + "}"], [completion])
    except Exception:
        return 0.0, False
    unparseable = extracted is not None and len(extracted[1]) == 0
    return float(score), unparseable


class MathVerify:
    """Batch math reward. ``batch_budget_s`` caps the sequential grading loop (the rest score 0) so
    degenerate completions cannot stall a rank at the reward all-gather past the NCCL watchdog."""

    def __init__(self, batch_budget_s: float = DEFAULT_BATCH_BUDGET_S) -> None:
        self.batch_budget_s = batch_budget_s
        self.last_unparseable_frac = 0.0
        self.last_budget_abandoned = 0

    def __call__(
        self,
        prompts: list[str],
        completions: list[str],
        ground_truths: list[str],
    ) -> list[float]:
        if len(completions) != len(ground_truths):
            raise ValueError(
                f"completions ({len(completions)}) / ground_truths "
                f"({len(ground_truths)}) length mismatch"
            )
        graded: list[tuple[float, bool]] = []
        abandoned = 0
        deadline = time.monotonic() + self.batch_budget_s
        for c, gt in zip(completions, ground_truths):
            if time.monotonic() >= deadline:
                graded.append((0.0, False))
                abandoned += 1
            else:
                graded.append(_grade(c, gt))
        if abandoned:
            logger.warning(
                "reward batch budget %.0fs exceeded — scored %d/%d remaining completions 0",
                self.batch_budget_s, abandoned, len(graded),
            )
        self.last_budget_abandoned = abandoned
        if graded:
            self.last_unparseable_frac = sum(u for _, u in graded) / len(graded)
        return [s for s, _ in graded]
