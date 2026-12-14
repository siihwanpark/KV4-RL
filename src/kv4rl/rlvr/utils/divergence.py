"""Divergence early-stop monitor for GRPO training."""

from __future__ import annotations

from collections import deque
from statistics import mean, median


class DivergenceMonitor:
    """Flags entropy explosion, dead collapse, length collapse and non-finite streaks on window means
    after a warmup baseline, so a lone spike that recovers does not trip it."""

    def __init__(
        self,
        warmup_iters: int = 20,
        window: int = 20,
        entropy_jump: float = 2.0,
        entropy_floor: float = 0.05,
        score_floor: float = 0.05,
        drawdown_frac: float = 0.8,
        drawdown_persist: int = 30,
        max_nonfinite: int = 5,
    ):
        self.warmup_iters = warmup_iters
        self.entropy_jump = entropy_jump
        self.entropy_floor = entropy_floor
        self.score_floor = score_floor
        self.drawdown_frac = drawdown_frac
        self.drawdown_persist = drawdown_persist
        self.max_nonfinite = max_nonfinite
        self._warmup: list[float] = []
        self._baseline: float | None = None
        self._entropy: deque[float] = deque(maxlen=window)
        self._score: deque[float] = deque(maxlen=window)
        self._resp: deque[float] = deque(maxlen=window)
        self._peak_resp = 0.0
        self._peak_score = 0.0
        self._drawdown_streak = 0
        self._nonfinite_streak = 0

    def update(
        self, entropy: float, score: float, finite: bool, resp_len: float | None = None,
    ) -> str | None:
        """Feed one iteration; return a reason string if diverged, else None."""
        if not finite:
            self._nonfinite_streak += 1
            if self._nonfinite_streak >= self.max_nonfinite:
                return f"non-finite metrics for {self._nonfinite_streak} consecutive iters"
            return None
        self._nonfinite_streak = 0

        if self._baseline is None:
            self._warmup.append(entropy)
            if len(self._warmup) >= self.warmup_iters:
                self._baseline = median(self._warmup)
            return None

        self._entropy.append(entropy)
        self._score.append(score)
        if resp_len is not None:
            self._resp.append(resp_len)
        if len(self._entropy) < self._entropy.maxlen:
            return None

        entropy_mean = mean(self._entropy)
        score_mean = mean(self._score)
        if entropy_mean > self._baseline + self.entropy_jump:
            return (
                f"entropy window-mean {entropy_mean:.2f} exceeds baseline "
                f"{self._baseline:.2f} + {self.entropy_jump:.2f} (explosion toward uniform)"
            )
        # The AND guards false positives: early training is high-entropy/low-reward, a converged
        # policy the reverse.
        if entropy_mean < self.entropy_floor and score_mean < self.score_floor:
            return (
                f"entropy window-mean {entropy_mean:.3f} and reward {score_mean:.3f} "
                f"both below floor {self.entropy_floor} (collapse to a dead policy)"
            )

        # Entropy rises during a length collapse, so the tests above miss it; requiring reward to
        # draw down too, persistently, guards false positives.
        if resp_len is not None and len(self._resp) == self._resp.maxlen:
            resp_mean = mean(self._resp)
            self._peak_resp = max(self._peak_resp, resp_mean)
            self._peak_score = max(self._peak_score, score_mean)
            drawn_down = (
                self._peak_resp > 0 and self._peak_score > 0
                and resp_mean < self.drawdown_frac * self._peak_resp
                and score_mean < self.drawdown_frac * self._peak_score
            )
            self._drawdown_streak = self._drawdown_streak + 1 if drawn_down else 0
            if self._drawdown_streak >= self.drawdown_persist:
                return (
                    f"response length {resp_mean:.0f} (peak {self._peak_resp:.0f}) and reward "
                    f"{score_mean:.3f} (peak {self._peak_score:.3f}) both below "
                    f"{self.drawdown_frac:.0%} of peak for {self._drawdown_streak} iters "
                    f"(length-collapse)"
                )
        return None
