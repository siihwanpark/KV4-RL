"""Per-iteration GRPO metric assembly, reduction and console line, and their record in ``output_dir``."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from ..distributed.collectives import dp_reduce_metrics


class MetricReporter:
    """Builds and world-reduces the per-iteration metric dict and formats the ``iter N:`` line."""

    def __init__(
        self,
        *,
        cfg,
        device,
        optimizer,
        batch_plan,
        world_size,
    ):
        self.cfg = cfg
        self.device = device
        self.optimizer = optimizer
        self.batch_plan = batch_plan
        self.world_size = world_size

    def record_step(
        self,
        *,
        sums: dict,
        sums_n: int,
        rewards: Tensor,
        advantages: Tensor,
        rollout_batch,
        timings: dict,
        last_grad_norm: float,
        last_unparseable_frac,
        last_budget_abandoned,
        partial_stats: dict | None = None,
    ) -> dict:
        """``rewards``/``advantages``/``rollout_batch`` are the global gathered set (identical on every
        rank); the train-derived ``sums`` are per-partition and world-reduced."""
        n = max(sums_n, 1)
        rewards_cpu = rewards.detach().to("cpu")
        adv_cpu = advantages.detach().to("cpu")
        resp_len_cpu = rollout_batch.response_lengths.detach().to("cpu").float()
        prompt_lens = torch.tensor(
            [int(p.numel()) for p in rollout_batch.prompt_ids], dtype=torch.float32,
        )
        # A divergent clip/abort rate (not the algorithm) confounds reward/entropy means;
        # aborted (zero-token) rows additionally skew every length/score mean.
        clip_ratio = float((resp_len_cpu >= self.cfg.max_response_length).float().mean()) if resp_len_cpu.numel() else 0.0
        aborted_ratio = float((resp_len_cpu == 0).float().mean()) if resp_len_cpu.numel() else 0.0
        # Tokens come from the gathered batch, so they are already global and never SUM-reduced;
        # throughput is recomputed after the reduce over the slowest rank's step time.
        global_tokens = float(prompt_lens.sum() + resp_len_cpu.sum())
        throughput = global_tokens / max(timings.get("step", 0.0), 1e-9)
        # Tokens generated this iteration, not harvested length (carried rows span earlier iterations).
        # Scaled by dp_size so the world mean over tp-replicas yields the cluster total.
        generated_tokens = (
            float(partial_stats["generated_tokens"]) * self.batch_plan.dp_size
            if partial_stats and "generated_tokens" in partial_stats
            else float(resp_len_cpu.sum())
        )
        # GRPO reward saturation: a group whose G samples share one reward has std≈0 and
        # contributes zero advantage; a rising fraction = shrinking effective batch. Solved groups
        # (shared reward > 0) mark prompts that became too easy, failed ones prompts still too hard.
        G = self.cfg.num_generations
        # rewards is the global prompt-major set, so each row of view(-1, G) is one group.
        if rewards_cpu.numel() and rewards_cpu.numel() % G == 0:
            groups = rewards_cpu.view(-1, G)
            zero_group = groups.std(dim=1) <= self.cfg.group_eps
            solved = zero_group & (groups[:, 0] > 0)
            zero_group_frac = float(zero_group.float().mean())
            zero_group_solved_frac = float(solved.float().mean())
            zero_group_failed_frac = float((zero_group & ~solved).float().mean())
        else:
            zero_group_frac = zero_group_solved_frac = zero_group_failed_frac = 0.0
        local_log = {
            # actor/*: mean over the iteration's micros.
            "actor/pg_loss": sums["pg_loss"] / n,
            "actor/kl_loss": sums["kl_term"] / n,
            "actor/entropy": sums["entropy"] / n,
            "actor/pg_clipfrac": sums["clip_frac"] / n,
            "actor/pg_clipfrac_lower": sums["clip_frac_lower"] / n,
            "actor/ppo_kl": sums["approx_kl"] / n,
            "actor/ratio_mean": sums["ratio_mean"] / n,
            "actor/ratio_max": sums["ratio_max"] / n,
            "actor/grad_norm": last_grad_norm,
            "actor/lr": float(self.optimizer.param_groups[0]["lr"]),
            "actor/kl_coef": self.cfg.kl_coef,
            # critic/*: reward and advantage stats (no value head; VeRL naming).
            "critic/score/mean": float(rewards_cpu.mean()),
            "critic/score/max": float(rewards_cpu.max()) if rewards_cpu.numel() > 0 else 0.0,
            "critic/score/min": float(rewards_cpu.min()) if rewards_cpu.numel() > 0 else 0.0,
            "critic/rewards/mean": float(rewards_cpu.mean()),
            "critic/rewards/max": float(rewards_cpu.max()) if rewards_cpu.numel() > 0 else 0.0,
            "critic/rewards/min": float(rewards_cpu.min()) if rewards_cpu.numel() > 0 else 0.0,
            "critic/rewards/std": float(rewards_cpu.std()) if rewards_cpu.numel() > 1 else 0.0,
            "critic/advantages/mean": float(adv_cpu.mean()) if adv_cpu.numel() > 0 else 0.0,
            "critic/advantages/max": float(adv_cpu.max()) if adv_cpu.numel() > 0 else 0.0,
            "critic/advantages/min": float(adv_cpu.min()) if adv_cpu.numel() > 0 else 0.0,
            "critic/advantages/abs_mean": sums["advantage_abs_mean"] / n,
            "critic/advantages/zero_group_frac": zero_group_frac,
            "critic/advantages/zero_group_solved_frac": zero_group_solved_frac,
            "critic/advantages/zero_group_failed_frac": zero_group_failed_frac,
            # Completions math_verify could not extract an answer from (scored 0).
            "critic/unparseable_frac": last_unparseable_frac,
            # Completions left ungraded (scored 0) when the reward wall budget ran out; MAX-reduced
            # so any rank's abandonment surfaces.
            "critic/budget_abandoned": last_budget_abandoned,
            "response_length/mean": float(resp_len_cpu.mean()),
            "response_length/max": float(resp_len_cpu.max()) if resp_len_cpu.numel() > 0 else 0.0,
            "response_length/min": float(resp_len_cpu.min()) if resp_len_cpu.numel() > 0 else 0.0,
            "response_length/clip_ratio": clip_ratio,
            "response/aborted_ratio": aborted_ratio,
            # Carry-pool accounting; staleness_max must never exceed cfg.max_staleness.
            **{f"rollout/partial/{k}": float(v) for k, v in (partial_stats or {}).items()},
            "prompt_length/mean": float(prompt_lens.mean()) if prompt_lens.numel() > 0 else 0.0,
            "prompt_length/max": float(prompt_lens.max()) if prompt_lens.numel() > 0 else 0.0,
            "prompt_length/min": float(prompt_lens.min()) if prompt_lens.numel() > 0 else 0.0,
            "perf/total_num_tokens": global_tokens,
            "perf/throughput": throughput,
            # Decode rate over the rollout wall; perf/throughput divides by the whole iteration,
            # learner included.
            "perf/generated_tokens": generated_tokens,
            "perf/decode_throughput": generated_tokens / max(timings.get("rollout", 0.0), 1e-9),
            **{f"timing_s/{k}": v for k, v in timings.items()},
        }
        # Reduce over the world: post-reshard each rank trains a distinct 1/world slice. Rollout-derived
        # values are already global, so mean/max/min is a no-op for them; timings take the slowest rank.
        max_keys = {
            "actor/ratio_max", "critic/score/max", "critic/rewards/max",
            "critic/advantages/max", "response_length/max", "prompt_length/max",
            "critic/budget_abandoned",  # SUM would double-count tp-replicas
            "rollout/partial/staleness_max",
        } | {k for k in local_log if k.startswith("timing_s/")}
        min_keys = {
            "critic/score/min", "critic/rewards/min", "critic/advantages/min",
            "response_length/min", "prompt_length/min",
        }
        skip_keys = {
            "actor/grad_norm", "actor/lr", "actor/kl_coef",
            "perf/throughput",
            "perf/total_num_tokens",
            "perf/decode_throughput",
        }
        log = dp_reduce_metrics(
            local_log, self.world_size, self.device,
            max_keys=max_keys, min_keys=min_keys,
            sum_keys=set(), skip_keys=skip_keys,
            group=None,
        )
        log["perf/throughput"] = log["perf/total_num_tokens"] / max(log.get("timing_s/step", 0.0), 1e-9)
        # generated_tokens was pre-scaled by dp_size, so its world mean is the cluster sum.
        log["perf/decode_throughput"] = (
            log["perf/generated_tokens"] / max(log.get("timing_s/rollout", 0.0), 1e-9))
        return log

    def format_step(self, log: dict, iter_idx: int) -> str:
        """The ``iter N:`` console line. ``tps`` is the decode rate (generated tokens over the rollout
        wall); ``e2e`` is all tokens over the whole iteration."""
        return (
            "iter %d: score=%.3f±%.3f resp=%.1f unparse=%.3f pg_loss=%.4f "
            "kl=%.4e clip=%.3f ratio_mean=%.4f ratio_max=%.4f "
            "entropy=%.4f grad_norm=%.3f lr=%.2e t=%.1fs roll=%.1fs switch=%.1fs resync=%.1fs "
            "e2e=%.0f tps=%.0f"
            % (
                iter_idx,
                log["critic/score/mean"], log["critic/rewards/std"],
                log["response_length/mean"], log["critic/unparseable_frac"],
                log["actor/pg_loss"],
                log["actor/kl_loss"], log["actor/pg_clipfrac"],
                log["actor/ratio_mean"], log["actor/ratio_max"],
                log["actor/entropy"], log["actor/grad_norm"],
                log["actor/lr"],
                log["timing_s/step"],
                log["timing_s/rollout"],
                log["timing_s/switch_to_engine"],
                log["timing_s/resync"],
                log["perf/throughput"],
                log["perf/decode_throughput"],
            )
        ) + (
            # Present only when behavior logprobs were recorded (tis or log_behavior_logprobs).
            " pdiff=%.4f clipfrac=%.4f logw95=%.2f logwm=%.2f" % (log["rollout/partial/probs_diff"],
                                                                  log["rollout/partial/tis_clipped_frac"],
                                                                  log["rollout/partial/logw_p95"],
                                                                  log["rollout/partial/logw_mean"])
            if "rollout/partial/probs_diff" in log else ""
        )


class MetricFiles:
    """Rank 0's own record in ``output_dir``, kept whatever tracker is on. ``train_metrics.jsonl`` holds
    one row per iteration, ``eval_metrics.jsonl`` one row per evaluation, and ``eval_problems.jsonl`` one
    row per evaluated task with ``k`` and each problem's summed score over its k samples. Every row sits
    under the ``step`` wandb logs it at, and evaluation rows also carry their label (pre-train, iter,
    final, resume). A resume first drops the rows past its checkpoint, so each file holds one trajectory."""

    def __init__(self, output_dir: str | Path):
        self.train_path = Path(output_dir) / "train_metrics.jsonl"
        self.eval_path = Path(output_dir) / "eval_metrics.jsonl"
        self.problems_path = Path(output_dir) / "eval_problems.jsonl"

    def rewind(self, step: int) -> None:
        """Keep only the rows logged before ``step``, the first iteration a resume runs."""
        for path in (self.train_path, self.eval_path, self.problems_path):
            _keep_rows(path, lambda row: row["step"] < step)

    def log_step(self, step: int, metrics: dict) -> None:
        _append_row(self.train_path, {"step": step, "time": time.time(), **metrics})

    def log_eval(self, step: int, label: str, metrics: dict, problems: dict[str, dict]) -> None:
        now = time.time()
        _append_row(self.eval_path, {"step": step, "label": label, "time": now, **metrics})
        for task, record in problems.items():
            _append_row(self.problems_path,
                        {"step": step, "label": label, "time": now, "task": task, **record})


def _append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        # default=float for the tensor and numpy scalars a metric dict may carry.
        f.write(json.dumps(row, default=float) + "\n")


def _keep_rows(path: Path, keep: Callable[[dict], bool]) -> None:
    if not path.exists():
        return
    rows = [line for line in path.read_text().splitlines() if line and keep(json.loads(line))]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(row + "\n" for row in rows))
    tmp.replace(path)
