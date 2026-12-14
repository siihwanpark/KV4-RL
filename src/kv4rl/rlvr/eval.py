"""Periodic evaluation: sample ``k`` completions per problem and report ``avg@k``, ``pass@k`` and each
problem's summed score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from kv4rl.engine import SamplingParams, resolve_stop_token_ids
from kv4rl.logging import get_logger

from .core.reward import MathVerify
from .data import load_aime2024, load_aime2025, load_math500, to_prompt_ids
from .eval_benchmarks import (
    load_amc23, load_olympiadbench, load_minervamath,
    score_olympiadbench, score_minervamath,
)
from .distributed import gather_sharded_scores

logger = get_logger(__name__)


@dataclass(frozen=True)
class EvalResult:
    """``metrics`` holds ``<task>/<key>`` floats. ``problems`` holds, per task, ``k`` and ``correct``:
    each problem's summed score over its k samples, in dataset order, which is what a comparison
    paired by problem needs."""
    metrics: dict[str, float]
    problems: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class _EvalTask:
    load: Callable[..., list[tuple[str, Any]]]
    k_attr: str
    score: Callable | None = None


_TASKS: dict[str, _EvalTask] = {
    "math": _EvalTask(load=lambda cfg: load_math500(cfg.eval_max_examples), k_attr="eval_math_k"),
    "aime24": _EvalTask(load=lambda cfg: load_aime2024(cfg.eval_max_examples), k_attr="eval_aime_k"),
    "aime25": _EvalTask(load=lambda cfg: load_aime2025(cfg.eval_max_examples), k_attr="eval_aime_k"),
    "amc23": _EvalTask(load=lambda cfg: load_amc23(cfg.eval_max_examples), k_attr="eval_amc_k"),
    "olympiadbench": _EvalTask(load=lambda cfg: load_olympiadbench(cfg.eval_max_examples),
                               k_attr="eval_olympiad_k", score=score_olympiadbench),
    "minervamath": _EvalTask(load=lambda cfg: load_minervamath(cfg.eval_max_examples),
                             k_attr="eval_minerva_k", score=score_minervamath),
}


def validate_eval_tasks(task_names) -> None:
    unknown = sorted(set(task_names) - _TASKS.keys())
    if unknown:
        raise ValueError(f"Unknown eval tasks {unknown!r}; available: {sorted(_TASKS)}")


def eval_tasks_for_step(cfg, completed_updates: int) -> list[str]:
    """Periodic tasks, plus the final-only tasks once training reaches ``num_iterations``."""
    tasks = list(cfg.eval_tasks)
    if completed_updates >= cfg.num_iterations:
        tasks.extend(cfg.eval_final_tasks)
    tasks = list(dict.fromkeys(tasks))
    validate_eval_tasks(tasks)
    return tasks


def run_eval_tasks(
    engine, tokenizer, cfg, task_names, *, rank: int = 0, world_size: int = 1,
    device: torch.device | None = None, group=None,
) -> EvalResult:
    """Run each task and merge metrics as ``<task>/<key>``. Rows shard over DP ranks (``rank``/``world_size``
    are dp_rank/dp_size); tp-peers run identical rows so their TP forward stays in lockstep."""
    validate_eval_tasks(task_names)
    out: dict[str, float] = {}
    problems: dict[str, dict[str, Any]] = {}
    for name in task_names:
        metrics, problems[name] = _evaluate(engine, tokenizer, cfg, name, _TASKS[name], rank,
                                            world_size, device, group)
        for k, v in metrics.items():
            out[f"{name}/{k}"] = float(v)
    return EvalResult(metrics=out, problems=problems)


def _evaluate(
    engine, tokenizer, cfg, name: str, task: _EvalTask,
    rank: int, world_size: int, device: torch.device | None, group=None,
) -> tuple[dict[str, float], dict[str, Any]]:
    examples = task.load(cfg)
    k = getattr(cfg, task.k_attr)
    if k < 1:
        raise ValueError(f"{name}: samples per problem must be >= 1, got {k}")
    if not examples:
        raise ValueError(f"{name}: evaluation dataset is empty")

    prompts = [p for p, _ in examples]
    ground_truths = [gt for _, gt in examples]

    # Problem-major replication: problem p occupies rows [p*k : (p+1)*k].
    token_ids: list[list[int]] = []
    for p in prompts:
        ids = to_prompt_ids(tokenizer, p)
        token_ids.extend([ids] * k)

    sampling = _sampling(engine, tokenizer, cfg)
    # Checked on the full prompt set before any forward so every rank raises together; the engine
    # would otherwise silently truncate generation at its cap.
    engine_cap = engine.max_gen_len
    if sampling.max_gen_len > engine_cap:
        raise ValueError(f"{name}: requested {sampling.max_gen_len} generation tokens, but engine "
                         f"allows {engine_cap}; use eval_force_bf16 with a matching eval budget")
    longest = max(map(len, token_ids))
    if longest + sampling.max_gen_len > engine.max_seq_len:
        raise ValueError(f"{name}: longest prompt ({longest}) + response cap ({sampling.max_gen_len}) "
                         f"exceeds engine context limit; set eval_max_prompt_length >= {longest} "
                         "with eval_force_bf16=True")

    rep_gts = [gt for gt in ground_truths for _ in range(k)]
    total = len(token_ids)

    # Round-robin rows so each problem's k samples spread across DP ranks and generation load balances.
    local_idx = list(range(rank, total, world_size))
    local_completions, local_lens = _generate(
        engine, tokenizer, [token_ids[i] for i in local_idx],
        sampling,
    )
    if len(local_completions) != len(local_idx) or len(local_lens) != len(local_idx):
        raise RuntimeError(f"{name}: engine returned incomplete evaluation generations")
    # Evaluation grades every sample: keep per-expression timeouts but drop the batch budget.
    scorer = task.score or MathVerify(batch_budget_s=float("inf"))
    local_scores = scorer(
        prompts=["" for _ in local_idx],
        completions=local_completions,
        ground_truths=[rep_gts[i] for i in local_idx],
    )
    if len(local_scores) != len(local_idx):
        raise RuntimeError(f"{name}: scorer returned incomplete evaluation scores")
    flat = gather_sharded_scores(local_scores, local_idx, total, world_size, device, group)
    flat_len = gather_sharded_scores(local_lens, local_idx, total, world_size, device, group)
    mean_len = sum(flat_len) / max(len(flat_len), 1)

    n = len(prompts)
    # Mean accuracy over all n*k samples is avg@k, the unbiased pass@1 estimate.
    mean_acc = sum(flat) / max(len(flat), 1)
    n_solved = sum(1 for i in range(n) if any(flat[i * k + j] > 0.5 for j in range(k)))
    pass_at_k = n_solved / max(n, 1)
    if rank == 0:
        logger.info("eval %s: %d problems x k=%d, avg@%d=%.4f pass@%d=%.4f", name, n, k, k, mean_acc, k, pass_at_k)
    correct = [sum(flat[i * k:(i + 1) * k]) for i in range(n)]
    return ({f"avg@{k}": mean_acc, f"pass@{k}": pass_at_k, "mean_gen_len": mean_len},
            {"k": k, "correct": [int(c) if float(c).is_integer() else float(c) for c in correct]})


def _sampling(engine, tokenizer, cfg) -> SamplingParams:
    stop_ids = resolve_stop_token_ids(engine.hf_model, tokenizer)
    return SamplingParams(
        temperature=cfg.eval_aime_temperature,
        top_p=cfg.eval_aime_top_p,
        max_gen_len=cfg.eval_max_response_length or cfg.max_response_length,
        eos_token_id=tokenizer.eos_token_id,
        stop_token_ids=stop_ids or None,
    )


def _generate(
    engine, tokenizer, token_ids: list[list[int]], sampling: SamplingParams,
) -> tuple[list[str], list[float]]:
    completions: list[str] = []
    lengths: list[float] = []
    chunk = max(1, engine.max_num_seqs)
    for start in range(0, len(token_ids), chunk):
        sequences = engine.generate(token_ids[start : start + chunk], sampling)
        for seq in sequences:
            P = seq.orig_prompt_len
            R = seq.num_generated_tokens
            resp_ids = seq.content[P : P + R].to("cpu", dtype=torch.int64).tolist()
            completions.append(tokenizer.decode(resp_ids, skip_special_tokens=True))
            lengths.append(float(R))
    return completions, lengths
