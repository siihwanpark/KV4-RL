"""Compare two rollout-quantization arms of a ``scripts/run_exp.sh`` grid from the cells' eval_problems.jsonl.

    python -m kv4rl.rlvr.compare outputs/exp --baseline bf16 --variant kv4 --margin 2
        [--model 8b] [--recipe T128G8M16384] [--at final | pre-train | <updates>] [--tasks ...] [--json F]

The claim under test is about the training procedure, so the unit of replication is the training seed and
the verdict rests on seed-level scores alone. The per-problem records serve the two layers under it.

1. Checkpoint: a task's score is the mean over problems of p_i = correct_i / k, and its sampling variance at
   fixed weights is sum_i p_i (1 - p_i) / (k - 1) / n^2.
2. Seed pair: runs sharing a seed saw the same prompts in the same order, so their per-problem differences
   give a paired mean, with a standard error over problems and one from evaluation sampling alone.
3. Procedure: Welch's t over the seed-level scores gives the difference and its CIs. At margin delta
   (percentage points) the variant is non-inferior when the two-sided 90% CI's lower end exceeds -delta,
   inferior when its upper end falls below -delta, and inconclusive otherwise.

The primary endpoint is the unweighted mean over tasks, and per-task rows are secondary. ``--at pre-train``
compares evaluations of the same base weights, so its differences measure the evaluator's own noise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

CELL = re.compile(r"^(?P<model>[^-]+)-(?P<recipe>T\d+G\d+M\d+)-(?P<quant>[^-]+)-s(?P<seed>\d+)$")
PRIMARY = "mean"


@dataclass(frozen=True)
class TaskEval:
    """One task of one evaluation: ``p`` holds each problem's mean score over its ``k`` samples."""
    k: int
    p: np.ndarray

    @property
    def score(self) -> float:
        return float(self.p.mean())

    @property
    def eval_var(self) -> float:
        return float((self.p * (1 - self.p)).sum() / (self.k - 1) / self.p.size ** 2) if self.k > 1 else math.nan


def load_cells(root: Path, model: str, recipe: str, quants: set[str], at: str) -> dict:
    """``{(quant, seed): {task: TaskEval}}`` for the evaluation ``at`` selects; the last row wins where a
    resume evaluated the same step again."""
    cells: dict[tuple[str, int], dict[str, TaskEval]] = {}
    for path in sorted(root.glob("*/eval_problems.jsonl")):
        m = CELL.match(path.parent.name)
        if m is None or m["model"] != model or m["recipe"] != recipe or m["quant"] not in quants:
            continue
        tasks: dict[str, TaskEval] = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if _selected(row, at):
                tasks[row["task"]] = TaskEval(k=row["k"], p=np.asarray(row["correct"], float) / row["k"])
        if tasks:
            cells[(m["quant"], int(m["seed"]))] = tasks
    return cells


def _selected(row: dict, at: str) -> bool:
    if at in ("final", "pre-train"):
        return row["label"] == at
    # The evaluation after N updates runs at step N - 1.
    return row["label"] != "pre-train" and row["step"] == int(at) - 1


def endpoint(tasks: dict[str, TaskEval], names: list[str]) -> tuple[float, float]:
    """Score and evaluation variance of the unweighted mean over ``names``."""
    return (float(np.mean([tasks[t].score for t in names])),
            float(sum(tasks[t].eval_var for t in names)) / len(names) ** 2)


def welch(v: np.ndarray, b: np.ndarray, level: float) -> tuple[float, float, float]:
    """Difference of means, Welch–Satterthwaite df, and the two-sided ``level`` CI half-width."""
    va, vb = v.var(ddof=1) / v.size, b.var(ddof=1) / b.size
    se2 = va + vb
    df = se2 ** 2 / (va ** 2 / (v.size - 1) + vb ** 2 / (b.size - 1)) if se2 > 0 else math.inf
    return float(v.mean() - b.mean()), df, float(stats.t.ppf(0.5 + level / 2, df) * math.sqrt(se2))


def verdict(diff: float, half90: float, margin: float | None) -> str:
    if margin is None:
        return "-"
    if diff - half90 > -margin:
        return "non-inferior"
    if diff + half90 < -margin:
        return "inferior"
    return "inconclusive"


def seeds_needed(v: np.ndarray, b: np.ndarray, margin: float) -> int | None:
    """Seeds per arm at which the 90% CI's lower end clears -margin if the true difference were 0 and the
    spread stayed as observed; a planning figure, not a result."""
    s2 = (v.var(ddof=1) + b.var(ddof=1)) / 2
    if s2 == 0:
        return None
    for n in range(2, 101):
        if stats.t.ppf(0.95, 2 * n - 2) * math.sqrt(2 * s2 / n) < margin:
            return n
    return None


def compare(cells: dict, baseline: str, variant: str, names: list[str], margin: float | None) -> dict:
    arms = {q: sorted(s for (arm, s) in cells if arm == q) for q in (baseline, variant)}
    report: dict = {"seeds": arms, "tasks": names, "checkpoints": {}, "pairs": {}, "procedure": {},
                    "variance": {}, "seed_paired": {}}
    for (quant, seed), tasks in sorted(cells.items()):
        score, var = endpoint(tasks, names)
        report["checkpoints"][f"{quant}-s{seed}"] = {
            PRIMARY: (100 * score, 100 * math.sqrt(var)),
            **{t: (100 * tasks[t].score, 100 * math.sqrt(tasks[t].eval_var)) for t in names}}

    for seed in sorted(set(arms[baseline]) & set(arms[variant])):
        b, v = cells[(baseline, seed)], cells[(variant, seed)]
        for t in names:
            if b[t].p.size != v[t].p.size:
                raise ValueError(f"{t}: seed {seed} arms evaluated {b[t].p.size} vs {v[t].p.size} problems")
            d = v[t].p - b[t].p
            report["pairs"][f"s{seed}/{t}"] = {
                "n": int(d.size), "diff": 100 * float(d.mean()),
                "se_problems": 100 * float(d.std(ddof=1) / math.sqrt(d.size)),
                "se_eval": 100 * math.sqrt(v[t].eval_var + b[t].eval_var),
                "worse": int((d < 0).sum()), "better": int((d > 0).sum())}

    for metric in [PRIMARY, *names]:
        per_arm = {}
        for q in (baseline, variant):
            rows = [endpoint(cells[(q, s)], names) if metric == PRIMARY else
                    (cells[(q, s)][metric].score, cells[(q, s)][metric].eval_var) for s in arms[q]]
            per_arm[q] = (100 * np.array([r[0] for r in rows]), 1e4 * np.array([r[1] for r in rows]))
        b, v = per_arm[baseline][0], per_arm[variant][0]
        if min(b.size, v.size) < 2:
            continue
        # Pooled within-arm variance: three seeds alone give an SD known only to a factor of several.
        df_pooled = b.size + v.size - 2
        between = float(((b.size - 1) * b.var(ddof=1) + (v.size - 1) * v.var(ddof=1)) / df_pooled)
        eval_var = float(np.concatenate([per_arm[baseline][1], per_arm[variant][1]]).mean())
        report["variance"][metric] = {
            "df": df_pooled, "seed_to_seed_sd": math.sqrt(between), "eval_sd": math.sqrt(eval_var),
            "training_seed_sd": math.sqrt(max(0.0, between - eval_var))}
        diff, df, half90 = welch(v, b, 0.90)
        _, _, half95 = welch(v, b, 0.95)
        report["procedure"][metric] = {
            "baseline": (float(b.mean()), float(b.std(ddof=1))), "variant": (float(v.mean()), float(v.std(ddof=1))),
            "diff": diff, "ci90": (diff - half90, diff + half90), "ci95": (diff - half95, diff + half95),
            "df": df, "verdict": verdict(diff, half90, margin)}
        if metric == PRIMARY and margin is not None:
            report["procedure"][metric]["seeds_needed"] = seeds_needed(v, b, margin)
        common = sorted(set(arms[baseline]) & set(arms[variant]))
        if len(common) >= 2:
            ds = np.array([v[arms[variant].index(s)] - b[arms[baseline].index(s)] for s in common])
            half = float(stats.t.ppf(0.95, ds.size - 1) * ds.std(ddof=1) / math.sqrt(ds.size))
            report["seed_paired"][metric] = {"diff": float(ds.mean()), "ci90": (ds.mean() - half, ds.mean() + half)}
    return report


def render(report: dict, baseline: str, variant: str, margin: float | None, header: str) -> str:
    names, out = report["tasks"], [header, ""]
    out.append("1. Checkpoints: score (pp) +- evaluation SE at fixed weights")
    out.append(f"{'cell':<14}" + "".join(f"{m:>18}" for m in [PRIMARY, *names]))
    for cell, row in report["checkpoints"].items():
        out.append(f"{cell:<14}" + "".join(f"{row[m][0]:>11.2f}+-{row[m][1]:<5.2f}" for m in [PRIMARY, *names]))
    out += ["", f"2. Same-seed pairs: {variant} - {baseline} (pp), paired over problems"]
    out.append(f"{'pair':<22}{'n':>5}{'diff':>8}{'SE(problems)':>14}{'SE(eval)':>10}{'worse/better':>14}")
    for key, r in report["pairs"].items():
        out.append(f"{key:<22}{r['n']:>5}{r['diff']:>8.2f}{r['se_problems']:>14.2f}{r['se_eval']:>10.2f}"
                   f"{r['worse']:>8}/{r['better']:<5}")
    out += ["", f"3. Procedure: {variant} - {baseline} over seeds (pp), Welch's t"
                + (f", margin {margin:g}" if margin is not None else "")]
    out.append(f"{'metric':<15}{baseline + ' mean+-sd':>17}{variant + ' mean+-sd':>17}{'diff':>8}"
               f"{'90% CI':>18}{'95% CI':>18}{'df':>6}  verdict")
    for metric, r in report["procedure"].items():
        out.append(f"{metric:<15}{r['baseline'][0]:>11.2f}+-{r['baseline'][1]:<4.2f}"
                   f"{r['variant'][0]:>11.2f}+-{r['variant'][1]:<4.2f}{r['diff']:>8.2f}"
                   f"{r['ci90'][0]:>9.2f},{r['ci90'][1]:<8.2f}{r['ci95'][0]:>9.2f},{r['ci95'][1]:<8.2f}"
                   f"{r['df']:>6.1f}  {r['verdict']}")
    primary = report["procedure"].get(PRIMARY, {})
    if primary.get("seeds_needed"):
        out.append(f"Planning: with this spread and a true difference of 0, {primary['seeds_needed']} seeds "
                   f"per arm would put the {PRIMARY} 90% CI's lower end above -{margin:g}.")
    if report["seed_paired"]:
        out += ["", "Secondary, paired by seed (same prompts and init): diff and 90% CI"]
        for metric, r in report["seed_paired"].items():
            out.append(f"{metric:<15}{r['diff']:>8.2f}{r['ci90'][0]:>9.2f},{r['ci90'][1]:<8.2f}")
    out += ["", "Variance (pp), pooled over both arms: seed-to-seed SD, evaluation SD, and the training-seed "
                "SD left after removing evaluation noise"]
    out.append(f"{'metric':<15}{'df':>4}{'seed-to-seed':>14}{'eval':>8}{'training':>10}")
    for metric, r in report["variance"].items():
        flag = ("  <- evaluation noise is comparable; a larger k would help here"
                if r["training_seed_sd"] <= r["eval_sd"] else "")
        out.append(f"{metric:<15}{r['df']:>4}{r['seed_to_seed_sd']:>14.2f}{r['eval_sd']:>8.2f}"
                   f"{r['training_seed_sd']:>10.2f}{flag}")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="the grid's EXP_ROOT, e.g. outputs/exp")
    parser.add_argument("--baseline", default="bf16")
    parser.add_argument("--variant", default="kv4")
    parser.add_argument("--model", default="8b")
    parser.add_argument("--recipe", default="T128G8M16384")
    parser.add_argument("--at", default="final", help="final, pre-train, or a number of completed updates")
    parser.add_argument("--tasks", nargs="+", help="default: every task all cells evaluated")
    parser.add_argument("--margin", type=float, help="non-inferiority margin in percentage points")
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()

    cells = load_cells(args.root, args.model, args.recipe, {args.baseline, args.variant}, args.at)
    if not cells:
        raise SystemExit(f"no {args.model}-{args.recipe} cells with an evaluation at {args.at!r} under {args.root}")
    common = sorted(set.intersection(*(set(tasks) for tasks in cells.values())))
    names = args.tasks or common
    missing = sorted(set(names) - set(common))
    if missing:
        raise SystemExit(f"tasks {missing} are missing from some cells; they share {common}")
    report = compare(cells, args.baseline, args.variant, names, args.margin)
    header = (f"{args.variant} (variant) vs {args.baseline} (baseline): model {args.model}, recipe {args.recipe}, "
              f"evaluation at {args.at}\nseeds {report['seeds']}, tasks {names}")
    print(render(report, args.baseline, args.variant, args.margin, header))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
