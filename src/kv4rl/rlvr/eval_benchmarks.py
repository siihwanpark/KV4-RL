"""Pinned math eval datasets and Math-Verify scoring protocols (not the official graders).

References (no upstream evaluator code is vendored):
https://github.com/OpenBMB/OlympiadBench/blob/ba5b26a7e2849940b598a9159c1190daa2b9175f/eval/auto_scoring_judge.py
https://github.com/QwenLM/Qwen2.5-Math/blob/a45202bd16f1ec06f433442dc1152d0074773465/evaluation/grader.py
https://github.com/huggingface/Math-Verify
Dataset licenses remain those of the linked distributions / original sources.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

from datasets import load_dataset

from .data import BOXED_INSTRUCTION

_SOURCES = {
    "amc23": {
        "dataset": "math-ai/amc23", "config": "default", "split": "test",
        "revision": "80815d37005feb82cd7f8fbc6901d5d3eff43057",
    },
    "olympiadbench": {
        "dataset": "math-ai/olympiadbench", "config": "default", "split": "test",
        "revision": "4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84",
    },
    "minervamath": {
        "dataset": "math-ai/minervamath", "config": "default", "split": "test",
        "revision": "ee46ddc498933b1977577953250ca5c66be64f96",
    },
}


def _rows(task: str, max_examples: int | None):
    source = _SOURCES[task]
    ds = load_dataset(
        source["dataset"], source["config"], split=source["split"],
        revision=source["revision"],
    )
    for i, row in enumerate(ds):
        if max_examples and i >= max_examples:
            break
        yield row


def _prompt(question: str, context: str | None = None) -> str:
    problem = str(question).strip()
    if context:
        problem = str(context).strip() + "\n\n" + problem
    return problem + "\n\n" + BOXED_INSTRUCTION


def load_amc23(max_examples: int | None = None) -> list[tuple[str, str]]:
    return [(_prompt(row["question"]), str(row["answer"]))
            for row in _rows("amc23", max_examples)]


def load_minervamath(max_examples: int | None = None) -> list[tuple[str, str]]:
    # Keep the unmodified reference for reproducibility; normalize only in scoring.
    return [(_prompt(row["question"]), str(row["answer"]))
            for row in _rows("minervamath", max_examples)]


def load_olympiadbench(max_examples: int | None = None) -> list[tuple[str, dict[str, Any]]]:
    examples = []
    scope = {"modality": "Text-only", "question_type": "Open-ended",
             "subject": "Math", "language": "English"}
    fields = ("final_answer", "is_multiple_answer", "answer_type", "error", "unit")
    for row in _rows("olympiadbench", max_examples):
        if any(row.get(k) != value for k, value in scope.items()):
            raise ValueError(f"OlympiadBench row {row.get('id')} is outside the pinned scope")
        if not isinstance(row["final_answer"], list) or not row["final_answer"]:
            raise ValueError(f"OlympiadBench row {row.get('id')} has no answer list")
        examples.append((_prompt(row["question"], row.get("context")),
                         {key: row[key] for key in fields}))
    return examples


@lru_cache(maxsize=1)
def _math_tools():
    from latex2sympy2_extended import NormalizationConfig
    from math_verify import parse, verify
    from math_verify.parser import LatexExtractionConfig
    from math_verify.utils import timeout

    configs = {units: (LatexExtractionConfig(
        normalization_config=NormalizationConfig(units=units)),)
        for units in (False, True)}

    @timeout(timeout_seconds=5)
    def numeric_value(expr):
        if getattr(expr, "is_number", False):
            value = float(expr.evalf(30))
            return value if math.isfinite(value) else None
        return None

    return parse, verify, configs, numeric_value


def _normalize(text: str) -> str:
    text = str(text).strip().replace("$", "").rstrip(".")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace("np.arcsin", r"\arcsin")
    text = re.sub(r"\\frac\s*([0-9])\s*([0-9])",
                  lambda m: r"\frac{" + m[1] + "}{" + m[2] + "}", text)
    # The parser reserves E as Euler's number, but indexed E is an energy variable.
    text = re.sub(r"(?<![A-Za-z\\])E(?=_)", lambda _: r"\mathrm{E}", text)
    text = text.replace(r"\odot", r"\mathrm{sun}")
    text = re.sub(r"_\{\s*\\(max|min)\s*\}",
                  lambda m: r"_{\mathrm{" + m[1] + "}}", text)
    # LaTeX otherwise interprets 4.5e33 as 4.5 * e * 33, not 4.5 * 10**33.
    text = re.sub(r"(?<![\w.])([+-]?(?:\d+(?:\.\d*)?|\.\d+))[eE]([+-]?\d+)(?![\w.])",
                  lambda m: m[1] + r"\times10^{" + m[2] + "}", text)
    text = re.sub(r"(?<=\d)\.(?=\s*(?:/|$))", ".0", text)
    return text.strip()


def _boxes(text: str) -> list[str]:
    """All balanced boxes, retaining the separate answers of multi-part tasks."""
    answers, pos = [], 0
    while (match := re.search(r"\\boxed\s*\{", text[pos:])) is not None:
        start = pos + match.end()
        end, depth = start, 1
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth:
            break
        answers.append(text[start:end - 1])
        pos = end
    return answers


def _answer_text(completion: str, multiple: bool = False) -> str:
    answers = _boxes(completion)
    if answers:
        return ",".join(answers) if multiple else answers[-1]
    # Standard final-answer anchors, or a bare expression on the last line.
    tail = re.split(r"(?:final answer|answer)\s*(?:is|:)\s*", completion,
                    flags=re.IGNORECASE)[-1]
    return tail.strip().splitlines()[-1] if tail.strip() else ""


@lru_cache(maxsize=4096)
def _parse(text: str, units: bool = False):
    parse, _, configs, _ = _math_tools()
    try:
        text = text.replace(r"\%", "%").replace("%", r"\cdot(1/100)")
        result = parse(r"\boxed{" + text + "}", extraction_config=configs[units],
                       fallback_mode="no_fallback", parsing_timeout=5)
        return result[0] if result else None
    except Exception:
        return None


@lru_cache(maxsize=4096)
def _number(expr):
    try:
        return _math_tools()[3](expr)
    except Exception:
        return None


def _as_tuple(expr):
    # LaTeX (1,2) is ambiguous: answer_type disambiguates point vs interval.
    from sympy import FiniteSet, Interval, Tuple
    if isinstance(expr, Interval) and expr.left_open and expr.right_open:
        return Tuple(expr.start, expr.end)
    if isinstance(expr, FiniteSet):
        return FiniteSet(*(_as_tuple(item) for item in expr.args))
    return expr


def _perfect_match(golds, predictions, equal) -> bool:
    """Bipartite matching avoids greedy mistakes when tolerance bands overlap."""
    if len(golds) != len(predictions):
        return False
    edges = [[j for j, pred in enumerate(predictions) if equal(i, gold, pred)]
             for i, gold in enumerate(golds)]
    owners: dict[int, int] = {}

    def assign(i, seen):
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in owners or assign(owners[j], seen):
                    owners[j] = i
                    return True
        return False

    return all(assign(i, set()) for i in range(len(golds)))


def _equal(gold, pred, *, abs_tol: float, rel_tol: float) -> bool:
    from math_verify.grader import is_assignment_relation
    from sympy import Eq, FiniteSet, Tuple
    if gold is None or pred is None:
        return False
    if isinstance(pred, Eq) and not isinstance(gold, Eq):
        pred = pred.rhs
    elif isinstance(gold, Eq) and not isinstance(pred, Eq) and is_assignment_relation(gold):
        gold = gold.rhs
    if isinstance(gold, FiniteSet) or isinstance(pred, FiniteSet):
        gs = gold.args if isinstance(gold, FiniteSet) else (gold,)
        ps = pred.args if isinstance(pred, FiniteSet) else (pred,)
        return _perfect_match(gs, ps, lambda _, g, p: _equal(
            g, p, abs_tol=abs_tol, rel_tol=rel_tol))
    if isinstance(gold, Tuple) or isinstance(pred, Tuple):
        return (isinstance(gold, Tuple) and isinstance(pred, Tuple)
                and len(gold) == len(pred) and all(_equal(
                    g, p, abs_tol=abs_tol, rel_tol=rel_tol) for g, p in zip(gold, pred)))
    g_num, p_num = _number(gold), _number(pred)
    if g_num is not None or p_num is not None:
        return (g_num is not None and p_num is not None
                and math.isclose(g_num, p_num, abs_tol=abs_tol * (1 + 1e-12), rel_tol=rel_tol))
    return _math_tools()[1](gold, pred, float_rounding=12, numeric_precision=30,
                           timeout_seconds=5)


def _strip_unit(text: str, unit: str | None) -> str:
    if not unit:
        return text
    unit = _normalize(unit)
    # Percent here denotes the requested magnitude (4.2 percent), not 0.042.
    if unit == "%":
        return re.sub(r"(?:\\%|%|\\(?:text|mathrm)\{(?:percent|%)\})", "", text)
    if "circ" in unit:
        return re.sub(r"\^\{?\\circ\}?|°", "", text)
    return re.sub(r"(?:\\(?:text|mathrm)\{\s*" + re.escape(unit)
                  + r"\s*\}|(?<![A-Za-z])" + re.escape(unit) + r"\b)\s*$", "", text)


def _split_top_level(text: str) -> list[str]:
    depth, start, parts = 0, 0, []
    for i, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return parts


def _components(text: str):
    from sympy import FiniteSet
    values = []
    for part in _split_top_level(text):
        parsed = _parse(part)
        # Expand sets / plus-minus, but retain repeated comma-separated answers.
        values.extend(parsed.args if isinstance(parsed, FiniteSet) else [parsed])
    return values


def _olympiad_score(completion: str, gold: dict[str, Any]) -> float:
    reference = _strip_unit(_normalize(",".join(gold["final_answer"])), gold.get("unit"))
    prediction = _strip_unit(_normalize(_answer_text(
        completion, bool(gold["is_multiple_answer"]))), gold.get("unit"))
    if gold["answer_type"] == "Interval":
        # The pinned reference contains `t(0,4]`; retain its interval rather than
        # requiring a model to reproduce the missing membership sign.
        reference = re.sub(r"^[A-Za-z]\s*(?:\\in\s*)?(?=[\[(])", "", reference)
        prediction = re.sub(r"^[A-Za-z]\s*(?:\\in\s*)?(?=[\[(])", "", prediction)
    if not reference or not prediction:
        return 0.0
    # Exact reference is meaningful even for notation the symbolic parser lacks.
    if reference == prediction:
        return 1.0
    precisions = [float(p) if p else 1e-8
                  for p in str(gold.get("error") or "1e-8").split(",")]
    if any(not math.isfinite(p) or p < 0 for p in precisions):
        raise ValueError("OlympiadBench error must be finite and nonnegative")
    if gold["is_multiple_answer"] or len(precisions) > 1:
        gs, ps = _components(reference), _components(prediction)
        if gold["answer_type"] == "Tuple":
            gs, ps = list(map(_as_tuple, gs)), list(map(_as_tuple, ps))
        if len(precisions) == 1:
            precisions *= len(gs)
        elif len(precisions) != len(gs):
            raise ValueError("OlympiadBench error count does not match answer count")
        return float(_perfect_match(gs, ps, lambda i, a, b: _equal(
            a, b, abs_tol=precisions[i], rel_tol=0)))
    g, p = _parse(reference), _parse(prediction)
    if gold["answer_type"] == "Tuple":
        g, p = _as_tuple(g), _as_tuple(p)
    return float(_equal(g, p, abs_tol=precisions[0], rel_tol=0))


def score_olympiadbench(*, prompts, completions, ground_truths) -> list[float]:
    if len(completions) != len(ground_truths):
        raise ValueError("completions / ground_truths length mismatch")
    return [_olympiad_score(c, gt) for c, gt in zip(completions, ground_truths)]


def _minerva_score(completion: str, gold: str) -> float:
    reference = _normalize(gold)
    prediction = _normalize(_answer_text(completion))
    if not reference or not prediction:
        return 0.0
    if reference == prediction:
        return 1.0
    g = _parse(reference)
    # Strip display units only when the reference is a scalar number. In symbolic
    # answers, e.g. 37m/4, the same letters are variables and must remain intact.
    p = _parse(prediction, units=_number(g) is not None)
    return float(_equal(g, p, abs_tol=0, rel_tol=1e-4))


def score_minervamath(*, prompts, completions, ground_truths) -> list[float]:
    if len(completions) != len(ground_truths):
        raise ValueError("completions / ground_truths length mismatch")
    return [_minerva_score(c, gt) for c, gt in zip(completions, ground_truths)]
