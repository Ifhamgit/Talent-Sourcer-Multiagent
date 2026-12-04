"""Evaluation metrics (EVAL-03). Definitions fixed in docs/EVAL_PLAN.md §3 before any run."""

from __future__ import annotations

import math
import statistics


def latency_summary(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "median": None, "p95": None, "mean": None}
    s = sorted(xs)
    return {"n": len(s), "median": round(statistics.median(s), 4), "p95": round(s[max(0, math.ceil(0.95 * len(s)) - 1)], 4),
            "mean": round(sum(s) / len(s), 4)}


def ndcg_at_k(ranked: list[str], grade, pool: list[str], k: int = 5) -> float:
    dcg = sum((2 ** grade(p) - 1) / math.log2(i + 2) for i, p in enumerate(ranked[:k]))
    ideal = sorted((grade(p) for p in pool), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def precision_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    top = ranked[:k]
    return sum(1 for p in top if p in relevant) / k if top else 0.0


def recall(found: set[str], relevant: set[str]) -> float:
    return len(found & relevant) / len(relevant) if relevant else 1.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0
