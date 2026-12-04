"""The evidence scorer (AI-01..03): logistic regression over FEATURE_NAMES, stored as plain JSON (no pickle).

P(unit is genuine work evidence of the requirement). Artifacts: models/evidence_scorer_<embedder>.json, produced by
`python -m hiresense.evidence.train`. If an artifact is missing, a transparent hand-set prior is used and the
scorer reports `trained = False` (visible in traces), so a fresh checkout still runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import ROOT, settings
from .features import FEATURE_NAMES

MODEL_DIR = ROOT / "models"

# Hand-set prior (used only when no trained artifact exists).
_PRIOR = {
    "lex_match": 3.0, "sem_sim": 2.0, "ctx_job_description": 1.5, "ctx_job_title": 0.8, "ctx_summary": -1.5,
    "ctx_skills_list": -3.0, "ctx_profile_title": -1.5, "depth": 1.0, "weak": -2.5, "negation": -2.5,
    "lex_x_weak": -2.0, "duration": 0.3, "dates_invalid": 0.0, "injection": -4.0,
}


@dataclass
class Scorer:
    coef: np.ndarray
    intercept: float
    tau_met: float
    tau_gray: float
    feature_names: list[str]
    embedder: str
    trained: bool = True
    metrics: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros(0)
        z = X @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def to_json(self) -> dict:
        return {"feature_names": self.feature_names, "coef": [round(float(c), 6) for c in self.coef],
                "intercept": round(float(self.intercept), 6), "tau_met": self.tau_met, "tau_gray": self.tau_gray,
                "embedder": self.embedder, "metrics": self.metrics}


def artifact_path(kind: str) -> Path:
    return MODEL_DIR / f"evidence_scorer_{kind}.json"


def prior_scorer(kind: str) -> Scorer:
    s = settings()
    return Scorer(np.array([_PRIOR[n] for n in FEATURE_NAMES]), -3.0, s.tau_met, s.tau_gray, list(FEATURE_NAMES),
                  kind, trained=False)


@lru_cache(maxsize=4)
def load_scorer(kind: str) -> Scorer:
    path = artifact_path(kind)
    if not path.exists():
        return prior_scorer(kind)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["feature_names"] != FEATURE_NAMES:
        return prior_scorer(kind)
    return Scorer(np.array(d["coef"], dtype=np.float64), float(d["intercept"]), float(d["tau_met"]),
                  float(d.get("tau_gray", settings().tau_gray)), d["feature_names"], d["embedder"], True,
                  d.get("metrics", {}))
