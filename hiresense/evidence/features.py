"""Feature representation for (requirement, evidence unit) pairs (AI-02). Skill-agnostic so it generalises to unseen
skills: nothing here is specific to Java or Kafka; the requirement enters only through its aliases and embedding."""

from __future__ import annotations

import re

import numpy as np

from .. import normalize as N
from .. import vocab
from ..models import EvidenceUnit, Requirement

FEATURE_NAMES = [
    "lex_match", "sem_sim", "ctx_job_description", "ctx_job_title", "ctx_summary", "ctx_skills_list",
    "ctx_profile_title", "depth", "weak", "negation", "lex_x_weak", "duration", "dates_invalid", "injection",
    "learn_vs_do",
]
# Skill-neutral prototypes: does the sentence read like learning/observing, or like doing/owning? (EVAL-06 fix)
LEARN_PROTOTYPES = [
    "attended a training workshop about the technology", "learning the basics of the tool in my spare time",
    "watched other engineers use the system", "took an online course and read tutorials about it",
    "interested in getting experience with it in the future", "familiar with the concepts from reading articles",
    "helped another team that owned it with testing",
]
DO_PROTOTYPES = [
    "built and operated the production system", "designed and owned the service in production",
    "wrote and maintained the code for the platform", "scaled the infrastructure and handled on-call",
    "implemented features used by customers", "migrated and optimised the pipelines",
]
_CTX = ["job_description", "job_title", "summary", "skills_list", "profile_title"]


def _cue_rx(cues: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(re.escape(c) for c in sorted(cues, key=len, reverse=True)) + r")", re.I)


_DEPTH = _cue_rx(vocab.DEPTH_CUES)
_STRONG = _cue_rx(vocab.STRONG_DEPTH_CUES)
_WEAK = _cue_rx(vocab.WEAK_CUES)
_NEG = _cue_rx(vocab.NEGATION_CUES)


def depth_count(text: str) -> int:
    return len(_DEPTH.findall(text or ""))


def has_strong_depth(text: str) -> bool:
    return bool(_STRONG.search(text or ""))


def weak_flag(text: str) -> bool:
    return bool(_WEAK.search(text or ""))


def negation_flag(text: str) -> bool:
    return bool(_NEG.search(text or ""))


def req_query_text(req: Requirement) -> str:
    """Natural-ish phrase for the requirement, used for the embedding similarity."""
    parts = []
    for t in req.terms or [req.text]:
        syn = N.synonyms(t)
        parts.append(f"{t.replace('_', ' ')} ({', '.join(syn[:6])})")
    return "experience with " + "; ".join(parts)


def unit_months(u: EvidenceUnit, as_of) -> int:
    if u.job_index is None or not u.dates_valid:
        return 0
    s = N.parse_month(u.start)
    e = as_of if u.end is None else N.parse_month(u.end)
    return N.months_between(s, e) if s and e else 0


def lexical(req: Requirement, text: str) -> bool:
    return N.mentions(text, req.terms or [req.text])


def feature_matrix(req: Requirement, units: list[EvidenceUnit], embedder, as_of=(2026, 12)) -> np.ndarray:
    if not units:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    q = embedder.encode([req_query_text(req)])[0]
    U = embedder.encode([u.text for u in units])
    sims = U @ q
    learn = (U @ embedder.encode(LEARN_PROTOTYPES).T).max(axis=1)
    do = (U @ embedder.encode(DO_PROTOTYPES).T).max(axis=1)
    rows = []
    for u, sim, lv, dv in zip(units, sims, learn, do):
        lex = 1.0 if lexical(req, u.text) else 0.0
        weak = 1.0 if weak_flag(u.text) else 0.0
        row = [lex, float(sim)]
        row += [1.0 if u.context_type == c else 0.0 for c in _CTX]
        row += [
            min(depth_count(u.text), 3) / 3.0,
            weak,
            1.0 if negation_flag(u.text) else 0.0,
            lex * weak,
            min(unit_months(u, as_of), 60) / 60.0,
            1.0 if (u.job_index is not None and not u.dates_valid) else 0.0,
            1.0 if u.injection_flag else 0.0,
            float(lv - dv),
        ]
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)
