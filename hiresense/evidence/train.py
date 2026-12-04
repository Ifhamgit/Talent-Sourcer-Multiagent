"""Train the evidence scorer on the TUNE split of gold labels only (AI-03, EVAL-01).

    python -m hiresense.evidence.train --embedder hash    # artifact used by tests (offline)
    python -m hiresense.evidence.train --embedder onnx    # artifact used for full runs

Pair labels derive from the gold labels (see RUBRIC.md): the scorer target is "genuine work evidence of the skill";
recency and date validity are rules, so stale/contradiction/shallow quotes are positives; misleading, adjacent and
claim-only units are negatives; other units of the profile are sampled as negatives.
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np

from ..config import ROOT
from ..corpus import Corpus
from ..embed import get_embedder
from ..models import Requirement
from .features import FEATURE_NAMES, feature_matrix, lexical, weak_flag
from .scorer import Scorer, artifact_path
from .units import extract_units

LABELS = ROOT / "eval" / "labels" / "labels.json"
GOLD = ROOT / "eval" / "labels" / "gold_requirements.json"
POSITIVE_REASONS = {"work_evidence", "strong_depth", "stale", "shallow", "contradiction"}
# Hard-negative augmentation (EVAL-06 fix): generic weak-cue sentences, labelled 0. Wording is distinct from the
# probe set in eval/scorer_eval.py so the probe measures generalisation, not memorisation.
AUGMENT_TEMPLATES = [
    "Attended a {s} workshop.", "Worked alongside the {s} team on integration.", "Some exposure to {s} through demos.",
    "Basic familiarity with {s}.", "Keen to learn {s}.", "Completed an introductory {s} course.",
    "Interested in {s} for future projects.", "Familiar with {s} concepts.",
]
AUGMENT_SKILLS = ["Kafka", "Java", "Python", "Kubernetes", "Spark", "Airflow", "Rust", "AWS", "Go", "React",
                  "Terraform", "PostgreSQL", "Scala", "Docker", "GCP", "Flink", "Redis", "C++", "Kotlin", "Snowflake"]
AS_OF = (2026, 12)


def skill_req(m: dict) -> Requirement:
    return Requirement(id=m["key"], kind="must", type="skill", text=m["key"], terms=m["terms"],
                       params={"strong": m.get("strong", False)})


def gold_skill_items(split: str):
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    for lab in labels:
        if lab["split"] != split:
            continue
        for m in gold[lab["brief_id"]]["must"]:
            if m["type"] == "skill":
                yield lab, skill_req(m), lab["must_haves"][m["key"]]


def build_pairs(split: str = "tune", seed: int = 3, augment: bool = True):
    rng = random.Random(seed)
    corpus = Corpus.load(ROOT / "data" / "profiles.json")
    pairs, splits = [], set()
    for lab, req, g in gold_skill_items(split):
        splits.add(lab["split"])
        prof = corpus.get(lab["profile_id"])
        units = [u for u in extract_units(prof, AS_OF) if not u.injection_flag]
        cited = (g.get("evidence") or {}).get("quote")
        status, reason = g["status"], g.get("reason_code")
        used = set()
        for u in units:
            lex = lexical(req, u.text)
            y = None
            if cited and u.text == cited:
                y = 1 if reason in POSITIVE_REASONS else 0
            elif lex and u.context_type in ("job_description", "job_title"):
                if status == "not_met" and reason == "misleading":
                    y = 0
                elif reason in POSITIVE_REASONS and not weak_flag(u.text):
                    y = 1
            elif lex:  # skills list / summary / profile title: a claim, not work evidence
                y = 0
            if y is not None:
                pairs.append((lab["profile_id"], req, u, y))
                used.add(u.unit_id)
        rest = [u for u in units if u.unit_id not in used and u.context_type in ("job_description", "job_title")]
        for u in rng.sample(rest, min(3, len(rest))):
            pairs.append((lab["profile_id"], req, u, 0))
    if augment:
        pairs += augmentation_pairs(rng)
    return pairs, {"splits": splits, "n": len(pairs), "augmented": augment}


def augmentation_pairs(rng: random.Random):
    from ..models import EvidenceUnit
    from ..normalize import canonical_skill
    out = []
    for i, s in enumerate(AUGMENT_SKILLS):
        term = canonical_skill(s)
        req = Requirement(id=term, kind="must", type="skill", text=term, terms=[term])
        for j, t in enumerate(AUGMENT_TEMPLATES):
            start = rng.choice(["2019-03", "2021-06", "2023-01", "2024-09"])
            u = EvidenceUnit(unit_id=f"AUG:{i}:{j}", profile_id="AUG", source_path="jobs[0].description",
                             context_type="job_description", text=t.format(s=s), start=start, end=None, job_index=0)
            out.append(("AUG", req, u, 0))
    return out


def featurise(pairs, embedder):
    rows = [feature_matrix(req, [u], embedder, AS_OF)[0] for _pid, req, u, _y in pairs]
    return np.stack(rows).astype(float), np.array([y for *_, y in pairs])


def macro_f1(pairs) -> float:
    f1s = []
    for c in ("met", "not_met", "unknown"):
        tp = sum(1 for p, g in pairs if p == c and g == c)
        fp = sum(1 for p, g in pairs if p == c and g != c)
        fn = sum(1 for p, g in pairs if p != c and g == c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f1s) / 3


def train(kind: str) -> Scorer:
    from sklearn.linear_model import LogisticRegression

    from .verdicts import Assessor

    embedder = get_embedder(kind)
    if embedder.name != kind:
        raise SystemExit(f"embedder {kind} unavailable (got {embedder.name})")
    pairs, meta = build_pairs("tune")
    X, y = featurise(pairs, embedder)
    # Standardise so L2 treats features equally (a small-range semantic feature is otherwise penalised away and its
    # signal absorbed by the correlated binary cue flag); fold the scaler back into plain weights for export.
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000)
    clf.fit((X - mu) / sd, y)
    coef = clf.coef_[0] / sd
    intercept = float(clf.intercept_[0] - (clf.coef_[0] * mu / sd).sum())
    pair_acc = float((clf.predict((X - mu) / sd) == y).mean())
    corpus = Corpus.load(ROOT / "data" / "profiles.json")
    items = list(gold_skill_items("tune"))
    best = None
    for tau in [round(t, 2) for t in np.arange(0.40, 0.90, 0.05)]:
        sc = Scorer(coef, intercept, tau, 0.35, list(FEATURE_NAMES), kind)
        a = Assessor(scorer=sc, embedder=embedder)
        preds = [(a.verdict(corpus.get(lab["profile_id"]), req).status, g["status"]) for lab, req, g in items]
        f1 = macro_f1(preds)
        if best is None or f1 > best[0] + 1e-9 or (abs(f1 - best[0]) < 1e-9 and tau > best[1]):
            best = (f1, tau)
    gray = round(min(0.35, best[1] - 0.15), 2)
    scorer = Scorer(coef, intercept, best[1], gray, list(FEATURE_NAMES), kind,
                    metrics={"pairs": meta["n"], "positives": int(y.sum()), "tune_pair_accuracy": round(pair_acc, 4),
                             "tune_verdict_macro_f1": round(best[0], 4), "splits": sorted(meta["splits"])})
    artifact_path(kind).parent.mkdir(exist_ok=True)
    artifact_path(kind).write_text(json.dumps(scorer.to_json(), indent=1) + "\n", encoding="utf-8", newline="\n")
    return scorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="hash", choices=["hash", "onnx"])
    a = ap.parse_args()
    sc = train(a.embedder)
    print(json.dumps(sc.to_json(), indent=1))


if __name__ == "__main__":
    main()
