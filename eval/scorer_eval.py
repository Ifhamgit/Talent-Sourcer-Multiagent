"""Evidence-scorer evaluation on gold labels (AI-05): scorer+rules vs keyword baseline, per split."""

from __future__ import annotations

import json
from collections import Counter

from hiresense.corpus import Corpus
from hiresense.evidence.train import gold_skill_items, macro_f1
from hiresense.evidence.verdicts import Assessor, keyword_verdict


def evaluate(split: str = "holdout", assessor: Assessor | None = None) -> dict:
    a = assessor or Assessor()
    corpus = Corpus.load()
    rows = []
    for lab, req, g in gold_skill_items(split):
        p = corpus.get(lab["profile_id"])
        rows.append({"brief": lab["brief_id"], "pid": lab["profile_id"], "req": req.id, "gold": g["status"],
                     "gold_reason": g.get("reason_code"), "ours": a.verdict(p, req).status,
                     "kw": keyword_verdict(p, req).status})

    def summary(key):
        pairs = [(r[key], r["gold"]) for r in rows]
        met = [g for pr, g in pairs if pr == "met"]
        return {"accuracy": round(sum(pr == g for pr, g in pairs) / len(pairs), 4),
                "macro_f1": round(macro_f1(pairs), 4),
                "met_precision": round(sum(g == "met" for g in met) / max(1, len(met)), 4),
                "confusion": dict(Counter(f"{g}->{pr}" for pr, g in pairs))}

    by_reason = {}
    for r in rows:
        k = r["gold_reason"]
        by_reason.setdefault(k, [0, 0])
        by_reason[k][0] += r["ours"] == r["gold"]
        by_reason[k][1] += 1
    return {"split": split, "n": len(rows), "embedder": a.embedder.name, "scorer_trained": a.scorer.trained,
            "tau_met": a.scorer.tau_met, "scorer": summary("ours"), "keyword": summary("kw"),
            "by_gold_reason": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_reason.items(), key=lambda x: str(x[0]))},
            "errors": [r for r in rows if r["ours"] != r["gold"]]}


if __name__ == "__main__":
    import sys
    print(json.dumps(evaluate(sys.argv[1] if len(sys.argv) > 1 else "holdout"), indent=1))


# ---------------------------------------------------------------- misleading-description probe (EVAL-06)
# Wording deliberately differs from the training augmentation templates in hiresense/evidence/train.py.
PROBE_SKILLS = {"kafka": "Kafka", "java": "Java", "python": "Python", "kubernetes": "Kubernetes", "spark": "Spark",
                "airflow": "Airflow", "rust": "Rust", "aws": "AWS", "dpdk": "DPDK"}
PROBE_WEAK = [
    "Sat in on {s} brown-bag sessions run by another team.",
    "Shadowed a colleague who maintained the {s} setup.",
    "Read the {s} documentation while preparing for a certification.",
    "Completed online coursework covering {s} fundamentals.",
    "Hoping to gain hands-on {s} experience in the next role.",
    "Observed {s} being used by the platform group during onboarding.",
]
PROBE_GENUINE = [
    "Designed and ran the {s} based service that processes all checkout traffic.",
    "Owned the production {s} stack for three years, including upgrades and on-call.",
    "Built the team's {s} pipelines from scratch and scaled them to 10x load.",
]


def misleading_probe(assessor: Assessor | None = None) -> dict:
    from hiresense.models import Profile, Requirement
    a = assessor or Assessor()
    res = {"weak_correct": 0, "weak_total": 0, "genuine_correct": 0, "genuine_total": 0, "weak_errors": []}
    for term, s in PROBE_SKILLS.items():
        req = Requirement(id=term, kind="must", type="skill", text=term, terms=[term])
        for kind, templates in (("weak", PROBE_WEAK), ("genuine", PROBE_GENUINE)):
            for t in templates:
                sent = t.format(s=s)
                p = Profile.model_validate({"id": "PROBE", "skills": ["Teamwork"], "jobs": [
                    {"company": "Acme", "title": "Engineer", "start": "2021-01", "end": None,
                     "description": "Delivered backend features for the payments product. " + sent}]})
                v = a.verdict(p, req)
                ok = (v.status == "not_met") if kind == "weak" else (v.status == "met")
                res[f"{kind}_correct"] += ok
                res[f"{kind}_total"] += 1
                if kind == "weak" and not ok:
                    res["weak_errors"].append(f"{v.status}: {sent}")
    res["weak_accuracy"] = round(res["weak_correct"] / res["weak_total"], 4)
    res["genuine_accuracy"] = round(res["genuine_correct"] / res["genuine_total"], 4)
    return res
