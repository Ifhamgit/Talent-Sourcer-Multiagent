"""Labelling aid: print pool profiles compactly with numbered evidence units, and compile compact labels to JSON.

    python -m tools.label_view show b1            # view the pool for brief b1 (profile JSON only)
    python -m tools.label_view compile            # eval/labels/raw_labels.txt -> eval/labels/labels.json

Compact label line (one per brief/profile):
    b1 P051 0 | java=not_met/stale@u9 | kafka=not_met/stale@u10 | location=met/work_evidence@city | years=met/work_evidence
`@uN` = unit index shown by `show` (resolved to source_path + exact quote), `@city` = the city field, none = no quote.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from hiresense.corpus import Corpus
from hiresense.evidence.units import extract_units
from hiresense.normalize import computed_months, date_contradictions

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "eval" / "labels"


def show(bid: str) -> None:
    corpus = Corpus.load(ROOT / "data" / "profiles.json")
    pool = json.loads((LAB / "label_pool.json").read_text(encoding="utf-8"))[bid]
    for pid in pool:
        p = corpus.get(pid)
        months = computed_months(p, (2026, 12))
        print(f"== {pid} | city={p.city!r} | claimed={p.years_experience} | computed={months / 12:.1f}y | "
              f"bad_dates={date_contradictions(p, (2026, 12))}")
        for i, u in enumerate(extract_units(p, (2026, 12))):
            if u.context_type == "skills_list":
                continue
            when = f"[{u.start}..{u.end or 'now'}{'' if u.dates_valid else ' INVALID'}]" if u.job_index is not None else ""
            print(f"  u{i} {u.source_path} {when} {u.text}")
        print(f"  skills: {p.skills}")


LINE = re.compile(r"^(b\d)\s+(\S+)\s+(\d)\s*(.*)$")


def compile_labels() -> None:
    corpus = Corpus.load(ROOT / "data" / "profiles.json")
    labels = []
    for raw in (LAB / "raw_labels.txt").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = LINE.match(raw)
        if not m:
            raise SystemExit(f"bad line: {raw}")
        bid, pid, rel, rest = m.groups()
        p = corpus.get(pid)
        units = extract_units(p, (2026, 12))
        musts = {}
        notes = ""
        for part in [x.strip() for x in rest.split("|") if x.strip()]:
            if part.startswith("note:"):
                notes = part[5:].strip()
                continue
            key, val = part.split("=", 1)
            status_reason, _, ref = val.partition("@")
            status, _, reason = status_reason.partition("/")
            ev = None
            if ref.startswith("u"):
                u = units[int(ref[1:])]
                ev = {"source_path": u.source_path, "quote": u.text}
            elif ref == "city":
                ev = {"source_path": "city", "quote": p.city}
            musts[key] = {"status": status, "reason_code": reason or None, "evidence": ev}
        labels.append({"brief_id": bid, "profile_id": pid, "relevance": int(rel), "must_haves": musts, "notes": notes})
    # holdout split: 10 per brief, stratified by relevance, seed 11 (fixed; written once)
    rng = random.Random(11)
    for bid in sorted({l["brief_id"] for l in labels}):
        group = sorted((l for l in labels if l["brief_id"] == bid), key=lambda l: (l["relevance"], l["profile_id"]))
        strata: dict[int, list] = {}
        for l in group:
            strata.setdefault(l["relevance"], []).append(l)
        quota = {r: round(10 * len(v) / len(group)) for r, v in strata.items()}
        while sum(quota.values()) > 10:
            quota[max(quota, key=quota.get)] -= 1
        while sum(quota.values()) < 10:
            quota[max(strata, key=lambda r: len(strata[r]) - quota[r])] += 1
        for r, items in strata.items():
            picks = set(id(x) for x in rng.sample(items, min(quota[r], len(items))))
            for x in items:
                x["split"] = "holdout" if id(x) in picks else "tune"
    (LAB / "labels.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    from collections import Counter
    print(Counter((l["brief_id"], l["split"]) for l in labels))


if __name__ == "__main__":
    {"show": lambda: show(sys.argv[2]), "compile": compile_labels}[sys.argv[1]]()
