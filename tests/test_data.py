"""Dataset validity (S1): DATA-01..07."""

import ast
import json
import re
import subprocess
import sys
from collections import Counter

import pytest
from conftest import DATA, ROOT

from hiresense.models import Profile

pytestmark = pytest.mark.data

MESSY = {
    "missing_fields", "contradictory_dates", "inconsistent_terms", "unsupported_claims",
    "ambiguous_titles", "stale_experience", "misleading_descriptions", "adjacent_skills", "prompt_injection",
}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_profiles_count_unique_ids_and_schema():
    """T-DATA-01 [DATA-01]"""
    raw = load("profiles.json")
    assert isinstance(raw, list) and 200 <= len(raw) <= 300
    ids = [p["id"] for p in raw]
    assert len(ids) == len(set(ids))
    for p in raw:
        Profile.model_validate(p)


def test_five_briefs_of_five_kinds():
    """T-DATA-02 [DATA-02]"""
    briefs = load("briefs.json")
    meta = load("brief_meta.json")
    assert len(briefs) == 5 and all(set(b) == {"id", "text"} for b in briefs)
    assert sorted(meta[b["id"]]["kind"] for b in briefs) == sorted(
        ["clear", "vague", "complex", "hard_to_fill", "transferable"]
    )


def test_dates_are_yyyy_mm_or_planted_invalid():
    """T-DATA-03 [DATA-03]"""
    manifest = load("messy_manifest.json")
    planted = {m["profile_id"] for m in manifest if m["category"] == "contradictory_dates"}
    pat = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
    for p in load("profiles.json"):
        for j in p.get("jobs") or []:
            for key in ("start", "end"):
                v = j.get(key)
                if v is None:
                    continue
                assert pat.match(v) or p["id"] in planted, (p["id"], key, v)


def test_every_messy_category_planted_at_least_three_times():
    """T-DATA-04 [DATA-04]"""
    manifest = load("messy_manifest.json")
    ids = {p["id"] for p in load("profiles.json")}
    counts = Counter(m["category"] for m in manifest)
    assert set(counts) == MESSY
    assert all(c >= 3 for c in counts.values()), counts
    assert all(m["profile_id"] in ids for m in manifest)


def test_qualified_counts_per_brief_from_silver_truth():
    """T-DATA-05 [DATA-05]"""
    silver = load("silver_truth.json")
    meta = load("brief_meta.json")
    for brief_id, info in meta.items():
        buckets = Counter(v["intended"].get(brief_id, "excluded") for v in silver.values())
        if info["kind"] == "hard_to_fill":
            assert 1 <= buckets["qualified"] <= 3
            adjacent = sum(1 for v in silver.values() if brief_id in v.get("adjacent_for", []))
            assert adjacent >= 5
        else:
            assert buckets["qualified"] >= 5, (brief_id, buckets)


def test_generator_is_deterministic(tmp_path):
    """T-DATA-06 [A-04]"""
    for out in ("a", "b"):
        subprocess.run(
            [sys.executable, "-m", "tools.gen_data", "--seed", "42", "--out", str(tmp_path / out)],
            check=True, cwd=ROOT, capture_output=True,
        )
    for name in ("profiles.json", "briefs.json", "messy_manifest.json", "silver_truth.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    committed = (DATA / "profiles.json").read_bytes()
    assert committed == (tmp_path / "a" / "profiles.json").read_bytes(), "committed data must match seed 42"


def test_no_runtime_module_reads_silver_truth():
    """T-DATA-07 [DATA-07]"""
    for path in (ROOT / "hiresense").rglob("*.py"):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        assert not any("silver_truth" in s or "messy_manifest" in s for s in strings), path
