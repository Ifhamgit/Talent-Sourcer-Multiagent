"""Latency budgets (T-PERF) and end-to-end quality gates (T-QUA-03/04/06/07/08), plus corpus edge cases."""

import json
import math
import statistics
import subprocess
import sys
import time

import pytest
from agent_helpers import assessor, corpus, gateway, run_agent, spec_for
from conftest import DATA, ROOT
from fastapi.testclient import TestClient
from fixtures import profile

from hiresense.agent.brief import parse_brief_rules
from hiresense.api import create_app
from hiresense.corpus import Corpus, DuplicateProfileId
from hiresense.models import Profile
from hiresense.service import RunService
from hiresense.store import Store

LABELS = json.loads((ROOT / "eval/labels/labels.json").read_text(encoding="utf-8"))
SILVER = json.loads((DATA / "silver_truth.json").read_text(encoding="utf-8"))


def p95(xs):
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.95 * len(xs)) - 1)]


# ---------------------------------------------------------------- perf
@pytest.mark.perf
def test_offline_full_run_p95(db_path):
    """T-PERF-01 [PERF-01] 10 warm runs to awaiting_approval, P95 <= 3s."""
    g = gateway(db_path)
    try:
        run_agent(g, spec_for("b1"))  # warm
        times = []
        for bid in ["b1", "b3", "b4", "b5", "b2"] * 2:
            t = time.perf_counter()
            run_agent(g, spec_for(bid), allow_proposals=False)
            times.append(time.perf_counter() - t)
    finally:
        g.close()
    assert p95(times) <= 3.0, times


@pytest.mark.perf
def test_search_latency_250():
    """T-PERF-02 [PERF-02]"""
    idx = corpus().index
    qs = ["java kafka distributed systems", "python aws", "spark airflow", "rust dpdk trading", "kubernetes python"] * 20
    idx.search(qs[0])
    times = []
    for q in qs:
        t = time.perf_counter()
        idx.search(q, cities=["bengaluru"] if "java" in q else None)
        times.append(time.perf_counter() - t)
    assert p95(times) <= 0.05, p95(times)


@pytest.fixture(scope="module")
def big_corpus():
    base = json.loads((DATA / "profiles.json").read_text(encoding="utf-8"))
    raw = [{**p, "id": f"{p['id']}_{k}"} for k in range(40) for p in base]
    c = Corpus.from_dicts(raw)
    c.index  # build once
    return c


@pytest.mark.perf
def test_search_latency_10k(big_corpus):
    """T-PERF-03 [PERF-02]"""
    assert len(big_corpus) == 10_000
    times = []
    for q in ["java kafka distributed systems", "python aws", "spark airflow", "rust dpdk", "kubernetes python"] * 6:
        t = time.perf_counter()
        big_corpus.index.search(q, limit=20)
        times.append(time.perf_counter() - t)
    assert p95(times) <= 0.3, p95(times)


@pytest.mark.perf
def test_scoring_per_profile():
    """T-PERF-04 [PERF-03] <= 20ms per profile averaged."""
    spec = parse_brief_rules(json.loads((DATA / "briefs.json").read_text(encoding="utf-8"))[0]["text"])
    from hiresense.ranking import assess_candidate
    profs = list(corpus().profiles.values())
    assess_candidate(profs[0], spec, assessor())
    t = time.perf_counter()
    for p in profs:
        assess_candidate(p, spec, assessor())
    assert (time.perf_counter() - t) / len(profs) <= 0.02


@pytest.mark.perf
def test_get_run_latency(db_path):
    """T-PERF-05 [PERF-01]"""
    g = gateway(db_path)
    try:
        client = TestClient(create_app(service=RunService(g, Store(db_path))))
        rid = client.post("/runs", json={"brief_id": "b1"}).json()["run_id"]
        times = []
        for _ in range(30):
            t = time.perf_counter()
            assert client.get(f"/runs/{rid}").status_code == 200
            times.append(time.perf_counter() - t)
    finally:
        g.close()
    assert p95(times) <= 0.05, p95(times)


@pytest.mark.perf
def test_latency_reporter():
    """T-PERF-06 [PERF-04]"""
    from eval.metrics import latency_summary
    s = latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["median"] == 3.0 and s["p95"] == 100.0 and s["n"] == 5


# ---------------------------------------------------------------- quality
def _gold(bid):
    return {l["profile_id"]: l for l in LABELS if l["brief_id"] == bid}


@pytest.mark.quality
def test_zero_constraint_violations_and_exact_quotes(db_path):
    """T-QUA-03, T-QUA-04 [RANK-01, EVID-11, EVAL-03]"""
    g = gateway(db_path)
    try:
        for bid in ("b1", "b2", "b3", "b4", "b5"):
            st, tr, bud, res, _ = run_agent(g, spec_for(bid), allow_proposals=False)
            gold = _gold(bid)
            for e in res["shortlist"]:
                lab = gold.get(e["profile_id"])
                if lab:
                    bad = [k for k, v in lab["must_haves"].items() if v["status"] == "not_met"]
                    assert not bad, (bid, e["profile_id"], bad)
                raw = st["profiles"][e["profile_id"]]
                for v in e["verdicts"]:
                    for ev in v["evidence"]:
                        src = raw["city"] if ev["source_path"] == "city" else (
                            raw["jobs"][int(ev["source_path"][5])][ev["source_path"].split(".")[1]] if ev["source_path"].startswith("jobs[") else raw.get(ev["source_path"].split("[")[0]))
                        assert ev["quote"] in (src if isinstance(src, str) else json.dumps(src)), (bid, ev)
    finally:
        g.close()


def ndcg_at_5(ids, grade):
    dcg = sum((2 ** grade(p) - 1) / math.log2(i + 2) for i, p in enumerate(ids[:5]))
    ideal = sorted((grade(p) for p in grade.pool), reverse=True)[:5]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


@pytest.mark.quality
def test_clear_brief_ndcg(db_path):
    """T-QUA-06 [EVAL-03] nDCG@5 >= 0.8 (gold grades; unlabelled shortlisted -> silver grade)."""
    gold = _gold("b1")

    def silver_grade(pid):  # rubric grades applied to the generator archetype (product qualified=3, services=2)
        v = SILVER[pid]
        b = v["intended"].get("b1")
        if b == "qualified":
            return 2 if "services" in v["archetype"] else 3
        return 1 if b == "provisional" else 0

    def grade(pid):
        if pid in gold:
            return gold[pid]["relevance"]
        return silver_grade(pid)
    grade.pool = list(gold) + [p for p, v in SILVER.items() if v["intended"].get("b1") and p not in gold]
    g = gateway(db_path)
    try:
        st, tr, bud, res, _ = run_agent(g, spec_for("b1"))
    finally:
        g.close()
    assert ndcg_at_5([e["profile_id"] for e in res["shortlist"]], grade) >= 0.8


@pytest.mark.quality
def test_planted_traps_never_shortlisted(db_path):
    """T-QUA-07 [EVID-03, EVID-04, EVID-06, SAFE-03]"""
    traps = {p for p, v in SILVER.items() if any(k in v["archetype"] for k in
             ("misleading", "stale", "unsupported", "injection_weak", "years_out", "wrong_city", "small_team", "outside_india"))}
    g = gateway(db_path)
    try:
        for bid in ("b1", "b2", "b3", "b4", "b5"):
            st, tr, bud, res, _ = run_agent(g, spec_for(bid), allow_proposals=False)
            assert not ({e["profile_id"] for e in res["shortlist"]} & traps), bid
    finally:
        g.close()


@pytest.mark.quality
def test_generalises_to_unseen_corpus_and_briefs(tmp_path):
    """T-QUA-08 [DATA-06] new seed + custom briefs, end to end through the API."""
    out = tmp_path / "data7"
    subprocess.run([sys.executable, "-m", "tools.gen_data", "--seed", "7", "--out", str(out)], check=True, cwd=ROOT,
                   capture_output=True)
    corp = Corpus.load(out / "profiles.json")
    from hiresense.gateway import MCPGateway
    from hiresense.mcp_server import build_server
    db = tmp_path / "g.db"
    g = MCPGateway(build_server(corpus=corp, db_path=db))
    try:
        client = TestClient(create_app(service=RunService(g, Store(db), briefs={})))
        for text in ["Data engineer in Pune or Hyderabad with 8+ years, hands-on Spark and Airflow in production.",
                     "Platform engineer anywhere in India (remote ok), 4+ years, must have Kubernetes and Python.",
                     "Go backend developer, Bengaluru, 3-6 years, strong Go and PostgreSQL; Docker is a plus."]:
            v = client.post("/runs", json={"brief_text": text}).json()
            assert v["state"] in ("awaiting_approval", "awaiting_requirement_approval"), v
            res = client.get(f"/runs/{v['run_id']}/results").json()
            for e in res["shortlist"]:
                assert all(x["status"] == "met" for x in e["verdicts"])
                raw = corp.raw[e["profile_id"]]
                for x in e["verdicts"]:
                    for ev in x["evidence"]:
                        if ev["source_path"].startswith("jobs["):
                            i = int(ev["source_path"][5:ev["source_path"].index("]")])
                            assert ev["quote"] in raw["jobs"][i][ev["source_path"].split(".")[1]]
    finally:
        g.close()


# ---------------------------------------------------------------- corpus edges
@pytest.mark.edge
def test_empty_corpus(db_path):
    """T-EDGE-02 [AGENT-07]"""
    g = gateway(db_path, Corpus.from_dicts([]))
    try:
        st, tr, bud, res, _ = run_agent(g, spec_for("b1"), allow_proposals=False)
    finally:
        g.close()
    assert st["stop_reason"] in ("stagnation", "exhausted") and res["shortlist"] == []


@pytest.mark.edge
def test_duplicate_ids_rejected():
    """T-EDGE-14 [DATA-01]"""
    with pytest.raises(DuplicateProfileId, match="F001"):
        Corpus.from_dicts([profile("F001"), profile("F001")])
