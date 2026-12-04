"""Agentic behaviour (S4): adaptation, stopping, budgets, MCP-only access. T-AGT-01..12, T-HAP-06 (agent level)."""

import ast
import json

import pytest
from agent_helpers import corpus, gateway, run_agent, spec_for
from conftest import ROOT
from fixtures import job, profile

from hiresense.agent.planner import Decision, PolicyPlanner, ScriptedPlanner
from hiresense.config import Budgets
from hiresense.corpus import Corpus
from hiresense.gateway import FlakyGateway
from hiresense.llm.client import LLMClient, ScriptedTransport
from hiresense.trace import Tracer

pytestmark = pytest.mark.agentic


@pytest.fixture
def gw(db_path):
    g = gateway(db_path)
    yield g
    g.close()


def test_different_observations_different_actions(gw):
    """T-AGT-01 [AGENT-01]"""
    st1, *_ = run_agent(gw, spec_for("b1"))
    st4, *_ = run_agent(gw, spec_for("b4"))
    a1 = [d["action"] for d in st1["decisions"]]
    a4 = [d["action"] for d in st4["decisions"]]
    assert a1 != a4
    assert st1["stop_reason"] == "enough_qualified" and not st1["strategy_history"]
    assert len(st4["strategy_history"]) >= 2


def _obs(signals, stagnant=0, enough=False):
    return {"signals": [{"name": s, "req": "rust"} for s in signals], "stagnant": stagnant, "enough_qualified": enough}


def test_low_results_leads_to_synonym_broadening():
    """T-AGT-02 [AGENT-04, AGENT-05]"""
    d = PolicyPlanner().choose(_obs(["LOW_RESULTS", "EXHAUSTED_RESULTS"]),
                               ["broaden_synonyms", "relax_search_filters", "switch_mode_hybrid", "stop"])
    assert d.action == "broaden_synonyms"


def test_bottleneck_leads_to_reorder():
    """T-AGT-03 [AGENT-05]"""
    d = PolicyPlanner().choose(_obs(["BOTTLENECK", "EXHAUSTED_RESULTS"]),
                               ["broaden_synonyms", "reorder_by_bottleneck", "stop"])
    assert d.action == "reorder_by_bottleneck"


def test_stagnation_stops(db_path):
    """T-AGT-04, T-EDGE-03 [AGENT-07]"""
    corp = Corpus.from_dicts([profile(f"Z{i}", skills=["Figma"], city="Kochi",
                                      jobs=[job("Designed onboarding flows in Figma for the consumer app.")]) for i in range(5)])
    g = gateway(db_path, corp)
    try:
        st, tr, bud, res, _ = run_agent(g, spec_for("b1"), allow_proposals=False)
    finally:
        g.close()
    assert st["stop_reason"] in ("stagnation", "exhausted")
    assert bud.steps <= 8 and not res["shortlist"]


def test_enough_qualified_stops_early(gw):
    """T-AGT-05 [AGENT-07]"""
    st, tr, bud, res, _ = run_agent(gw, spec_for("b1"))
    assert st["stop_reason"] == "enough_qualified" and bud.steps < Budgets().max_steps
    assert len(res["shortlist"]) == 5


def test_premature_stop_rejected(gw):
    """T-AGT-06 [AGENT-07]"""
    planner = ScriptedPlanner([Decision("stop", {"reason": "enough_qualified"}, "I think we are done", "llm")])
    st, tr, *_ = run_agent(gw, spec_for("b4"), planner=planner)
    assert any(e["type"] == "guard" and e["name"] == "premature_stop" for e in tr.events)
    assert st["stop_reason"] != "enough_qualified"


def test_step_limit(gw):
    """T-AGT-07 [AGENT-08]"""
    st, tr, bud, res, _ = run_agent(gw, spec_for("b4"), budgets=Budgets(max_steps=1))
    assert st["stop_reason"] == "budget" and "budget_exhausted" in st["flags"] and bud.steps == 1


def test_strategy_changes_capped(gw):
    """T-AGT-08 [AGENT-07]"""
    planner = ScriptedPlanner(["broaden_synonyms", "relax_search_filters", "switch_mode_hybrid", "reorder_by_bottleneck",
                               "narrow_filters", "broaden_synonyms"])
    st, *_ = run_agent(gw, spec_for("b4"), planner=planner, allow_proposals=False)
    assert len(st["strategy_history"]) <= 4


def test_observation_is_compact_and_has_no_profile_text(gw):
    """T-AGT-09 [AGENT-09]"""
    seen = []

    class Spy(PolicyPlanner):
        def choose(self, obs, allowed):
            seen.append(json.dumps(obs))
            return super().choose(obs, allowed)

    st, *_ = run_agent(gw, spec_for("b4"), planner=Spy())
    assert seen
    sentences = [j["description"] for p in st["profiles"].values() for j in p.get("jobs", []) if j.get("description")]
    for o in seen:
        assert len(o) / 4 <= 1500
        assert not any(s[:40] in o for s in sentences)


def test_llm_planner_called_only_at_decision_points(gw):
    """T-AGT-10 [AGENT-02]"""
    def reply(messages):
        allowed = json.loads(messages[-1]["content"])["allowed_actions"]
        pick = next((a for a in allowed if a not in ("stop", "propose_requirement_change")), "stop")
        return json.dumps({"action": pick, "reason": "scripted live planner", "stop_reason": "exhausted"})

    tr = Tracer("live")
    llm = LLMClient(ScriptedTransport(reply), tracer=tr)
    from hiresense.agent.planner import LLMPlanner
    st, tr2, bud, *_ = run_agent(gw, spec_for("b4"), planner=LLMPlanner(llm, tracer=tr), allow_proposals=False)
    plan_calls = [e for e in tr.events if e["type"] == "llm_call" and e["name"].startswith("plan")]
    assert 0 < len(plan_calls) <= bud.steps
    assert any(d["chooser"] == "llm" for d in st["decisions"])


def test_gray_zone_judge_only_for_gray_items_and_batched(gw, monkeypatch):
    """T-AGT-11 [AI-06]"""
    from agent_helpers import assessor
    a = assessor()
    old_tau = a.scorer.tau_met
    monkeypatch.setattr(a.scorer, "tau_met", 0.999999)  # push genuine units into the gray zone
    sent = []

    def reply(messages):
        payload = json.loads(messages[-1]["content"])
        if "items" in payload and payload["items"] and "units" in payload["items"][0]:
            sent.append(payload)
            return json.dumps({"items": [{"item_id": it["item_id"], "status": "met",
                                          "unit_ids": [it["units"][0]["unit_id"]], "reason": "ok"} for it in payload["items"]]})
        if "items" in payload:
            return json.dumps({"items": [{"item_id": it["item_id"], "genuine": True} for it in payload["items"]]})
        allowed = payload["allowed_actions"]
        return json.dumps({"action": "stop" if "stop" in allowed else allowed[0], "reason": "x", "stop_reason": "exhausted"})

    tr = Tracer("j")
    llm = LLMClient(ScriptedTransport(reply), tracer=tr)
    st, _, bud, res, _ = run_agent(gw, spec_for("b1"), llm=llm)
    assert old_tau < 0.999999
    judge_calls = [e for e in tr.events if e["type"] == "llm_call" and e["name"].startswith("judge_gray")]
    assert judge_calls and len(judge_calls) <= bud.steps  # one batch per step, not per candidate
    for p in sent:
        assert all(u["unit_id"].split(":")[0] in st["profiles"] for it in p["items"] for u in it["units"])


def test_tools_only_through_gateway(db_path):
    """T-AGT-12 [MCP-02]"""
    for path in (ROOT / "hiresense" / "agent").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not any(m.endswith("corpus") or m.endswith("store") for m in mods), path
    g = FlakyGateway(gateway(db_path), {"read_profile": {"*": "always"}})
    try:
        st, *_ = run_agent(g, spec_for("b1"), allow_proposals=False)
    finally:
        g.close()
    assert not st["assessments"] and st["unassessable"]


@pytest.mark.happy
def test_hard_to_fill_adapts_then_proposes(gw):
    """T-HAP-06 [AGENT-05, AGENT-06, AGENT-07]"""
    spec = spec_for("b4")
    st, tr, bud, res, _ = run_agent(gw, spec)
    assert len(st["strategy_history"]) >= 2
    assert all(c["trigger"] for c in st["strategy_history"])
    assert sum(1 for e in tr.events if e["type"] == "strategy_change") == len(st["strategy_history"])
    assert st["pause"] == "awaiting_requirement_approval"
    p = st["pending_proposal"]
    assert p["req_id"] == "rust" and "cpp" in p["change"]["add_terms"]
    assert spec.get("rust").terms == ["rust"]  # unchanged until a human approves (AGENT-06)


def test_no_strategy_change_or_proposal_without_shortage(gw):
    """[AGENT-03, AGENT-06] Live regression (LOOP_LOG #9): with >= 5 confident qualified, the LLM planner tried to
    broaden and then relax a must-have. Code now only allows reviewing pages or stopping."""
    from hiresense.agent.planner import allowed_actions
    st0 = {"strategy_history": [], "strategy": {"mode": "lexical", "city_filter": True}, "stagnant": 0,
           "transforms_tried": [], "assessments": {}, "proposals_made": 0}
    assert allowed_actions(st0, spec_for("b1"), [], False, True, shortage=False) == ["continue_paging"]
    assert allowed_actions(st0, spec_for("b1"), [], False, False, shortage=False) == ["stop"]
    st, tr, *_ = run_agent(gw, spec_for("b1"), planner=ScriptedPlanner(["broaden_synonyms", "propose_requirement_change"]))
    assert not st["strategy_history"] and not st["pending_proposal"]
