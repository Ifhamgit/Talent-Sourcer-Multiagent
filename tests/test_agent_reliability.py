"""Agent reliability under faults (S4): T-REL-06..10, T-REL-12, T-SEC-04, T-SEC-12."""

import json
import sys

import pytest
from agent_helpers import gateway, run_agent, spec_for
from mcp import StdioServerParameters

from hiresense.agent.planner import LLMPlanner, ScriptedPlanner
from hiresense.config import Budgets
from hiresense.gateway import FlakyGateway, MCPGateway, ToolError
from hiresense.llm.client import LLMClient, ScriptedTransport
from hiresense.trace import Tracer

pytestmark = pytest.mark.reliability


def test_transient_read_failure_is_retried(db_path):
    """T-REL-06 [REL-03]"""
    g = FlakyGateway(gateway(db_path), {"read_profile": {"*": 1}})
    try:
        st, tr, *_ = run_agent(g, spec_for("b1"))
    finally:
        g.close()
    assert not st["unassessable"] and st["stop_reason"] == "enough_qualified"
    assert any(e["type"] == "tool_call" and e.get("status") == "error" for e in tr.events)


def test_permanent_read_failure_skips_profile(db_path):
    """T-REL-07 [REL-03]"""
    bad = ["P038", "P093"]
    g = FlakyGateway(gateway(db_path), {"read_profile": {b: "always" for b in bad}})
    try:
        st, tr, bud, res, _ = run_agent(g, spec_for("b1"))
    finally:
        g.close()
    assert set(bad) <= set(st["unassessable"])
    assert res["shortlist"] and not ({x["profile_id"] for x in res["shortlist"]} & set(bad))


def test_search_failure_falls_back_to_other_mode(db_path):
    """T-REL-08 [REL-03]"""
    g = FlakyGateway(gateway(db_path), {"search_profiles": {"lexical": "always"}})
    try:
        st, tr, bud, res, _ = run_agent(g, spec_for("b1"))
    finally:
        g.close()
    assert any(e["type"] == "fallback" and e["name"] == "search_mode" for e in tr.events)
    assert res["shortlist"]


def test_dead_mcp_server_fails_cleanly(tmp_path):
    """T-REL-09 [REL-03]"""
    params = StdioServerParameters(command=sys.executable, args=["-c", "import sys; sys.exit(3)"])
    with pytest.raises(ToolError) as e:
        MCPGateway(params, timeout=20)
    assert e.value.code == "transport_error"


def test_budget_exhaustion_through_llm_path(db_path):
    """T-REL-10 [AGENT-08] the LLM client and agent share the run budget"""
    from hiresense.agent.loop import SearchAgent, initial_state
    from hiresense.budget import Budget
    from agent_helpers import assessor
    from hiresense.ranking import build_results

    def reply(messages):
        allowed = json.loads(messages[-1]["content"])["allowed_actions"]
        return json.dumps({"action": next(a for a in allowed if a != "stop"), "reason": "go"})

    g = gateway(db_path)
    try:
        tr = Tracer("bb")
        bud = Budget(Budgets(max_llm_calls=1))
        llm = LLMClient(ScriptedTransport(reply), tracer=tr, budget=bud)
        spec = spec_for("b4")
        st = SearchAgent(g, assessor(), tr, bud, planner=LLMPlanner(llm, tracer=tr), retry_sleep=0).run(spec, initial_state(spec))
    finally:
        g.close()
    assert st["stop_reason"] == "budget" and "budget_exhausted" in st["flags"]
    res = build_results(st["assessments"])
    assert all(e["bucket"] == "qualified" for e in res["shortlist"])  # partial, still zero violations


def test_planner_invalid_actions_fall_back_to_policy(db_path):
    """T-REL-12 [AGENT-03]"""
    tr = Tracer("x")
    llm = LLMClient(ScriptedTransport(lambda m: json.dumps({"action": "delete_everything", "reason": "!"})), tracer=tr)
    g = gateway(db_path)
    try:
        st, *_ = run_agent(g, spec_for("b4"), planner=LLMPlanner(llm, tracer=tr))
    finally:
        g.close()
    assert any(d["chooser"] == "fallback" for d in st["decisions"])
    assert any(e["name"] == "plan_invalid_action" for e in tr.events)


@pytest.mark.security
def test_planner_cannot_save_or_approve(db_path):
    """T-SEC-04 [HC-03]"""
    from hiresense.agent.planner import TRANSFORMS, allowed_actions
    every = set(TRANSFORMS) | {"continue_paging", "propose_requirement_change", "stop"}
    assert not any(w in a for a in every for w in ("save", "approve"))
    g = gateway(db_path)
    try:
        st, tr, *_ = run_agent(g, spec_for("b1"), planner=ScriptedPlanner(["save_shortlist", "approve"]))
    finally:
        g.close()
    assert not any(e["type"] == "tool_call" and e["name"] == "save_shortlist" for e in tr.events)
    assert any(e["name"] == "invalid_action" for e in tr.events)


@pytest.mark.security
def test_hallucinated_unit_ids_rejected():
    """T-SEC-12 [EVID-11]"""
    from agent_helpers import assessor
    from fixtures import job, profile
    from hiresense.agent.judge import resolve_gray
    from hiresense.models import Profile, Requirement, Verdict, EvidenceRef

    p = Profile.model_validate(profile(jobs=[job("Some exposure to Kafka streaming in the payments team.")]))
    units = assessor().units(p)
    u = [x for x in units if "Kafka" in x.text and x.context_type == "job_description"][0]
    req = Requirement(id="kafka", kind="must", type="skill", text="Kafka", terms=["kafka"])
    v = Verdict(req_id="kafka", requirement="Kafka", status="unknown", reason_code="weak_evidence",
                evidence=[EvidenceRef(unit_id=u.unit_id, source_path=u.source_path, quote=u.text)])
    tr = Tracer("h")
    llm = LLMClient(ScriptedTransport([json.dumps({"items": [{"item_id": "i0", "status": "met", "unit_ids": ["F001:999"]}]})]), tracer=tr)
    out = resolve_gray(llm, tr, [(p.id, req, v, units)])
    assert out == {}
    assert any(e["name"] == "hallucinated_evidence" for e in tr.events)
