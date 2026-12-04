"""LLM client reliability (S4): REL-01..05, AGENT-08 budgets, A-12 cost, REL-04 rate limit."""

import json

import pytest
from pydantic import BaseModel

from hiresense.budget import Budget, BudgetExceeded
from hiresense.config import Budgets
from hiresense.llm.client import LLMClient, LLMError, RateLimited, RateLimiter, ScriptedTransport, TransportTimeout
from hiresense.trace import Tracer


class Out(BaseModel):
    action: str
    n: int


def client(script, **kw):
    tr = Tracer("run_t")
    sleeps = []
    c = LLMClient(ScriptedTransport(script), tracer=tr, sleep=sleeps.append, **kw)
    return c, tr, sleeps


@pytest.mark.reliability
def test_non_json_then_repair_succeeds():
    """T-REL-01 [REL-01]"""
    c, tr, _ = client(["Sure! here you go", '{"action": "stop", "n": 1}'])
    out = c.json_call("plan", "sys", "user", Out)
    assert out.action == "stop"
    assert [e["name"] for e in tr.events if e["type"] == "llm_call"] == ["plan", "plan:repair"]


@pytest.mark.reliability
def test_two_invalid_outputs_raise_malformed():
    """T-REL-02 [REL-01]"""
    c, _, _ = client(["nope", "nope again"])
    with pytest.raises(LLMError) as e:
        c.json_call("plan", "sys", "user", Out)
    assert e.value.kind == "malformed"


@pytest.mark.reliability
def test_wrong_schema_is_repaired():
    """T-REL-03 [REL-01]"""
    c, _, _ = client(['{"action": "stop"}', '```json\n{"action": "stop", "n": 2}\n```'])
    assert c.json_call("plan", "sys", "user", Out).n == 2


@pytest.mark.reliability
def test_rate_limited_honours_retry_after():
    """T-REL-04 [REL-02]"""
    c, tr, sleeps = client([RateLimited(retry_after=1.5), '{"action": "a", "n": 1}'])
    assert c.json_call("plan", "s", "u", Out).n == 1
    assert 1.5 in sleeps
    assert any(e["type"] == "guard" and e["name"] == "rate_limited" for e in tr.events)


@pytest.mark.reliability
def test_timeouts_exhaust_then_transport_error():
    """T-REL-05 [REL-02]"""
    c, _, _ = client([TransportTimeout(), TransportTimeout(), TransportTimeout()])
    with pytest.raises(LLMError) as e:
        c.json_call("plan", "s", "u", Out)
    assert e.value.kind == "transport"


@pytest.mark.reliability
@pytest.mark.observability
def test_reasoning_field_is_discarded():
    """T-REL-11 [REL-05, OBS-02]"""
    t = ScriptedTransport([{"text": '{"action": "a", "n": 1}', "reasoning": "SECRET CHAIN OF THOUGHT",
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}])
    tr = Tracer("r")
    LLMClient(t, tracer=tr).json_call("plan", "s", "u", Out)
    assert "SECRET" not in json.dumps(tr.events)


@pytest.mark.unit
def test_budget_guard_limits():
    """T-UNIT-17 [AGENT-08]"""
    b = Budget(Budgets(max_steps=2, max_llm_calls=1, max_tokens=100, max_cost_usd=1.0, max_wall_s=100))
    b.add_step()
    b.add_step()
    with pytest.raises(BudgetExceeded) as e:
        b.check_step()
    assert e.value.kind == "steps"
    b.add_llm(60, 30, 0.0)
    with pytest.raises(BudgetExceeded) as e:
        b.check_llm()
    assert e.value.kind == "llm_calls"
    b2 = Budget(Budgets(max_tokens=100))
    b2.add_llm(80, 30, 0.0)
    with pytest.raises(BudgetExceeded):
        b2.check_llm()


@pytest.mark.unit
def test_cost_from_price_table():
    """T-UNIT-18 [A-12]"""
    c, tr, _ = client([{"text": '{"action": "a", "n": 1}', "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}}])
    c.json_call("plan", "s", "u", Out, role="primary")
    ev = [e for e in tr.events if e["type"] == "llm_call"][0]
    assert ev["cost_usd"] == pytest.approx(0.75)  # gpt-oss-120b: 0.15 in + 0.60 out per 1M
    assert ev["tokens_in"] == 1_000_000 and ev["model"]


@pytest.mark.unit
def test_rate_limiter_delays_over_tpm():
    """T-UNIT-24 [REL-04]"""
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    rl = RateLimiter(tpm=1000, rpm=100, clock=lambda: now[0], sleep=sleep)
    rl.acquire(600)
    rl.acquire(600)  # would exceed 1000/min -> waits
    assert slept and sum(slept) > 0


@pytest.mark.reliability
def test_budget_exceeded_blocks_llm_call():
    """[AGENT-08]"""
    b = Budget(Budgets(max_llm_calls=0))
    c, _, _ = client(['{"action": "a", "n": 1}'], budget=b)
    with pytest.raises(BudgetExceeded):
        c.json_call("plan", "s", "u", Out)


@pytest.mark.reliability
def test_misconfigured_provider_fails_fast_without_retries():
    """[REL-02, CFG-01] An evaluator's wrong key/model (401/404) must not crash a run or burn retries."""
    from hiresense.llm.client import TransportFatal
    c, tr, sleeps = client([TransportFatal("401: invalid api key")])
    with pytest.raises(LLMError):
        c.json_call("plan", "s", "u", Out)
    assert sleeps == [] and any(e["name"] == "plan:fatal" for e in tr.events)


@pytest.mark.reliability
def test_unexpected_planner_error_falls_back(db_path):
    """[AGENT-03] Any planner exception -> policy decides; the run completes."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from agent_helpers import gateway, run_agent, spec_for
    from hiresense.agent.planner import LLMPlanner

    class Boom:
        def json_call(self, *a, **k):
            raise RuntimeError("provider exploded")

    g = gateway(db_path)
    try:
        st, tr, *_ = run_agent(g, spec_for("b4"), planner=LLMPlanner(Boom(), tracer=Tracer("x")), allow_proposals=False)
    finally:
        g.close()
    assert st["stop_reason"] and all(d["chooser"] in ("fallback", "code", "policy") for d in st["decisions"])
