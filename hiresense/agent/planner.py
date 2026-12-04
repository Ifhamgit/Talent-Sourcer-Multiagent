"""Signals, allowed actions and planners (AGENT-01..07).

The code decides WHAT is allowed (preconditions, budgets, stop rules); a planner decides WHICH allowed action to
take. Offline / fallback: a deterministic policy. Live: the LLM chooses from the allowed list given a compact
observation (no profile text, AGENT-09); invalid choices are repaired once, then the policy decides.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from .. import normalize as N

TRANSFORMS = ["broaden_synonyms", "reorder_by_bottleneck", "relax_search_filters", "switch_mode_hybrid", "narrow_filters"]
MAX_STRATEGY_CHANGES = 4
VALID_STOPS = {"enough_qualified", "stagnation", "exhausted"}


@dataclass
class Decision:
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    chooser: str = "policy"


# ---------------------------------------------------------------- signals (AGENT-04)
def detect_signals(state: dict, last: dict, musts: list) -> list[dict]:
    sig = []
    if last.get("new", 0) < 5:
        sig.append({"name": "LOW_RESULTS", "detail": f"{last.get('new', 0)} new"})
    if last.get("total", 0) > 50:
        sig.append({"name": "TOO_MANY", "detail": f"{last['total']} matches"})
    if last.get("new", 0) == 0:
        sig.append({"name": "STAGNATION", "detail": f"{state['stagnant']} in a row"})
    if last.get("offset", 0) + last.get("returned", 0) >= last.get("total", 0):
        sig.append({"name": "EXHAUSTED_RESULTS", "detail": "no more pages for this strategy"})
    assessed = [a for a in state["assessments"].values()]
    qual = sum(1 for a in assessed if a["bucket"] == "qualified")
    if len(assessed) >= 10 and qual / len(assessed) < 0.2:
        sig.append({"name": "LOW_YIELD", "detail": f"{qual}/{len(assessed)} qualified"})
    b = bottleneck(state, musts)
    if b:
        sig.append({"name": "BOTTLENECK", "req": b[0], "detail": f"{b[0]} blocks {b[1]:.0%} of non-qualified"})
    return sig


def bottleneck(state: dict, musts: list) -> tuple[str, float] | None:
    failing = [a for a in state["assessments"].values() if a["bucket"] in ("excluded", "provisional")
               and "rejected_by_recruiter" not in a["flags"]]
    if len(failing) < 3:
        return None
    counts: dict[str, int] = {}
    for a in failing:
        for v in a["verdicts"]:
            if v["status"] != "met":
                counts[v["req_id"]] = counts.get(v["req_id"], 0) + 1
    if not counts:
        return None
    rid, n = max(counts.items(), key=lambda x: (x[1], x[0]))
    share = n / len(failing)
    return (rid, share) if share >= 0.5 else None


def single_blockers(state: dict) -> dict[str, int]:
    """For each must-have: how many candidates fail ONLY that must-have (relaxing it would qualify them)."""
    out: dict[str, int] = {}
    for a in state["assessments"].values():
        if "rejected_by_recruiter" in a["flags"]:
            continue
        failing = [v["req_id"] for v in a["verdicts"] if v["status"] == "not_met"]
        if len(failing) == 1 and not any(v["status"] == "unknown" for v in a["verdicts"]):
            out[failing[0]] = out.get(failing[0], 0) + 1
    return out


def proposable(state: dict, spec, sig: list[dict]) -> dict | None:
    """The must-have whose relaxation would unblock the most otherwise-qualified candidates, if a meaningful
    relaxation exists (adjacent skills from the vocabulary, or remote within the country for location)."""
    if state.get("proposals_made"):
        return None
    for rid, n in sorted(single_blockers(state).items(), key=lambda x: (-x[1], x[0])):
        r = spec.get(rid)
        if r is None or r.kind != "must":
            continue
        if r.type == "skill":
            adj = [a for t in r.terms for a in N.adjacent(t) if a not in r.terms]
            if adj:
                return {"req_id": r.id, "add_terms": adj[:2], "from_terms": list(r.terms), "would_unblock": n}
        if r.type == "location" and not r.params.get("remote_country"):
            return {"req_id": r.id, "relax_location": True, "would_unblock": n}
    return None


def allowed_actions(state: dict, spec, sig: list[dict], enough: bool, more_pages: bool,
                    shortage: bool = True) -> list[str]:
    """What the planner MAY do. No shortage (>= 5 confident qualified) -> only review the remaining pages or stop:
    broadening or relaxing a must-have would spend budget (and a human's attention) for nothing."""
    names = {s["name"] for s in sig}
    if enough:
        return ["stop"]
    if not shortage:
        return ["continue_paging"] if more_pages else ["stop"]
    changes = len(state["strategy_history"])
    st = state["strategy"]
    if state["stagnant"] >= 2:
        return (["propose_requirement_change"] if proposable(state, spec, sig) else []) + ["stop"]
    acts = []
    if more_pages:
        acts.append("continue_paging")
    if changes < MAX_STRATEGY_CHANGES:
        tried = set(state["transforms_tried"])
        if "broaden_synonyms" not in tried:
            acts.append("broaden_synonyms")
        b = next((s for s in sig if s["name"] == "BOTTLENECK"), None)
        if b and spec.get(b["req"]) is not None and spec.get(b["req"]).type == "skill" and "reorder_by_bottleneck" not in tried:
            acts.append("reorder_by_bottleneck")
        if (st.get("city_filter") or st.get("years_filter")) and "relax_search_filters" not in tried:
            acts.append("relax_search_filters")
        if st.get("mode") == "lexical" and "switch_mode_hybrid" not in tried:
            acts.append("switch_mode_hybrid")
        if "TOO_MANY" in names and "narrow_filters" not in tried and not st.get("years_filter"):
            acts.append("narrow_filters")
    if proposable(state, spec, sig) and (changes >= 2 or not more_pages):
        acts.append("propose_requirement_change")
    acts.append("stop")
    return acts


def stop_reason_valid(reason: str, state: dict, enough: bool, allowed: list[str]) -> bool:
    if reason == "enough_qualified":
        return enough
    if reason == "stagnation":
        return state["stagnant"] >= 2
    if reason == "exhausted":
        return not any(a for a in allowed if a not in ("stop", "propose_requirement_change"))
    return False


# ---------------------------------------------------------------- planners
class PolicyPlanner:
    """Deterministic policy: page while results flow; on a signal, change strategy in a sensible order."""

    def choose(self, obs: dict, allowed: list[str]) -> Decision:
        sig = {s["name"]: s for s in obs["signals"]}
        if allowed == ["stop"]:
            return Decision("stop", {"reason": "enough_qualified" if obs["enough_qualified"] else "exhausted"},
                            "stop condition met", "policy")
        if obs["stagnant"] >= 2:
            if "propose_requirement_change" in allowed:
                return Decision("propose_requirement_change", {}, "stagnated; ask the recruiter before giving up")
            return Decision("stop", {"reason": "stagnation"}, "two searches in a row found nothing new")
        if "continue_paging" in allowed and not ({"LOW_YIELD"} & set(sig)):
            return Decision("continue_paging", {}, "more results available for the current strategy")
        order = []
        if "BOTTLENECK" in sig:
            order = ["reorder_by_bottleneck", "broaden_synonyms", "relax_search_filters", "switch_mode_hybrid"]
        else:
            order = ["broaden_synonyms", "relax_search_filters", "switch_mode_hybrid", "reorder_by_bottleneck"]
        if "TOO_MANY" in sig:
            order = ["narrow_filters"] + order
        for a in order:
            if a in allowed:
                why = {"broaden_synonyms": "too few qualified; add same-meaning synonyms",
                       "reorder_by_bottleneck": f"one must-have blocks most candidates ({sig.get('BOTTLENECK', {}).get('req')}); search it first",
                       "relax_search_filters": "move location/years from search filters to assessment (finds profiles with missing fields)",
                       "switch_mode_hybrid": "lexical search saturated; add semantic matches",
                       "narrow_filters": "too many matches; filter by minimum years at search time"}[a]
                return Decision(a, {}, why)
        if "continue_paging" in allowed:
            return Decision("continue_paging", {}, "keep paging the current strategy")
        if "propose_requirement_change" in allowed:
            return Decision("propose_requirement_change", {}, "strategies exhausted; propose relaxing the bottleneck must-have")
        return Decision("stop", {"reason": "exhausted"}, "all strategies tried")


class _PlannerOut(BaseModel):
    action: str
    reason: str = Field(default="", max_length=300)
    stop_reason: str | None = None


PLANNER_SYSTEM = """You are the planning component of a recruiting search agent. Choose the next action.
You get a compact observation (counts, signals, strategy, budget) and the list of allowed actions.
Return JSON {"action": <one of allowed>, "reason": <one short sentence>, "stop_reason": <enough_qualified|stagnation|exhausted, only if action is stop>}.
Guidance: if qualified_confident >= 5, only finish reviewing pages and stop; keep paging while new qualified candidates appear; on LOW_RESULTS/LOW_YIELD broaden with synonyms or
relax search-time filters; on BOTTLENECK search the blocking requirement first; propose a requirement change only
when strategies are exhausted; stop when enough qualified candidates exist or nothing new is being found.
Never invent actions. The observation contains no candidate text; do not ask for it."""


class LLMPlanner:
    def __init__(self, llm, fallback: PolicyPlanner | None = None, tracer=None):
        self.llm, self.fallback, self.tracer = llm, fallback or PolicyPlanner(), tracer

    def choose(self, obs: dict, allowed: list[str]) -> Decision:
        from ..budget import BudgetExceeded
        from ..llm.client import LLMError

        if len(allowed) == 1:
            d = self.fallback.choose(obs, allowed)
            d.chooser = "code"
            return d
        user = json.dumps({"observation": obs, "allowed_actions": allowed}, separators=(",", ":"))
        for attempt in range(2):
            try:
                out = self.llm.json_call("plan", PLANNER_SYSTEM, user, _PlannerOut, role="primary", max_tokens=500)
            except BudgetExceeded:
                raise
            except LLMError as e:
                if self.tracer:
                    self.tracer.event("fallback", "plan", chooser="fallback", error=e.kind, reason="planner LLM failed")
                break
            except Exception as e:  # noqa: BLE001 - never let an unexpected client error crash a run
                if self.tracer:
                    self.tracer.event("fallback", "plan", chooser="fallback", error=type(e).__name__,
                                      reason="unexpected planner error; policy decides")
                break
            if out.action in allowed:
                args = {"reason": out.stop_reason} if out.action == "stop" else {}
                return Decision(out.action, args, out.reason[:200], "llm")
            if self.tracer:
                self.tracer.event("guard", "plan_invalid_action", chooser="llm", output=out.action,
                                  reason=f"'{out.action}' not in allowed actions (attempt {attempt + 1})")
            user = json.dumps({"observation": obs, "allowed_actions": allowed,
                               "error": f"'{out.action}' is not allowed. Pick exactly one of {allowed}."})
        d = self.fallback.choose(obs, allowed)
        d.chooser = "fallback"
        return d


class ScriptedPlanner:
    """Test seam: returns scripted actions; falls back to policy when the script is exhausted."""

    def __init__(self, actions: list[str | Decision]):
        self.actions = list(actions)
        self.fallback = PolicyPlanner()

    def choose(self, obs: dict, allowed: list[str]) -> Decision:
        if self.actions:
            a = self.actions.pop(0)
            return a if isinstance(a, Decision) else Decision(a, {"reason": "exhausted"} if a == "stop" else {}, "scripted", "llm")
        return self.fallback.choose(obs, allowed)
