"""The adaptive search loop (AGENT-01..09). Observe -> decide -> act, through MCP tools only.

Each step: search (current strategy, page) -> read + assess new profiles -> detect signals -> if the signal set
changed, results ran out, or a stop condition holds, ask the planner (LLM live / policy offline) to choose among
code-validated actions; otherwise keep paging (a deterministic chain step, no LLM call). State is a plain dict so
the run can pause for a human and resume after a restart.
"""

from __future__ import annotations

import copy
import time
import uuid
from typing import Any

from .. import normalize as N
from ..budget import Budget, BudgetExceeded
from ..evidence.verdicts import Assessor
from ..gateway import ToolError
from ..models import BriefSpec, Profile, Verdict
from ..ranking import assess_candidate, build_results, confident_qualified
from ..trace import Tracer
from . import judge
from .planner import (TRANSFORMS, Decision, LLMPlanner, PolicyPlanner, allowed_actions, bottleneck,
                      detect_signals, proposable, stop_reason_valid)

PAGE = 20
REVIEW_DEPTH = 40
DECISION_SIGNALS = {"LOW_RESULTS", "LOW_YIELD", "STAGNATION", "BOTTLENECK", "TOO_MANY", "EXHAUSTED_RESULTS"}


class AgentFailure(Exception):
    pass


def initial_state(spec: BriefSpec) -> dict[str, Any]:
    musts = spec.musts()
    loc = next((r for r in musts if r.type == "location"), None)
    return {
        "strategy": {"name": "S0", "expansion": "none", "lead_req": None, "mode": "lexical",
                     "city_filter": bool(loc and loc.params.get("cities") and not loc.params.get("remote_country")),
                     "years_filter": False},
        "strategy_history": [], "searches": [], "seen": [], "profiles": {}, "injection_fields": {},
        "assessments": {}, "verdict_overrides": {}, "page": 0, "stagnant": 0, "transforms_tried": [],
        "proposals_made": 0, "stop_reason": None, "pause": None, "pending_proposal": None, "unassessable": [],
        "flags": [], "last_signals": [], "decisions": [],
    }


def build_query(spec: BriefSpec, strategy: dict) -> tuple[str, list[str] | None, float | None]:
    musts = spec.musts()
    skills = [r for r in musts if r.type == "skill"]
    lead = spec.get(strategy.get("lead_req") or "")
    reqs = [lead] if lead is not None and lead.type == "skill" else skills
    terms: list[str] = []
    for r in reqs:
        for t in r.terms:
            terms.append(t.replace("_", " "))
            if strategy.get("expansion") == "synonyms":
                terms += N.synonyms(t)[:5]
    if not terms:  # no skill must-haves: fall back to preference terms, then a generic role word
        terms = [t.replace("_", " ") for r in spec.preferences() for t in r.terms] or ["engineer"]
    query = " ".join(dict.fromkeys(terms))[:480]
    loc = next((r for r in musts if r.type == "location"), None)
    yrs = next((r for r in musts if r.type == "years"), None)
    cities = list(loc.params.get("cities") or []) if (strategy.get("city_filter") and loc) else None
    min_years = (yrs.params.get("min") if (strategy.get("years_filter") and yrs) else None)
    return query, cities or None, min_years


class SearchAgent:
    def __init__(self, gateway, assessor: Assessor, tracer: Tracer, budget: Budget, llm=None, planner=None,
                 allow_proposals: bool = True, tool_retries: int = 2, retry_sleep: float = 0.05):
        self.gw, self.assessor, self.tracer, self.budget, self.llm = gateway, assessor, tracer, budget, llm
        self.planner = planner or (LLMPlanner(llm, tracer=tracer) if llm else PolicyPlanner())
        self.allow_proposals = allow_proposals
        self.tool_retries, self.retry_sleep = tool_retries, retry_sleep

    # ------------------------------------------------------------------ tools (REL-03)
    def _tool(self, name: str, args: dict) -> dict:
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                out = self.gw.call(name, args)
                self.tracer.event("tool_call", name, input=args, output=_tool_summary(name, out), status="ok",
                                  latency_ms=(time.perf_counter() - t0) * 1000, attempt=attempt + 1)
                return out
            except ToolError as e:
                self.tracer.event("tool_call", name, input=args, status="error", error=e.code,
                                  latency_ms=(time.perf_counter() - t0) * 1000, attempt=attempt + 1)
                attempt += 1
                if not e.retryable or attempt > self.tool_retries:
                    raise
                time.sleep(self.retry_sleep * 2 ** attempt)

    # ------------------------------------------------------------------ search
    def _search(self, spec: BriefSpec, state: dict) -> dict:
        st = state["strategy"]
        query, cities, min_years = build_query(spec, st)
        args = {"query": query, "mode": st["mode"], "limit": PAGE, "offset": state["page"] * PAGE}
        if cities:
            args["cities"] = cities
        if min_years is not None:
            args["min_years"] = float(min_years)
        try:
            res = self._tool("search_profiles", args)
        except ToolError as e:
            alt = "hybrid" if st["mode"] == "lexical" else "lexical"
            self.tracer.event("fallback", "search_mode", chooser="code", error=e.code,
                              reason=f"search failed in {st['mode']} mode; retrying in {alt} mode")
            try:
                res = self._tool("search_profiles", {**args, "mode": alt})
            except ToolError as e2:
                raise AgentFailure(f"search unavailable: {e2.code}") from e2
        ids = [r["profile_id"] for r in res["results"]]
        new = [i for i in ids if i not in state["seen"]]
        state["seen"] += new
        state["stagnant"] = state["stagnant"] + 1 if not new else 0
        last = {"step": self.budget.steps, "query": query, "mode": args["mode"], "cities": cities, "min_years": min_years,
                "offset": args["offset"], "returned": len(ids), "new": len(new), "total": res["total"], "new_ids": new,
                "strategy": st["name"]}
        state["searches"].append({k: v for k, v in last.items() if k != "new_ids"})
        return last

    # ------------------------------------------------------------------ assessment
    def _assess_one(self, spec: BriefSpec, state: dict, pid: str, feedback: dict | None = None) -> None:
        raw = state["profiles"][pid]
        prof = Profile.model_validate(raw)
        ca = assess_candidate(prof, spec, self.assessor, injection_fields=state["injection_fields"].get(pid, []),
                              feedback=feedback)
        overrides = state["verdict_overrides"].get(pid, {})
        if overrides:
            ca = _apply_overrides(ca, overrides, spec, prof, self.assessor, state, pid, feedback)
        state["assessments"][pid] = ca.model_dump(mode="json")

    def _assess(self, spec: BriefSpec, state: dict, ids: list[str], feedback: dict | None = None) -> None:
        for pid in ids[:PAGE]:
            try:
                res = self._tool("read_profile", {"profile_id": pid})
            except ToolError as e:
                state["unassessable"].append(pid)
                self.tracer.event("error", "unassessable", input=pid, error=e.code,
                                  reason="read_profile kept failing; profile skipped")
                continue
            state["profiles"][pid] = res["profile"]
            state["injection_fields"][pid] = res.get("injection_flags", [])
            self._assess_one(spec, state, pid, feedback)
            a = state["assessments"][pid]
            failed = [f"{v['req_id']}:{v['reason_code']}" for v in a["verdicts"] if v["status"] != "met"]
            self.tracer.event("assessment", pid, output={"bucket": a["bucket"], "score": a["score"], "not_met_or_unknown": failed},
                              reason=f"{a['bucket']}" + (f" ({', '.join(failed[:3])})" if failed else ""))

    def reassess(self, spec: BriefSpec, state: dict, feedback: dict | None = None) -> None:
        for pid in list(state["profiles"]):
            self._assess_one(spec, state, pid, feedback)

    def _resolve_gray(self, spec: BriefSpec, state: dict, ids: list[str]) -> None:
        cases = []
        for pid in ids:
            a = state["assessments"].get(pid)
            if not a or a["bucket"] != "provisional":
                continue
            unknowns = [v for v in a["verdicts"] if v["status"] == "unknown"]
            if unknowns and all(v["reason_code"] == "weak_evidence" for v in unknowns):
                prof = Profile.model_validate(state["profiles"][pid])
                units = self.assessor.units(prof)
                for v in unknowns:
                    cases.append((pid, spec.get(v["req_id"]), Verdict(**v), units))
        if not cases:
            return
        try:
            decided = judge.resolve_gray(self.llm, self.tracer, cases)
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 - judge is optional; keep unknown
            self.tracer.event("fallback", "judge_gray", chooser="fallback", error=type(e).__name__,
                              reason="gray-zone judge failed; verdicts stay unknown")
            return
        for (pid, rid), v in decided.items():
            state["verdict_overrides"].setdefault(pid, {})[rid] = v.model_dump(mode="json")
            self._assess_one(spec, state, pid)

    def _verify_shortlist(self, spec: BriefSpec, state: dict) -> None:
        for _round in range(2):
            short = build_results(state["assessments"])["shortlist"]
            try:
                disputed = judge.verify_shortlist(self.llm, self.tracer, short)
            except BudgetExceeded:
                return
            except Exception as e:  # noqa: BLE001
                self.tracer.event("fallback", "verify_shortlist", chooser="fallback", error=type(e).__name__,
                                  reason="shortlist verification failed; shortlist kept, flagged unverified")
                state["flags"].append("shortlist_unverified")
                return
            if not disputed:
                return
            for pid, rid in disputed:
                v = next(v for v in state["assessments"][pid]["verdicts"] if v["req_id"] == rid)
                nv = {**v, "status": "unknown", "reason_code": "llm_disputed", "decided_by": "llm", "strength": 0.0,
                      "note": "LLM verifier: quote does not show hands-on work"}
                state["verdict_overrides"].setdefault(pid, {})[rid] = nv
                self._assess_one(spec, state, pid)
                self.tracer.event("decision", "evidence_disputed", chooser="llm", input={"profile": pid, "req": rid},
                                  reason="verifier disputed cited evidence; candidate moved to provisional")

    # ------------------------------------------------------------------ observation (AGENT-09)
    def observation(self, spec: BriefSpec, state: dict, sig: list[dict], last: dict, enough: bool) -> dict:
        a = list(state["assessments"].values())
        blocking: dict[str, int] = {}
        for x in a:
            if x["bucket"] != "qualified":
                for v in x["verdicts"]:
                    if v["status"] != "met":
                        blocking[v["req_id"]] = blocking.get(v["req_id"], 0) + 1
        return {
            "step": self.budget.steps,
            "must_haves": [r.id for r in spec.musts()],
            "strategy": state["strategy"], "strategy_changes": len(state["strategy_history"]),
            "transforms_tried": state["transforms_tried"],
            "last_search": {"query": last["query"][:120], "mode": last["mode"], "returned": last["returned"],
                            "new": last["new"], "total": last["total"]},
            "totals": {"seen": len(state["seen"]), "assessed": len(a),
                       "qualified": sum(1 for x in a if x["bucket"] == "qualified"),
                       "qualified_confident": confident_qualified(state["assessments"]),
                       "provisional": sum(1 for x in a if x["bucket"] == "provisional"),
                       "excluded": sum(1 for x in a if x["bucket"] == "excluded"),
                       "unassessable": len(state["unassessable"])},
            "blocking_requirements": dict(sorted(blocking.items(), key=lambda x: -x[1])[:6]),
            "signals": [{k: v for k, v in s.items()} for s in sig], "stagnant": state["stagnant"],
            "enough_qualified": enough,
            "budget_left": {"steps": self.budget.limits.max_steps - self.budget.steps,
                            "llm_calls": self.budget.limits.max_llm_calls - self.budget.llm_calls,
                            "tokens": self.budget.limits.max_tokens - self.budget.tokens},
        }

    # ------------------------------------------------------------------ main loop
    def run(self, spec: BriefSpec, state: dict) -> dict:
        try:
            while not state["stop_reason"] and not state["pause"]:
                self.budget.check_step()
                self.budget.add_step()
                last = self._search(spec, state)
                self._assess(spec, state, last["new_ids"])
                if self.llm:
                    self._resolve_gray(spec, state, last["new_ids"])
                sig = detect_signals(state, last, spec.musts())
                names = {s["name"] for s in sig}
                for s in sig:
                    if s["name"] not in state["last_signals"]:
                        self.tracer.event("signal", s["name"], output=s, reason=s.get("detail"))
                more = last["offset"] + last["returned"] < last["total"]
                # "enough": 5 confident qualified AND the retrieved pool reviewed (no more pages, or >= REVIEW_DEPTH
                # profiles read). Reading a page costs no LLM tokens, so stopping on page 1 would trade recall for nothing.
                enough = confident_qualified(state["assessments"]) >= 5 and (not more or len(state["seen"]) >= REVIEW_DEPTH)
                changed = bool((names & DECISION_SIGNALS) - set(state["last_signals"]))
                state["last_signals"] = sorted(names)
                if not (enough or changed or not more or state["stagnant"] >= 1):
                    state["page"] += 1
                    self.tracer.event("decision", "continue_paging", chooser="code",
                                      reason="no new signal and more results available (chain step)")
                    continue
                shortage = confident_qualified(state["assessments"]) < 5
                allowed = allowed_actions(state, spec, sig, enough, more, shortage)
                if not self.allow_proposals and "propose_requirement_change" in allowed:
                    allowed.remove("propose_requirement_change")
                obs = self.observation(spec, state, sig, last, enough)
                d = self.planner.choose(obs, allowed)
                d = self._validate(d, allowed, state, enough, obs)
                state["decisions"].append({"step": self.budget.steps, "action": d.action, "chooser": d.chooser})
                self.tracer.event("decision", d.action, chooser=d.chooser, input={"allowed": allowed,
                                  "signals": sorted(names)}, decision={"action": d.action, **d.args}, reason=d.reason)
                self._apply(d, spec, state, sig)
        except BudgetExceeded as e:
            state["stop_reason"] = "budget"
            if "budget_exhausted" not in state["flags"]:
                state["flags"].append("budget_exhausted")
            self.tracer.event("guard", "budget_exhausted", reason=f"{e.kind} limit reached; returning best partial shortlist")
        if state["stop_reason"] and not state["pause"] and self.llm and state["stop_reason"] != "budget":
            self._verify_shortlist(spec, state)
        return state

    def _validate(self, d: Decision, allowed: list[str], state: dict, enough: bool, obs: dict) -> Decision:
        if d.action not in allowed:
            self.tracer.event("guard", "invalid_action", chooser=d.chooser, output=d.action,
                              reason=f"'{d.action}' not allowed; policy decides")
            nd = PolicyPlanner().choose(obs, allowed)
            nd.chooser = "fallback"
            return nd
        if d.action == "stop":
            reason = d.args.get("reason") or ("enough_qualified" if enough else "exhausted")
            if not stop_reason_valid(reason, state, enough, allowed):
                self.tracer.event("guard", "premature_stop", chooser=d.chooser, output=reason,
                                  reason=f"stop '{reason}' rejected: condition not true")
                rest = [a for a in allowed if a != "stop"] or ["stop"]
                nd = PolicyPlanner().choose(obs, rest)
                if nd.action == "stop":
                    nd.args = {"reason": "exhausted"}
                nd.chooser = "fallback"
                return nd
            d.args["reason"] = reason
        return d

    def _apply(self, d: Decision, spec: BriefSpec, state: dict, sig: list[dict]) -> None:
        a = d.action
        if a == "continue_paging":
            state["page"] += 1
        elif a in TRANSFORMS:
            before = copy.deepcopy(state["strategy"])
            st = state["strategy"]
            if a == "broaden_synonyms":
                st["expansion"] = "synonyms"
            elif a == "reorder_by_bottleneck":
                b = bottleneck(state, spec.musts())
                st["lead_req"] = b[0] if b else None
                st["expansion"] = "synonyms"
            elif a == "relax_search_filters":
                st["city_filter"], st["years_filter"] = False, False
            elif a == "switch_mode_hybrid":
                st["mode"] = "hybrid"
            elif a == "narrow_filters":
                st["years_filter"] = True
            st["name"] = f"S{len(state['strategy_history']) + 1}"
            state["transforms_tried"].append(a)
            state["page"] = 0
            change = {"step": self.budget.steps, "action": a, "from": before, "to": copy.deepcopy(st),
                      "trigger": [s["name"] for s in sig], "reason": d.reason, "chooser": d.chooser}
            state["strategy_history"].append(change)
            self.tracer.event("strategy_change", a, chooser=d.chooser, input=before, output=st,
                              reason=d.reason, trigger=change["trigger"])
        elif a == "propose_requirement_change":
            p = proposable(state, spec, sig)
            if p is None:
                state["stop_reason"] = "exhausted"
                return
            r = spec.get(p["req_id"])
            if p.get("relax_location"):
                change = {"type": "relax_location", "to": {"remote_country": "india"}}
                text = f"Accept candidates anywhere in India (remote/relocation) instead of only {r.params.get('cities')}"
            else:
                change = {"type": "add_adjacent_terms", "add_terms": p["add_terms"], "from_terms": p["from_terms"]}
                text = f"Accept adjacent skills {p['add_terms']} for must-have '{r.text}'"
            state["pending_proposal"] = {"proposal_id": f"prop_{uuid.uuid4().hex[:8]}", "req_id": r.id, "change": change,
                                         "text": text, "proposed_by": "agent", "justification": d.reason or
                                         "strategies exhausted and this must-have blocks most candidates",
                                         "spec_version": spec.version}
            state["proposals_made"] += 1
            state["pause"] = "awaiting_requirement_approval"
        elif a == "stop":
            state["stop_reason"] = d.args.get("reason", "exhausted")


def _apply_overrides(ca, overrides, spec, prof, assessor, state, pid, feedback):
    """Re-run assessment with LLM-decided verdicts substituted, keeping bucket logic in code."""
    from ..models import Verdict as V
    from ..ranking import assess_candidate as _ac

    class _OverAssessor:
        def __init__(self, base):
            self.base = base
            self.as_of = base.as_of

        def units(self, p):
            return self.base.units(p)

        def verdict(self, p, r, units=None):
            if r.id in overrides:
                return V(**overrides[r.id])
            return self.base.verdict(p, r, units)

        def skill_verdict(self, p, r, units):
            return self.base.skill_verdict(p, r, units)

    return _ac(prof, spec, _OverAssessor(assessor), injection_fields=state["injection_fields"].get(pid, []),
               feedback=feedback)


def _tool_summary(name: str, out: dict) -> Any:
    if name == "search_profiles":
        return {"total": out.get("total"), "ids": [r["profile_id"] for r in out.get("results", [])][:10]}
    if name == "read_profile":
        return {"id": out.get("profile", {}).get("id"), "injection_flags": out.get("injection_flags")}
    return out
