"""Run service: state machine, persistence, human control, feedback, scenarios (STATE-01..04, HC-01..04, FB, SCEN).

Every human action loads the run, checks the transition table, does its work synchronously (A-11), and writes back
with optimistic concurrency. Trace events are appended per call. The agent never saves or approves; only the
approve() path issues a single-use token that the MCP save tool consumes (HC-01, HC-03).
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from typing import Any

from . import normalize as N
from .agent.brief import apply_answers, apply_skip, parse_brief, parse_brief_rules
from .agent.loop import AgentFailure, SearchAgent, initial_state
from .agent.planner import proposable, single_blockers
from .budget import Budget
from .config import Budgets, settings
from .evidence.verdicts import Assessor
from .llm.client import build_llm
from .models import BriefSpec, Requirement
from .ranking import build_results
from .store import NotFound, Store, VersionConflict
from .trace import Tracer, totals

TRANSITIONS: dict[str, set[str]] = {
    "created": {"analyzing"},
    "analyzing": {"awaiting_clarification", "searching", "failed"},
    "awaiting_clarification": {"searching", "failed"},
    "searching": {"awaiting_approval", "awaiting_requirement_approval", "failed"},
    "awaiting_requirement_approval": {"searching", "failed"},
    "awaiting_approval": {"approved", "rejected", "searching", "awaiting_requirement_approval"},
    "rejected": {"searching", "awaiting_requirement_approval"},
    "approved": set(),
    "failed": set(),
}
TERMINAL = {"approved", "failed"}


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _err(status, code, msg):
    return ServiceError(status, code, msg)


class RunService:
    def __init__(self, gateway, store: Store | None = None, briefs: dict[str, str] | None = None,
                 assessor: Assessor | None = None, llm_factory=None):
        self.gw = gateway
        self.llm_factory = llm_factory  # test seam: (tracer, budget) -> LLMClient; default reads env settings
        self.store = store or Store()
        self.assessor = assessor or Assessor()
        self.briefs = briefs if briefs is not None else _load_briefs()
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, run_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(run_id, threading.Lock())

    # ------------------------------------------------------------------ helpers
    def get(self, run_id: str) -> dict:
        try:
            return self.store.get_run(run_id)
        except NotFound:
            raise _err(404, "run_not_found", f"no run {run_id}") from None

    def _transition(self, run: dict, to: str, tracer: Tracer, reason: str = "") -> None:
        frm = run["state"]
        if to not in TRANSITIONS[frm]:
            raise _err(409, "invalid_state", f"cannot go from {frm} to {to}")
        run["state"] = to
        tracer.event("state_transition", f"{frm}->{to}", input=frm, output=to, reason=reason)

    def _require(self, run: dict, *states: str) -> None:
        if run["state"] not in states:
            raise _err(409, "invalid_state", f"run is {run['state']}; this action needs {' or '.join(states)}")

    def _save(self, run: dict, expected: int, tracer: Tracer) -> dict:
        run["updated_at"] = time.time()
        try:
            saved = self.store.save_run(run, expected)
        except VersionConflict as e:
            raise _err(409, "version_conflict", str(e)) from None
        self.store.append_events(run["run_id"], tracer.drain())
        return saved

    def _deps(self, run: dict, tracer: Tracer) -> tuple[Budget, Any]:
        lim = Budgets(**run["budget_limits"])
        bud = Budget(lim)
        bud.restore(run.get("budget_usage"))
        bud.started = time.monotonic() - run.get("budget_usage", {}).get("elapsed_s", 0.0)
        return bud, (self.llm_factory(tracer, bud) if self.llm_factory else build_llm(tracer, bud))

    def _check_version(self, run: dict, expected: int | None) -> None:
        if expected is not None and expected != run["version"]:
            raise _err(409, "version_conflict", f"run is at version {run['version']}, not {expected}")

    # ------------------------------------------------------------------ create (API-01)
    def create(self, brief_id: str | None = None, brief_text: str | None = None, variant: str = "improved",
               budgets: dict | None = None) -> dict:
        if brief_id:
            if brief_id not in self.briefs:
                raise _err(404, "brief_not_found", f"no brief {brief_id}")
            text = self.briefs[brief_id]
        else:
            text = brief_text or ""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        lim = {**vars(Budgets()), **(budgets or {})}
        run = {"run_id": run_id, "state": "created", "version": 1, "variant": variant,
               "brief": {"id": brief_id, "text": text}, "spec": None, "agent": None, "results": None,
               "shortlist": [], "provisional": [], "shortlist_version": 0, "pending_proposal": None, "proposals": [],
               "feedback": {"rejected": {}, "pref_weights": {}, "added_prefs": [], "penalties": []},
               "feedback_log": [], "approvals": [], "scenarios": None, "saved": None, "budget_limits": lim,
               "budget_usage": {}, "llm_mode": settings().llm_mode, "created_at": time.time(), "updated_at": time.time(),
               "error": None, "last_diff": None}
        self.store.create_run(run)
        tracer = Tracer(run_id)
        with self._lock(run_id):
            run = self.get(run_id)
            v = run["version"]
            self._transition(run, "analyzing", tracer, "brief received")
            bud, llm = self._deps(run, tracer)
            spec = parse_brief(text, llm=llm, tracer=tracer)
            run["spec"] = spec.model_dump(mode="json")
            run["budget_usage"] = bud.usage()
            if spec.clarifying_questions:
                self._transition(run, "awaiting_clarification", tracer, f"{len(spec.clarifying_questions)} question(s)")
                return self._save(run, v, tracer)
            spec.locked = True
            run["spec"] = spec.model_dump(mode="json")
            self._search(run, spec, tracer, bud, llm)
            return self._save(run, v, tracer)

    # ------------------------------------------------------------------ the agent
    def _search(self, run: dict, spec: BriefSpec, tracer: Tracer, bud: Budget, llm, reassess: bool = False) -> None:
        self._transition(run, "searching", tracer, "agent search")
        state = run["agent"] or initial_state(spec)
        agent = SearchAgent(self.gw, self.assessor, tracer, bud, llm=llm)
        if reassess:
            agent.reassess(spec, state, run["feedback"])
        try:
            if run["variant"] == "baseline":
                from .baseline import run_baseline
                state = run_baseline(self.gw, self.assessor, tracer, bud, llm, spec, state)
            else:
                state = agent.run(spec, state)
        except AgentFailure as e:
            run["agent"] = state
            run["error"] = str(e)
            run["budget_usage"] = bud.usage()
            self._publish(run, tracer)
            self._transition(run, "failed", tracer, str(e))
            return
        run["agent"] = state
        run["budget_usage"] = bud.usage()
        self._publish(run, tracer)
        if state.get("pause") == "awaiting_requirement_approval":
            run["pending_proposal"] = state["pending_proposal"]
            self._transition(run, "awaiting_requirement_approval", tracer, state["pending_proposal"]["text"])
        else:
            self._transition(run, "awaiting_approval", tracer, f"stopped: {state.get('stop_reason')}")

    def _publish(self, run: dict, tracer: Tracer) -> None:
        res = build_results(run["agent"]["assessments"]) if run.get("agent") else build_results({})
        old_ids = [e["profile_id"] for e in run.get("shortlist", [])]
        res["stop_reason"] = (run.get("agent") or {}).get("stop_reason")
        res["flags"] = list((run.get("agent") or {}).get("flags", []))
        res["unassessable"] = list((run.get("agent") or {}).get("unassessable", []))
        run["results"] = res
        run["shortlist"] = res["shortlist"]
        run["provisional"] = res["provisional"]
        new_ids = [e["profile_id"] for e in res["shortlist"]]
        if new_ids != old_ids or run["shortlist_version"] == 0:
            run["shortlist_version"] += 1
        tracer.event("decision", "shortlist", output={"version": run["shortlist_version"], "ids": new_ids,
                     "provisional": [p["profile_id"] for p in res["provisional"]][:10]},
                     reason=f"{len(new_ids)} qualified shortlisted, {len(res['provisional'])} provisional")

    # ------------------------------------------------------------------ clarify (API-03, BRIEF-05)
    def clarify(self, run_id: str, answers: dict[str, str] | None = None, skip: bool = False) -> dict:
        with self._lock(run_id):
            run = self.get(run_id)
            self._require(run, "awaiting_clarification")
            spec = BriefSpec.model_validate(run["spec"])
            qids = {q.id for q in spec.clarifying_questions}
            if not skip:
                if not answers:
                    raise _err(422, "validation_error", "provide answers or skip=true")
                unknown = set(answers) - qids
                if unknown:
                    raise _err(422, "unknown_question", f"unknown question id(s): {sorted(unknown)}")
            tracer = Tracer(run_id)
            v = run["version"]
            spec = apply_skip(spec) if skip else apply_answers(spec, answers or {})
            tracer.event("decision", "clarification", chooser="human", input={"skip": skip, "answers": answers},
                         output={"musts": [r.id for r in spec.musts()], "assumptions": spec.assumptions},
                         reason="spec shaped and locked")
            run["spec"] = spec.model_dump(mode="json")
            bud, llm = self._deps(run, tracer)
            self._search(run, spec, tracer, bud, llm)
            return self._save(run, v, tracer)

    # ------------------------------------------------------------------ approve / reject (API-05, HC-01, HC-02)
    def approve(self, run_id: str, target: str, approver: str, proposal_id: str | None = None,
                expected_version: int | None = None) -> dict:
        if not approver or not approver.strip():
            raise _err(422, "validation_error", "approver is required")
        with self._lock(run_id):
            run = self.get(run_id)
            self._check_version(run, expected_version)
            tracer = Tracer(run_id)
            v = run["version"]
            if target == "shortlist":
                self._require(run, "awaiting_approval")
                if not run["shortlist"]:
                    raise _err(409, "empty_shortlist", "nothing to approve; refine or reject instead")
                token = self.store.issue_token(run_id, run["shortlist_version"], approver)
                res = self.gw.save(run_id, token, run["shortlist_version"])  # MCP save_shortlist consumes the token
                run["saved"] = {**res, "approver": approver, "at": time.time()}
                run["approvals"].append(self._approval("shortlist", approver, run, None))
                tracer.event("approval", "approve_shortlist", chooser="human", input={"approver": approver},
                             output=res, reason=f"shortlist v{run['shortlist_version']} approved and saved via MCP")
                tracer.event("tool_call", "save_shortlist", input={"run_id": run_id, "version": run["shortlist_version"]},
                             output=res, status="ok")
                self._transition(run, "approved", tracer, "human approval")
                return self._save(run, v, tracer)
            if target == "proposal":
                self._require(run, "awaiting_requirement_approval")
                p = run["pending_proposal"]
                if not p or (proposal_id and proposal_id != p["proposal_id"]):
                    raise _err(404, "proposal_not_found", f"no pending proposal {proposal_id}")
                spec = BriefSpec.model_validate(run["spec"])
                spec = apply_proposal(spec, p)
                run["spec"] = spec.model_dump(mode="json")
                run["proposals"].append({**p, "decision": "approved", "approver": approver, "at": time.time()})
                run["approvals"].append(self._approval("proposal", approver, run, p["proposal_id"]))
                tracer.event("approval", "approve_proposal", chooser="human", input=p, output={"spec_version": spec.version},
                             reason=f"must-have change approved: {p['text']}")
                run["pending_proposal"] = None
                st = run["agent"] or initial_state(spec)
                st.update({"pause": None, "pending_proposal": None, "stop_reason": None, "stagnant": 0, "page": 0,
                           "last_signals": []})
                run["agent"] = st
                bud, llm = self._deps(run, tracer)
                self._search(run, spec, tracer, bud, llm, reassess=True)
                return self._save(run, v, tracer)
            raise _err(422, "validation_error", "target must be shortlist or proposal")

    def reject(self, run_id: str, target: str, approver: str, reason: str = "", proposal_id: str | None = None,
               expected_version: int | None = None) -> dict:
        with self._lock(run_id):
            run = self.get(run_id)
            self._check_version(run, expected_version)
            tracer = Tracer(run_id)
            v = run["version"]
            if target == "shortlist":
                self._require(run, "awaiting_approval")
                run["approvals"].append({**self._approval("shortlist", approver, run, None), "decision": "rejected",
                                         "reason": reason})
                tracer.event("approval", "reject_shortlist", chooser="human", input={"approver": approver, "reason": reason},
                             reason="shortlist rejected; nothing saved")
                self._transition(run, "rejected", tracer, reason or "rejected by recruiter")
                return self._save(run, v, tracer)
            if target == "proposal":
                self._require(run, "awaiting_requirement_approval")
                p = run["pending_proposal"]
                if not p or (proposal_id and proposal_id != p["proposal_id"]):
                    raise _err(404, "proposal_not_found", f"no pending proposal {proposal_id}")
                run["proposals"].append({**p, "decision": "rejected", "approver": approver, "reason": reason, "at": time.time()})
                run["approvals"].append({**self._approval("proposal", approver, run, p["proposal_id"]), "decision": "rejected"})
                tracer.event("approval", "reject_proposal", chooser="human", input=p, reason="must-have change rejected; spec unchanged")
                run["pending_proposal"] = None
                spec = BriefSpec.model_validate(run["spec"])
                st = run["agent"]
                st.update({"pause": None, "pending_proposal": None})
                if p.get("proposed_by") == "agent":
                    bud, llm = self._deps(run, tracer)
                    self._search(run, spec, tracer, bud, llm)
                else:
                    self._transition(run, "searching", tracer, "recruiter proposal rejected")
                    self._transition(run, "awaiting_approval", tracer, "back to current shortlist")
                return self._save(run, v, tracer)
            raise _err(422, "validation_error", "target must be shortlist or proposal")

    def _approval(self, target: str, approver: str, run: dict, proposal_id: str | None) -> dict:
        return {"target": target, "approver": approver, "at": time.time(), "shortlist_version": run["shortlist_version"],
                "spec_version": (run.get("spec") or {}).get("version"), "proposal_id": proposal_id, "decision": "approved"}

    # ------------------------------------------------------------------ refine (API-04, FB-01..03, HC-02)
    def refine(self, run_id: str, feedback: list[dict] | None = None, requirement_changes: list[dict] | None = None,
               expected_version: int | None = None) -> dict:
        feedback, requirement_changes = feedback or [], requirement_changes or []
        if not feedback and not requirement_changes:
            raise _err(422, "validation_error", "nothing to refine")
        with self._lock(run_id):
            run = self.get(run_id)
            self._check_version(run, expected_version)
            self._require(run, "awaiting_approval", "rejected")
            tracer = Tracer(run_id)
            v = run["version"]
            spec = BriefSpec.model_validate(run["spec"])
            assessed = set((run["agent"] or {}).get("assessments", {}))
            fb = run["feedback"]
            for item in feedback:
                t = item.get("type")
                if t == "reject_candidate":
                    pid = item.get("profile_id")
                    if pid not in assessed:
                        raise _err(422, "unknown_candidate", f"{pid} is not a candidate in this run")
                    fb["rejected"][pid] = item.get("reason", "")
                elif t == "boost_preference":
                    rid = item.get("req_id") or N.canonical_skill(item.get("text", "")) or ""
                    fb["pref_weights"][rid] = float(item.get("weight", 2.0))
                elif t == "add_preference":
                    text = item.get("text", "")
                    terms = N.skills_in_text(text) or [text.lower().strip()]
                    for term in terms:
                        fb["added_prefs"].append(Requirement(id=f"fb_{term}", kind="preference", type="skill" if term not in ("startup", "product_engineering") else "domain",
                                                             text=text, terms=[term], params={"weight": float(item.get("weight", 1.0))}).model_dump())
                elif t == "penalise_signal":
                    fb["penalties"].append(item.get("text", ""))
                else:
                    raise _err(422, "unknown_feedback_type", f"unknown feedback type {t!r}")
                run["feedback_log"].append({**item, "at": time.time(), "shortlist_version": run["shortlist_version"]})
                tracer.event("feedback", t or "?", chooser="human", input=item, reason="session-scoped recruiter feedback")
            must_changes = []
            for ch in requirement_changes:
                r = spec.get(ch.get("req_id", ""))
                if ch.get("action") == "add" and ch.get("kind", "must") == "preference":
                    fb["added_prefs"].append(Requirement(id=f"fb_{ch.get('term')}", kind="preference", type="skill",
                                                         text=ch.get("term", ""), terms=[N.canonical_skill(ch.get("term", ""))],
                                                         params={"weight": 1.0}).model_dump())
                    continue
                if r is not None and r.kind != "must":
                    fb["pref_weights"][r.id] = float(ch.get("weight", 0.0 if ch.get("action") == "remove" else 1.0))
                    continue
                must_changes.append(ch)
            before = [(e["profile_id"], e["rank"]) for e in run["shortlist"]]
            before_also = list((run.get("results") or {}).get("also_qualified", []))
            if feedback or requirement_changes:
                agent = SearchAgent(self.gw, self.assessor, tracer, Budget(), llm=None)
                agent.reassess(spec, run["agent"], fb)
                self._publish(run, tracer)
                run["last_diff"] = shortlist_diff(before, run["shortlist"], before_also, run["agent"]["assessments"], fb)
                tracer.event("decision", "rerank_after_feedback", output=run["last_diff"], reason="feedback applied; new approval needed")
            if must_changes:
                run["pending_proposal"] = {"proposal_id": f"prop_{uuid.uuid4().hex[:8]}", "req_id": must_changes[0].get("req_id"),
                                           "change": {"type": "recruiter_changes", "changes": must_changes},
                                           "text": f"Recruiter requested must-have change(s): {json.dumps(must_changes)}",
                                           "proposed_by": "recruiter", "spec_version": spec.version}
                self._transition(run, "awaiting_requirement_approval", tracer, "must-have change needs explicit approval (A-09)")
            else:
                self._transition(run, "searching", tracer, "re-rank with feedback")
                self._transition(run, "awaiting_approval", tracer, "re-ranked shortlist needs approval")
            return self._save(run, v, tracer)

    # ------------------------------------------------------------------ scenarios (SCEN-01/02)
    def scenarios(self, run_id: str) -> dict:
        with self._lock(run_id):
            run = self.get(run_id)
            if run["state"] in ("created", "analyzing", "awaiting_clarification"):
                raise _err(409, "invalid_state", "scenarios need a locked spec")
            tracer = Tracer(run_id)
            v = run["version"]
            spec = BriefSpec.model_validate(run["spec"])
            relaxed, relax_notes = relaxed_spec(spec, run.get("agent") or {})
            out = {}
            for name, sp in (("strict", spec), ("relaxed", relaxed)):
                t = Tracer(run_id)
                bud = Budget(Budgets(**run["budget_limits"]))
                st = SearchAgent(self.gw, self.assessor, t, bud, llm=None, allow_proposals=False).run(sp, initial_state(sp))
                res = build_results(st["assessments"])
                q = [e["profile_id"] for e in res["shortlist"]] + res["also_qualified"]
                out[name] = {"qualified": len(q), "qualified_ids": q, "shortlist": [e["profile_id"] for e in res["shortlist"]],
                             "provisional": len(res["provisional"]),
                             "mean_confidence": round(sum(e["confidence"] for e in res["shortlist"]) / max(1, len(res["shortlist"])), 3),
                             "steps": bud.steps, "strategy_changes": [c["action"] for c in st["strategy_history"]],
                             "stop_reason": st["stop_reason"], "tool_calls": totals(t.events)["tool_calls"],
                             "spec_musts": {r.id: r.terms or r.params for r in sp.musts()}}
                tracer.event("decision", f"scenario_{name}", output={k: out[name][k] for k in ("qualified", "provisional", "steps")},
                             reason=f"{name} scenario search")
            s, r = out["strict"], out["relaxed"]
            only_relaxed = [p for p in r["qualified_ids"] if p not in s["qualified_ids"]]
            report = {"strict": s, "relaxed": r, "relaxations": relax_notes,
                      "overlap": len(set(s["qualified_ids"]) & set(r["qualified_ids"])), "only_in_relaxed": only_relaxed,
                      "tradeoffs": tradeoffs(s, r, relax_notes, only_relaxed),
                      "adopt_hint": "To adopt the relaxed scenario, POST /runs/{id}/refine with requirement_changes; "
                                    "a must-have change requires explicit approval (HC-02).",
                      "spec_version_unchanged": spec.version}
            run["scenarios"] = report
            return self._save(run, v, tracer)

    # ------------------------------------------------------------------ read models
    def trace(self, run_id: str) -> list[dict]:
        self.get(run_id)
        return self.store.events(run_id)


# ---------------------------------------------------------------------- pure helpers
def apply_proposal(spec: BriefSpec, p: dict) -> BriefSpec:
    spec = spec.model_copy(deep=True)
    ch = p["change"]
    if ch["type"] == "add_adjacent_terms":
        r = spec.get(p["req_id"])
        r.terms = list(dict.fromkeys(r.terms + ch["add_terms"]))
        r.text = f"{r.text} (or adjacent: {', '.join(ch['add_terms'])})"
    elif ch["type"] == "relax_location":
        r = spec.get(p["req_id"])
        r.params["remote_country"] = ch["to"]["remote_country"]
    elif ch["type"] == "recruiter_changes":
        for c in ch["changes"]:
            r = spec.get(c.get("req_id", ""))
            act = c.get("action")
            if act == "remove" and r:
                r.kind = "preference"
            elif act == "modify" and r:
                if "terms" in c:
                    r.terms = [N.canonical_skill(t) or t for t in c["terms"]]
                r.params.update(c.get("params", {}))
            elif act == "add":
                term = N.canonical_skill(c.get("term", "")) or c.get("term", "")
                spec.requirements.append(Requirement(id=term, kind="must", type="skill", text=c.get("term", term),
                                                     terms=[term], params={"strong": bool(c.get("strong"))}))
    spec.version += 1
    return spec


def relaxed_spec(spec: BriefSpec, agent_state: dict) -> tuple[BriefSpec, list[str]]:
    relaxed = spec.model_copy(deep=True)
    notes = []
    blockers = single_blockers(agent_state) if agent_state.get("assessments") else {}
    skills = [r for r in relaxed.musts() if r.type == "skill" and any(N.adjacent(t) for t in r.terms)]
    skills.sort(key=lambda r: -blockers.get(r.id, 0))
    if skills:
        r = skills[0]
        add = [a for t in r.terms for a in N.adjacent(t) if a not in r.terms][:2]
        r.terms = r.terms + add
        notes.append(f"{r.id}: also accept adjacent {add}")
    loc = next((r for r in relaxed.musts() if r.type == "location"), None)
    if loc and not loc.params.get("remote_country"):
        loc.params["remote_country"] = "india"
        notes.append(f"location: accept anywhere in India (relocation/remote) instead of {loc.params.get('cities')}")
    return relaxed, notes


def tradeoffs(s: dict, r: dict, notes: list[str], only_relaxed: list[str]) -> list[str]:
    out = [f"Strict finds {s['qualified']} qualified ({s['provisional']} provisional); relaxed finds {r['qualified']} "
           f"({r['provisional']} provisional)."]
    if only_relaxed:
        out.append(f"Relaxed adds {len(only_relaxed)} candidate(s) {only_relaxed[:5]} who qualify only through: {'; '.join(notes)}.")
        out.append("Risk: adjacent-skill hires need ramp-up time, and relocation/remote adds offer and onboarding risk.")
    else:
        out.append("Relaxing did not add qualified candidates; the bottleneck is elsewhere, so keep the strict spec.")
    if s["qualified"] < 3:
        out.append("Strict pool is too thin for a competitive process (fewer than 3); consider the relaxed scenario or wider sourcing.")
    out.append(f"Cost: strict used {s['steps']} steps / {s['tool_calls']} tool calls; relaxed {r['steps']} / {r['tool_calls']}.")
    return out


def shortlist_diff(before: list[tuple[str, int]], after: list[dict], before_also: list[str], assessments: dict, fb: dict) -> dict:
    b = dict(before)
    a = {e["profile_id"]: e["rank"] for e in after}
    left = []
    for pid in b:
        if pid not in a:
            why = "rejected by recruiter" if pid in fb.get("rejected", {}) else (
                "penalised by feedback" if any(f.startswith("penalised") for f in assessments[pid]["flags"]) else "outranked")
            left.append({"profile_id": pid, "was_rank": b[pid], "why": why})
    entered = [{"profile_id": pid, "rank": r, "from": "also_qualified" if pid in before_also else "re-ranked"}
               for pid, r in a.items() if pid not in b]
    moved = [{"profile_id": pid, "from": b[pid], "to": r} for pid, r in a.items() if pid in b and b[pid] != r]
    return {"left": left, "entered": entered, "moved": moved, "unchanged": [p for p in a if p in b and b[p] == a[p]]}


def _load_briefs() -> dict[str, str]:
    path = settings().data_dir / "briefs.json"
    if not path.exists():
        return {}
    return {b["id"]: b["text"] for b in json.loads(path.read_text(encoding="utf-8"))}
