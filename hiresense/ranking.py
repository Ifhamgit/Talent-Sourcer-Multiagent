"""Candidate assessment, ranking and shortlist assembly (RANK-01..05, FB-01..03).

Score = 0.7 x mean must-have strength (scorer probability x recency, depth bonus) + 0.3 x weighted preference hits
        + session feedback adjustments.  Ties break on profile_id (deterministic). Only job-relevant inputs reach the
score: verdicts, preferences, feedback. Names are carried for display only and never read here (RANK-05).
"""

from __future__ import annotations

import re
from typing import Any

from . import normalize as N
from . import vocab
from .evidence.verdicts import Assessor
from .models import BriefSpec, CandidateAssessment, Profile, Requirement, Verdict

SHORTLIST_MAX = 5
CONFIDENT = 0.6
# "Staff Engineer" is senior; "Member of Technical Staff" is an ambiguous title (rubric), so match roles, not words.
SENIOR_RX = re.compile(r"\b(?:senior|sr\.?|lead|principal|head of|architect|staff\s+(?:software|data|ml|backend|platform|site|engineer))\b", re.I)


def _cue(text: str, cues: list[str]) -> bool:
    low = (text or "").lower()
    return any(c in low for c in cues)


def _job_texts(p: Profile) -> list[str]:
    return [f"{j.company or ''} {j.title or ''} {j.description or ''}" for j in p.jobs]


def preference_hits(profile: Profile, units, spec_prefs: list[Requirement], assessor: Assessor,
                    weights: dict[str, float]) -> list[dict[str, Any]]:
    hits = []
    jobs = _job_texts(profile)
    for r in spec_prefs:
        if r.kind == "inferred" and r.type == "other":
            continue
        w = weights.get(r.id, r.params.get("weight", 1.0))
        hit, why = False, ""
        if r.id == "product_engineering" or "product_engineering" in r.terms:
            prod = [t for t in jobs if _cue(t, vocab.PRODUCT_CUES) or N.mentions(t, ["product_engineering"])]
            hit, why = bool(prod), "product-company work described" if prod else ""
        elif r.id == "services_penalty" or "services" in r.terms:
            prod = any(_cue(t, vocab.PRODUCT_CUES) for t in jobs)
            serv = [t for t in jobs if _cue(t, vocab.SERVICES_CUES)]
            hit, why = (bool(serv) and not prod), "services/consulting only, no product exposure"
        elif r.id == "startup" or "startup" in r.terms:
            st = [t for t in jobs if N.mentions(t, ["startup"])]
            hit, why = bool(st), "startup experience" if st else ""
        elif r.type == "title" and r.params.get("roles"):
            from .agent.brief import ROLE_WORDS
            titles = " | ".join([profile.title or ""] + [j.title or "" for j in profile.jobs]).lower()
            got = [role for role in r.params["roles"] if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", titles) for w in ROLE_WORDS.get(role, [role]))]
            hit, why = bool(got), f"welcomed background: {', '.join(got)}"
        elif r.type == "title" or r.id == "senior":
            titles = [profile.title or ""] + [j.title or "" for j in profile.jobs]
            hit, why = any(SENIOR_RX.search(t) for t in titles), "senior title"
        elif r.terms:
            v = assessor.skill_verdict(profile, Requirement(id=r.id, kind="preference", type="skill", text=r.text,
                                                            terms=r.terms, params={}), units)
            hit, why = v.status == "met", (v.evidence[0].quote if v.status == "met" and v.evidence else "")
        hits.append({"req_id": r.id, "text": r.text, "weight": w, "hit": bool(hit), "why": why if hit else ""})
    return hits


def _uncertainty(verdicts: list[Verdict], flags: list[str]) -> list[str]:
    out = []
    for v in verdicts:
        if v.status == "unknown":
            out.append(f"{v.requirement}: unknown ({v.reason_code.replace('_', ' ')})")
        elif v.reason_code == "self_reported":
            out.append(f"{v.requirement}: self-reported, not verified by job dates")
        elif v.note and ("borderline" in v.note or "no depth" in v.note):
            out.append(f"{v.requirement}: {v.note}")
    if "injection_text_ignored" in flags:
        out.append("profile contains instruction-like text; it was ignored and not used as evidence")
    if "date_contradictions" in flags:
        out.append("some job dates are invalid; those jobs were not counted")
    return out


def _rationale(verdicts: list[Verdict], hits: list[dict], bucket: str) -> str:
    parts = []
    met = [v for v in verdicts if v.status == "met"]
    parts.append(f"{len(met)}/{len(verdicts)} must-haves met")
    for v in met[:4]:
        if v.evidence and v.decided_by != "rule" or (v.evidence and v.req_id == "leadership"):
            e = v.evidence[0]
            when = f", {e.start or '?'}–{e.end or 'now'}" if e.start else ""
            parts.append(f"{v.requirement}: “{e.quote[:110]}” ({e.company or e.source_path}{when})")
    pos = [h for h in hits if h["hit"] and h["weight"] > 0]
    neg = [h for h in hits if h["hit"] and h["weight"] < 0]
    if pos:
        parts.append("preferences: " + ", ".join(h["req_id"].replace("_", " ") for h in pos))
    if neg:
        parts.append("penalised: " + ", ".join(h["why"] or h["req_id"] for h in neg))
    if bucket == "provisional":
        parts.append("needs confirmation: " + ", ".join(v.requirement for v in verdicts if v.status == "unknown"))
    return "; ".join(parts)


def assess_candidate(profile: Profile, spec: BriefSpec, assessor: Assessor, *, injection_fields=(),
                     feedback: dict | None = None) -> CandidateAssessment:
    fb = feedback or {}
    units = assessor.units(profile)
    verdicts = [assessor.verdict(profile, r, units) for r in spec.musts()]
    prefs = list(spec.preferences()) + [Requirement(**r) for r in fb.get("added_prefs", [])]
    hits = preference_hits(profile, units, prefs, assessor, fb.get("pref_weights", {}))
    flags = []
    if injection_fields or any(u.injection_flag for u in units):
        flags.append("injection_text_ignored")
    if N.date_contradictions(profile, assessor.as_of):
        flags.append("date_contradictions")
    if any(v.status == "not_met" for v in verdicts):
        bucket = "excluded"
    elif any(v.status == "unknown" for v in verdicts):
        bucket = "provisional"
    else:
        bucket = "qualified"
    rejected = fb.get("rejected", {})
    if profile.id in rejected:
        bucket = "excluded"
        flags.append("rejected_by_recruiter")
    strength = sum(v.strength for v in verdicts) / max(1, len(verdicts))
    wsum = sum(abs(h["weight"]) for h in hits) or 1.0
    pref = sum(h["weight"] for h in hits if h["hit"]) / wsum
    adj = 0.0
    for pen in fb.get("penalties", []):
        if _matches_penalty(profile, pen):
            adj -= 0.15
            flags.append(f"penalised: {pen}")
    score = round(0.7 * strength + 0.3 * pref + adj, 4)
    conf = sum(v.confidence for v in verdicts) / max(1, len(verdicts))
    conf -= 0.05 * sum(1 for f in flags if f in ("injection_text_ignored", "date_contradictions"))
    conf = max(0.05, min(1.0, conf))
    level = "high" if conf >= 0.75 else "medium" if conf >= 0.55 else "low"
    return CandidateAssessment(
        profile_id=profile.id, name=profile.name, verdicts=verdicts, preference_hits=hits, score=score,
        confidence=round(conf, 3), confidence_level=level, uncertainty=_uncertainty(verdicts, flags), flags=flags,
        rationale=_rationale(verdicts, hits, bucket), bucket=bucket, feedback_adjustment=round(adj, 4),
    )


def _matches_penalty(profile: Profile, text: str) -> bool:
    low = text.lower()
    jobs = _job_texts(profile)
    if re.search(r"service|consult|outsourc", low):
        return any(_cue(t, vocab.SERVICES_CUES) for t in jobs) and not any(_cue(t, vocab.PRODUCT_CUES) for t in jobs)
    skills = N.skills_in_text(text)
    return bool(skills) and any(N.mentions(t, skills) for t in jobs)


def sort_key(ca: dict | CandidateAssessment):
    d = ca if isinstance(ca, dict) else ca.model_dump()
    return (-d["score"], d["profile_id"])


def build_results(assessments: dict[str, dict]) -> dict[str, Any]:
    qual = sorted([a for a in assessments.values() if a["bucket"] == "qualified"], key=sort_key)
    prov = sorted([a for a in assessments.values() if a["bucket"] == "provisional"], key=sort_key)
    excl = [a for a in assessments.values() if a["bucket"] == "excluded"]
    reasons: dict[str, int] = {}
    for a in excl:
        for v in a["verdicts"]:
            if v["status"] == "not_met":
                key = f"{v['req_id']}:{v['reason_code']}"
                reasons[key] = reasons.get(key, 0) + 1
        if "rejected_by_recruiter" in a["flags"]:
            reasons["rejected_by_recruiter"] = reasons.get("rejected_by_recruiter", 0) + 1
    shortlist = []
    for rank, a in enumerate(qual[:SHORTLIST_MAX], 1):
        shortlist.append({"rank": rank, **a})
    return {
        "shortlist": shortlist,
        "also_qualified": [a["profile_id"] for a in qual[SHORTLIST_MAX:]],
        "provisional": prov,
        "excluded_count": len(excl),
        "excluded_reasons": dict(sorted(reasons.items(), key=lambda x: -x[1])),
        "excluded_ids": sorted(a["profile_id"] for a in excl),
    }


def confident_qualified(assessments: dict[str, dict]) -> int:
    return sum(1 for a in assessments.values() if a["bucket"] == "qualified" and a["confidence"] >= CONFIDENT)
