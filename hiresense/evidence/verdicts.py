"""Per-requirement verdicts (EVID-02..11): the scorer judges skill evidence; transparent rules decide recency, dates,
years, location and leadership. Precedence for skills follows eval/labels/RUBRIC.md §1 rule 7.

Every met/not_met verdict that rests on text carries exact quotes (EvidenceRef.quote is a substring of the field at
source_path) because quotes are copied from evidence units, never generated.
"""

from __future__ import annotations

import re

from .. import normalize as N
from .. import vocab
from ..config import settings
from ..embed import get_embedder
from ..models import EvidenceRef, EvidenceUnit, Profile, Requirement, Verdict
from .features import feature_matrix, has_strong_depth, lexical, unit_months, weak_flag
from .scorer import load_scorer
from .units import extract_units

WORK = ("job_description", "job_title")
CLAIM = ("skills_list", "summary", "profile_title")

_NUM = r"(\d{1,3}|" + "|".join(vocab.NUMBER_WORDS) + r")"
_TEAM_RX = [
    re.compile(rf"\b(?:team|squad|group|org(?:anisation|anization)?) of (?:about |around |up to )?{_NUM}\b", re.I),
    re.compile(rf"\b(?:led|managed|mentored|headed|leading|managing|grew)\s+(?:a\s+)?(?:team\s+of\s+)?{_NUM}\s+"
               rf"(?:\w+\s+)?(?:engineers|developers|people|reports|analysts|scientists|members)\b", re.I),
]
_LEAD_RX = re.compile(r"\b(?:" + "|".join(re.escape(c) for c in vocab.LEADERSHIP_CUES) + r")", re.I)


def _num(tok: str) -> int:
    return int(tok) if tok.isdigit() else vocab.NUMBER_WORDS[tok.lower()]


def team_sizes(text: str) -> list[int]:
    out = []
    for rx in _TEAM_RX:
        for m in rx.finditer(text or ""):
            n = _num(m.group(1))
            if n not in out:
                out.append(n)
    return out


def _ref(u: EvidenceUnit, score: float | None = None) -> EvidenceRef:
    return EvidenceRef(unit_id=u.unit_id, source_path=u.source_path, quote=u.text, company=u.company,
                       start=u.start, end=u.end, score=None if score is None else round(float(score), 3))


def _has_information(profile: Profile, units: list[EvidenceUnit]) -> bool:
    """Rubric rule 5: a non-empty skills list, or a job description of >= 8 words (injected text excluded)."""
    if any(isinstance(s, str) and s.strip() for s in profile.skills):
        return True
    for j, job in enumerate(profile.jobs):
        clean = [u.text for u in units if u.job_index == j and u.context_type == "job_description" and not u.injection_flag]
        if len(" ".join(clean).split()) >= 8:
            return True
    return False


class Assessor:
    def __init__(self, scorer=None, embedder=None):
        self.cfg = settings()
        self.embedder = embedder or get_embedder()
        self.scorer = scorer or load_scorer(self.embedder.name)
        self.as_of = self.cfg.as_of
        self.stale_idx = N.month_index(self.cfg.stale_before)

    def units(self, profile: Profile) -> list[EvidenceUnit]:
        return extract_units(profile, self.as_of)

    # ------------------------------------------------------------------ dispatch
    def verdict(self, profile: Profile, req: Requirement, units: list[EvidenceUnit] | None = None) -> Verdict:
        units = self.units(profile) if units is None else units
        if req.type == "years":
            return self.years_verdict(profile, req)
        if req.type == "location":
            return self.location_verdict(profile, req)
        if req.type == "leadership":
            return self.leadership_verdict(profile, req, units)
        return self.skill_verdict(profile, req, units)

    # ------------------------------------------------------------------ skills
    def _is_stale(self, u: EvidenceUnit) -> bool:
        end = self.as_of if u.end is None else N.parse_month(u.end)
        return end is not None and N.month_index(end) < self.stale_idx

    def score_units(self, req: Requirement, units: list[EvidenceUnit]) -> list[tuple[EvidenceUnit, float]]:
        cand = [u for u in units if not u.injection_flag]
        if not cand:
            return []
        p = self.scorer.predict(feature_matrix(req, cand, self.embedder, self.as_of).astype(float))
        return list(zip(cand, p))

    def skill_verdict(self, profile: Profile, req: Requirement, units: list[EvidenceUnit]) -> Verdict:
        tau, gray = self.scorer.tau_met, self.scorer.tau_gray
        strong = bool(req.params.get("strong"))
        scored = self.score_units(req, units)
        work = [(u, p) for u, p in scored if u.context_type in WORK]
        genuine = sorted([(u, p) for u, p in work if p >= tau], key=lambda x: -x[1])
        base = dict(req_id=req.id, requirement=req.text, decided_by="scorer")
        if genuine:
            valid = [(u, p) for u, p in genuine if u.dates_valid]
            recent = [(u, p) for u, p in valid if not self._is_stale(u)]
            if recent:
                jobs = {u.job_index: unit_months(u, self.as_of) for u, _ in valid}
                months = sum(jobs.values())
                deep = any(has_strong_depth(u.text) for u, _ in valid)
                top = recent[0][1]
                # strength: confidence x recency x depth-of-tenure (more months of evidence -> stronger)
                tenure = 0.6 + 0.4 * min(months, 60) / 60
                strength = min(1.0, top * (1.0 if recent[0][0].end is None else 0.85) * tenure + (0.05 if deep else 0.0))
                refs = [_ref(u, p) for u, p in recent[:3]]
                if strong and not (deep or months >= 24):
                    return Verdict(**base, status="unknown", reason_code="shallow", evidence=refs, confidence=0.5,
                                   strength=strength * 0.6, note=f"{months} months of evidence, no depth signal")
                return Verdict(**base, status="met", reason_code="strong_depth" if (strong and deep) else "work_evidence",
                               evidence=refs, confidence=round(float(top), 3), strength=round(strength, 3),
                               note=f"{months} months across {len(jobs)} job(s)")
            if valid:
                last = max(valid, key=lambda x: N.month_index(N.parse_month(x[0].end) or (0, 1)))[0]
                return Verdict(**base, status="not_met", reason_code="stale", evidence=[_ref(u, p) for u, p in valid[:2]],
                               confidence=0.85, note=f"last used {last.end}")
            return Verdict(**base, status="unknown", reason_code="contradiction",
                           evidence=[_ref(u, p) for u, p in genuine[:2]], confidence=0.5,
                           note="only evidence is in a job with invalid dates")
        grayzone = sorted([(u, p) for u, p in work if gray <= p < tau], key=lambda x: -x[1])
        if grayzone:
            return Verdict(**base, status="unknown", reason_code="weak_evidence",
                           evidence=[_ref(u, p) for u, p in grayzone[:2]], confidence=0.4)
        lex_work = [(u, p) for u, p in work if lexical(req, u.text)]
        if lex_work:
            return Verdict(**base, status="not_met", reason_code="misleading",
                           evidence=[_ref(u, p) for u, p in lex_work[:2]], confidence=0.75)
        claims = [u for u in units if u.context_type in CLAIM and not u.injection_flag and lexical(req, u.text)]
        if claims:
            return Verdict(**base, status="unknown", reason_code="unsupported_claim", evidence=[_ref(claims[0])],
                           confidence=0.5, note="claimed but no work evidence")
        if _has_information(profile, units):
            return Verdict(**base, status="not_met", reason_code="absent", confidence=0.7)
        return Verdict(**base, status="unknown", reason_code="missing_data", confidence=0.3)

    # ------------------------------------------------------------------ years (EVID-07)
    def years_verdict(self, profile: Profile, req: Requirement) -> Verdict:
        lo, hi = req.params.get("min"), req.params.get("max")
        tol = self.cfg.year_tolerance
        base = dict(req_id=req.id, requirement=req.text, decided_by="rule")

        def passes(y: float) -> bool:
            return (lo is None or y >= lo - tol) and (hi is None or y <= hi + tol)

        def borderline(y: float) -> bool:
            return passes(y) and ((lo is not None and y < lo) or (hi is not None and y > hi))

        claimed = profile.years_experience
        if N.has_valid_jobs(profile, self.as_of):
            cy = N.computed_months(profile, self.as_of) / 12.0
            ok = passes(cy)
            has_bad = bool(N.date_contradictions(profile, self.as_of))
            note = f"{cy:.1f} years from job history"
            if claimed is not None:
                note += f"; claims {claimed:g}"
                if (abs(claimed - cy) > 2 or has_bad) and passes(claimed) != ok:
                    return Verdict(**base, status="unknown", reason_code="contradiction", confidence=0.4,
                                   note=note + " (disagree on the requirement)")
            if borderline(cy):
                note += " (borderline, within tolerance)"
            ev = [EvidenceRef(unit_id=f"{profile.id}:jobs[{i}].start", source_path=f"jobs[{i}].start", quote=j.start,
                              company=j.company, start=j.start, end=j.end)
                  for i, j in enumerate(profile.jobs) if N.job_span(j, self.as_of).valid][:3]
            if ok:
                return Verdict(**base, status="met", reason_code="work_evidence", evidence=ev, confidence=0.95, strength=1.0, note=note)
            return Verdict(**base, status="not_met", reason_code="out_of_range", evidence=ev, confidence=0.95, note=note)
        if claimed is not None:
            note = f"self-reported {claimed:g} years; no dated job history"
            if borderline(claimed):
                note += " (borderline)"
            st = "met" if passes(claimed) else "not_met"
            ev = [EvidenceRef(unit_id=f"{profile.id}:years_experience", source_path="years_experience", quote=f"{claimed:g}")]
            return Verdict(**base, status=st, reason_code="self_reported", confidence=0.6, evidence=ev,
                           strength=0.6 if st == "met" else 0.0, note=note)
        return Verdict(**base, status="unknown", reason_code="missing_data", confidence=0.3)

    # ------------------------------------------------------------------ location (EVID-08)
    def location_verdict(self, profile: Profile, req: Requirement) -> Verdict:
        cities = {N.canonical_city(c) for c in req.params.get("cities") or []}
        country = req.params.get("remote_country")
        base = dict(req_id=req.id, requirement=req.text, decided_by="rule")
        city = N.canonical_city(profile.city)
        if city is None:
            return Verdict(**base, status="unknown", reason_code="missing_data", confidence=0.3)
        ev = [EvidenceRef(unit_id=f"{profile.id}:city", source_path="city", quote=profile.city)]
        if city in cities or (country and N.city_country(city) == country):
            return Verdict(**base, status="met", reason_code="work_evidence", evidence=ev, confidence=0.95, strength=1.0)
        return Verdict(**base, status="not_met", reason_code="wrong_city", evidence=ev, confidence=0.95)

    # ------------------------------------------------------------------ leadership (EVID-09)
    def leadership_verdict(self, profile: Profile, req: Requirement, units: list[EvidenceUnit]) -> Verdict:
        need = int(req.params.get("min_team") or 1)
        base = dict(req_id=req.id, requirement=req.text, decided_by="rule")
        cues = [u for u in units if u.context_type in WORK and not u.injection_flag
                and (_LEAD_RX.search(u.text) or team_sizes(u.text))]
        valid = [u for u in cues if u.dates_valid]
        sized = [(u, max(team_sizes(u.text))) for u in valid if team_sizes(u.text)]
        if any(n >= need for _, n in sized):
            u, n = max(sized, key=lambda x: x[1])
            return Verdict(**base, status="met", reason_code="work_evidence", evidence=[_ref(u)], confidence=0.9,
                           strength=1.0, note=f"team of {n}")
        if sized:
            u, n = max(sized, key=lambda x: x[1])
            return Verdict(**base, status="not_met", reason_code="out_of_range", evidence=[_ref(u)], confidence=0.85,
                           note=f"largest team {n} < {need}")
        if valid:
            return Verdict(**base, status="unknown", reason_code="no_team_size", evidence=[_ref(valid[0])], confidence=0.5)
        if cues:
            return Verdict(**base, status="unknown", reason_code="contradiction", evidence=[_ref(cues[0])], confidence=0.4)
        if _has_information(profile, units):
            return Verdict(**base, status="not_met", reason_code="absent", confidence=0.7)
        return Verdict(**base, status="unknown", reason_code="missing_data", confidence=0.3)


def keyword_verdict(profile: Profile, req: Requirement) -> Verdict:
    """Baseline (AI-04): met if any alias appears anywhere in the profile; otherwise not_met. No context, no dates."""
    from ..corpus import profile_text

    hit = N.mentions(profile_text(profile), req.terms or [req.text])
    return Verdict(req_id=req.id, requirement=req.text, status="met" if hit else "not_met",
                   reason_code="keyword", decided_by="keyword", confidence=1.0 if hit else 0.0)


def weak(text: str) -> bool:  # re-export for callers
    return weak_flag(text)
