"""Evidence units: one sentence or field of a profile, with exact text, source path, context and dates (EVID-01)."""

from __future__ import annotations

from ..models import EvidenceUnit, Profile
from ..normalize import Month, fmt_month, job_span
from ..safety import detect_injection, sentences

MAX_UNITS = 400  # bounds work on pathological profiles (T-EDGE-13)
MAX_UNIT_CHARS = 600


def _split(text: str) -> list[str]:
    out = []
    for s, e in sentences(text):
        piece = text[s:e]
        while len(piece) > MAX_UNIT_CHARS:  # very long run-on sentence: hard-wrap at a word boundary
            cut = piece.rfind(" ", 0, MAX_UNIT_CHARS)
            cut = cut if cut > 0 else MAX_UNIT_CHARS
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            out.append(piece)
    return out


def extract_units(profile: Profile, as_of: Month) -> list[EvidenceUnit]:
    pid = profile.id
    units: list[EvidenceUnit] = []

    def add(path: str, ctx: str, text: str, **kw) -> None:
        if len(units) >= MAX_UNITS or not text or not text.strip():
            return
        units.append(EvidenceUnit(
            unit_id=f"{pid}:{len(units)}", profile_id=pid, source_path=path, context_type=ctx, text=text,
            injection_flag=bool(detect_injection(text)), **kw,
        ))

    if profile.title:
        add("title", "profile_title", profile.title.strip())
    for sent in _split(profile.summary or ""):
        add("summary", "summary", sent)
    for i, skill in enumerate(profile.skills):
        if isinstance(skill, str) and skill.strip():
            add(f"skills[{i}]", "skills_list", skill.strip())
    for i, job in enumerate(profile.jobs):
        span = job_span(job, as_of)
        meta = dict(start=fmt_month(span.start), end=None if job.end is None else fmt_month(span.end),
                    job_index=i, company=job.company, dates_valid=span.valid)
        if job.end is not None and span.end is None:
            meta["end"] = job.end
        if span.start is None and job.start is not None:
            meta["start"] = job.start
        if job.title and job.title.strip():
            add(f"jobs[{i}].title", "job_title", job.title.strip(), **meta)
        for sent in _split(job.description or ""):
            add(f"jobs[{i}].description", "job_description", sent, **meta)
    return units
