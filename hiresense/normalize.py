"""Normalisation: dates, experience, canonical skills and cities (DATA-03, A-01, A-02, BRIEF-06)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from . import vocab
from .models import Job, Profile

Month = tuple[int, int]
_MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


# ---------------------------------------------------------------- dates


def parse_month(value: object) -> Month | None:
    """'YYYY-MM' -> (year, month). Anything else -> None, never an exception."""
    if not isinstance(value, str):
        return None
    m = _MONTH_RE.match(value.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def months_between(start: Month, end: Month) -> int:
    """Inclusive month count: 2020-01..2020-12 == 12."""
    return (end[0] - start[0]) * 12 + (end[1] - start[1]) + 1


def month_index(m: Month) -> int:
    return m[0] * 12 + (m[1] - 1)


def fmt_month(m: Month | None) -> str | None:
    return None if m is None else f"{m[0]:04d}-{m[1]:02d}"


@dataclass(frozen=True)
class JobSpan:
    start: Month | None
    end: Month | None
    valid: bool
    problem: str | None = None

    @property
    def months(self) -> int:
        if not self.valid or self.start is None or self.end is None:
            return 0
        return months_between(self.start, self.end)


def job_span(job: Job, as_of: Month) -> JobSpan:
    start = parse_month(job.start)
    end = as_of if job.end is None else parse_month(job.end)
    if job.start is None and job.end is None:
        return JobSpan(None, None, False, "no_dates")
    if start is None or (job.end is not None and end is None):
        return JobSpan(start, end, False, "unparseable")
    if month_index(start) > month_index(as_of):
        return JobSpan(start, end, False, "future_start")
    if month_index(end) > month_index(as_of):
        return JobSpan(start, end, False, "future_end")
    if month_index(end) < month_index(start):
        return JobSpan(start, end, False, "end_before_start")
    return JobSpan(start, end, True)


def date_contradictions(profile: Profile, as_of: Month) -> list[int]:
    """Indexes of jobs whose dates are present but invalid (missing dates are not contradictions)."""
    out = []
    for i, job in enumerate(profile.jobs):
        span = job_span(job, as_of)
        if not span.valid and span.problem != "no_dates":
            out.append(i)
    return out


def computed_months(profile: Profile, as_of: Month) -> int:
    """Total experience from valid job intervals, overlaps merged (A-02)."""
    intervals = []
    for job in profile.jobs:
        span = job_span(job, as_of)
        if span.valid:
            intervals.append((month_index(span.start), month_index(span.end)))
    if not intervals:
        return 0
    intervals.sort()
    total, cur_s, cur_e = 0, *intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e + 1:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s + 1
            cur_s, cur_e = s, e
    total += cur_e - cur_s + 1
    return total


def has_valid_jobs(profile: Profile, as_of: Month) -> bool:
    return any(job_span(j, as_of).valid for j in profile.jobs)


# ---------------------------------------------------------------- cities

@lru_cache(maxsize=1)
def _city_index() -> dict[str, str]:
    idx = {}
    for canon, (aliases, _country) in vocab.CITIES.items():
        for a in [canon, *aliases]:
            idx[a.lower()] = canon
    return idx


def canonical_city(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"\s+", " ", str(raw)).strip().lower()
    if not s:
        return None
    idx = _city_index()
    if s in idx:
        return idx[s]
    head = s.split(",")[0].strip()
    if head in idx:
        return idx[head]
    for alias, canon in idx.items():  # "Remote - Bengaluru" style
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", s) and len(alias) > 3:
            return canon
    return head


def city_country(canon: str | None) -> str | None:
    if canon is None:
        return None
    entry = vocab.CITIES.get(canon)
    return entry[1] if entry else None


def cities_in_text(text: str) -> list[str]:
    found = []
    low = text.lower()
    for canon, (aliases, _c) in vocab.CITIES.items():
        for a in [canon, *aliases]:
            if len(a) <= 2:
                continue
            if re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", low):
                if canon not in found:
                    found.append(canon)
                break
    return found


# ---------------------------------------------------------------- skills


def _alias_pattern(alias: str) -> str:
    esc = re.escape(alias.lower())
    # word-ish boundaries that also work for c++, c#, .net
    return rf"(?<![a-z0-9+#.]){esc}(?![a-z0-9+#])"


@lru_cache(maxsize=1)
def _skill_patterns() -> list[tuple[str, str, re.Pattern]]:
    pats = []
    for canon, aliases in {**vocab.SKILLS, **vocab.CAPABILITIES}.items():
        for a in sorted(set([*aliases]), key=len, reverse=True):
            pats.append((canon, a, re.compile(_alias_pattern(a))))
    return pats


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    idx = {}
    for canon, aliases in vocab.SKILLS.items():
        idx[canon] = canon
        for a in aliases:
            idx[a.lower()] = canon
    for canon, phrases in vocab.CAPABILITIES.items():
        idx.setdefault(canon, canon)
        idx.setdefault(canon.replace("_", " "), canon)
        for p in phrases:
            idx.setdefault(p.lower(), canon)
    return idx


def canonical_skill(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"\s+", " ", str(raw)).strip().lower()
    if not s:
        return None
    idx = _alias_index()
    if s in idx:
        return idx[s]
    found = skills_in_text(s)
    return found[0] if found else s


def skills_in_text(text: str, include_capabilities: bool = True) -> list[str]:
    """Canonical skills mentioned in free text (word-boundary aware; JavaScript is not Java)."""
    if not text:
        return []
    low = text.lower()
    found: list[str] = []
    for canon, _alias, pat in _skill_patterns():
        if not include_capabilities and canon in vocab.CAPABILITIES:
            continue
        if canon not in found and pat.search(low):
            found.append(canon)
    for canon, aliases in vocab.CASE_SENSITIVE_ALIASES.items():
        for a in aliases:
            if canon not in found and re.search(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9+#])", text):
                found.append(canon)
    return found


def alias_spans(text: str, canon: str) -> list[tuple[int, int]]:
    """Character spans in `text` where an alias of `canon` appears."""
    low = text.lower()
    aliases = vocab.SKILLS.get(canon) or vocab.CAPABILITIES.get(canon) or [canon.replace("_", " ")]
    spans = []
    for a in sorted(set([canon.replace("_", " "), *aliases]), key=len, reverse=True):
        for m in re.finditer(_alias_pattern(a), low):
            spans.append((m.start(), m.end()))
    for a in vocab.CASE_SENSITIVE_ALIASES.get(canon, []):
        for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9+#])", text):
            spans.append((m.start(), m.end()))
    return sorted(set(spans))


def mentions(text: str, terms: list[str]) -> bool:
    return any(alias_spans(text, t) for t in terms)


def synonyms(canon: str) -> list[str]:
    """Same-meaning surface forms. Safe for must-haves."""
    canon = canonical_skill(canon) or canon
    aliases = vocab.SKILLS.get(canon) or vocab.CAPABILITIES.get(canon) or []
    return sorted(set([canon.replace("_", " "), *[a.lower() for a in aliases]]))


def adjacent(canon: str) -> list[str]:
    """Related-but-different skills. Changes meaning: preferences or approved proposals only."""
    return list(vocab.ADJACENT.get(canon, []))


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", (text or "").lower())
