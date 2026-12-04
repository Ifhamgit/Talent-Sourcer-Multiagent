"""Domain models (SPEC §5). Profiles are lenient: only `id` is mandatory (DATA-01)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------- input data


class Job(BaseModel):
    model_config = ConfigDict(extra="allow")
    company: str | None = None
    title: str | None = None
    start: str | None = None
    end: str | None = None
    description: str | None = None

    @field_validator("start", "end", "company", "title", "description", mode="before")
    @classmethod
    def _stringify(cls, v: Any) -> Any:
        return None if v is None else str(v)


class Profile(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str | None = None
    title: str | None = None
    city: str | None = None
    years_experience: float | None = None
    skills: list[str] = Field(default_factory=list)
    summary: str | None = None
    jobs: list[Job] = Field(default_factory=list)

    @field_validator("id", mode="before")
    @classmethod
    def _id_str(cls, v: Any) -> str:
        return str(v)

    @field_validator("skills", "jobs", mode="before")
    @classmethod
    def _none_to_list(cls, v: Any) -> Any:
        return [] if v is None else v

    @field_validator("years_experience", mode="before")
    @classmethod
    def _years(cls, v: Any) -> Any:
        if v in (None, ""):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None


class Brief(BaseModel):
    id: str
    text: str


# ---------------------------------------------------------------- brief understanding

ReqKind = Literal["must", "preference", "inferred", "unknown"]
ReqType = Literal["skill", "years", "location", "leadership", "domain", "title", "other"]


class Requirement(BaseModel):
    id: str
    kind: ReqKind
    type: ReqType
    text: str
    terms: list[str] = Field(default_factory=list)  # acceptable canonical values (any-of)
    params: dict[str, Any] = Field(default_factory=dict)  # strong, min/max years, min_team, cities, remote...
    source_span: str | None = None


class ClarifyingQuestion(BaseModel):
    id: str
    question: str
    targets: str  # which gap it resolves
    default: str  # assumption applied if skipped


class BriefSpec(BaseModel):
    requirements: list[Requirement] = Field(default_factory=list)
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    locked: bool = False
    version: int = 1

    def musts(self) -> list[Requirement]:
        return [r for r in self.requirements if r.kind == "must"]

    def preferences(self) -> list[Requirement]:
        return [r for r in self.requirements if r.kind in ("preference", "inferred")]

    def get(self, req_id: str) -> Requirement | None:
        return next((r for r in self.requirements if r.id == req_id), None)


# ---------------------------------------------------------------- evidence

ContextType = Literal["job_description", "job_title", "summary", "skills_list", "profile_title"]


class EvidenceUnit(BaseModel):
    unit_id: str
    profile_id: str
    source_path: str
    context_type: ContextType
    text: str
    start: str | None = None
    end: str | None = None
    job_index: int | None = None
    company: str | None = None
    dates_valid: bool = True
    injection_flag: bool = False


class EvidenceRef(BaseModel):
    unit_id: str
    source_path: str
    quote: str
    company: str | None = None
    start: str | None = None
    end: str | None = None
    score: float | None = None


Status = Literal["met", "not_met", "unknown"]


class Verdict(BaseModel):
    req_id: str
    requirement: str
    status: Status
    reason_code: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: float = 0.5
    strength: float = 0.0
    note: str | None = None
    decided_by: Literal["rule", "scorer", "llm", "keyword"] = "scorer"


Bucket = Literal["qualified", "provisional", "excluded", "unassessable"]


class CandidateAssessment(BaseModel):
    profile_id: str
    name: str | None = None  # display only; never a ranking feature (RANK-05)
    verdicts: list[Verdict] = Field(default_factory=list)
    preference_hits: list[dict[str, Any]] = Field(default_factory=list)
    score: float = 0.0
    confidence: float = 0.0
    confidence_level: Literal["high", "medium", "low"] = "low"
    uncertainty: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    rationale: str = ""
    bucket: Bucket = "excluded"
    feedback_adjustment: float = 0.0

    def unknown_musts(self) -> list[str]:
        return [v.req_id for v in self.verdicts if v.status == "unknown"]

    def failed_musts(self) -> list[str]:
        return [v.req_id for v in self.verdicts if v.status == "not_met"]
