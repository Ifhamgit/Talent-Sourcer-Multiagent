"""HTTP API (API-01..08): start, inspect, clarify, refine, approve/reject, scenarios, results, trace.

    python -m hiresense.api            # uvicorn on 127.0.0.1:8000 (docs at /docs)

Mutating calls accept an `Idempotency-Key` header: same key + same body -> the stored response, nothing re-executed;
same key + different body -> 409 (STATE-04). All errors share one shape: {"error_code", "message"}.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import safety
from .config import settings
from .corpus import Corpus
from .gateway import MCPGateway, ToolError, stdio_target
from .mcp_server import build_server
from .service import RunService, ServiceError
from .store import Store
from .trace import totals

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


# ---------------------------------------------------------------- request models
class BudgetsIn(BaseModel):
    max_steps: int | None = Field(default=None, ge=1, le=50)
    max_llm_calls: int | None = Field(default=None, ge=0, le=100)
    max_tokens: int | None = Field(default=None, ge=0, le=500_000)
    max_cost_usd: float | None = Field(default=None, ge=0, le=5)
    max_wall_s: float | None = Field(default=None, ge=1, le=900)


class CreateRun(BaseModel):
    brief_id: str | None = Field(default=None, pattern=ID_PATTERN)
    brief_text: str | None = Field(default=None, min_length=1, max_length=safety.MAX_BRIEF_CHARS)
    variant: Literal["improved", "baseline"] = "improved"
    budgets: BudgetsIn | None = None


class Clarify(BaseModel):
    answers: dict[str, str] | None = None
    skip: bool = False

    @field_validator("answers")
    @classmethod
    def _short(cls, v):
        if v and any(len(x) > 1000 for x in v.values()):
            raise ValueError("answers must be <= 1000 characters")
        return v


class FeedbackItem(BaseModel):
    type: Literal["reject_candidate", "boost_preference", "add_preference", "penalise_signal"]
    profile_id: str | None = Field(default=None, pattern=ID_PATTERN)
    req_id: str | None = Field(default=None, max_length=64)
    text: str | None = Field(default=None, max_length=300)
    reason: str | None = Field(default=None, max_length=300)
    weight: float | None = Field(default=None, ge=-5, le=5)


class RequirementChange(BaseModel):
    req_id: str | None = Field(default=None, max_length=64)
    action: Literal["remove", "modify", "add"]
    terms: list[str] | None = None
    term: str | None = Field(default=None, max_length=64)
    kind: Literal["must", "preference"] = "must"
    params: dict[str, Any] | None = None


class Refine(BaseModel):
    feedback: list[FeedbackItem] = Field(default_factory=list, max_length=50)
    requirement_changes: list[RequirementChange] = Field(default_factory=list, max_length=10)
    expected_version: int | None = None


class Decide(BaseModel):
    target: Literal["shortlist", "proposal"]
    approver: str = Field(min_length=1, max_length=100)
    proposal_id: str | None = Field(default=None, pattern=ID_PATTERN)
    reason: str | None = Field(default=None, max_length=500)
    expected_version: int | None = None


# ---------------------------------------------------------------- views
def run_view(run: dict) -> dict:
    spec = run.get("spec") or {}
    agent = run.get("agent") or {}
    return {
        "run_id": run["run_id"], "state": run["state"], "version": run["version"], "variant": run["variant"],
        "llm_mode": run.get("llm_mode"), "brief": run["brief"], "spec": spec,
        "pending_questions": spec.get("clarifying_questions", []) if run["state"] == "awaiting_clarification" else [],
        "pending_proposal": run.get("pending_proposal"),
        "shortlist_version": run["shortlist_version"],
        "shortlist_ids": [e["profile_id"] for e in run.get("shortlist", [])],
        "provisional_ids": [p["profile_id"] for p in run.get("provisional", [])],
        "stop_reason": agent.get("stop_reason"), "flags": agent.get("flags", []),
        "strategy_history": agent.get("strategy_history", []), "searches": agent.get("searches", []),
        "budget_usage": run.get("budget_usage"), "saved": run.get("saved"), "approvals": run.get("approvals", []),
        "proposals": run.get("proposals", []), "error": run.get("error"),
        "created_at": run["created_at"], "updated_at": run["updated_at"],
    }


def results_view(run: dict, events: list[dict]) -> dict:
    res = run.get("results") or {}
    return {"run_id": run["run_id"], "state": run["state"], "shortlist_version": run["shortlist_version"],
            "spec_version": (run.get("spec") or {}).get("version"), "shortlist": res.get("shortlist", []),
            "also_qualified": res.get("also_qualified", []), "provisional": res.get("provisional", []),
            "excluded_count": res.get("excluded_count", 0), "excluded_reasons": res.get("excluded_reasons", {}),
            "unassessable": res.get("unassessable", []), "stop_reason": res.get("stop_reason"),
            "flags": res.get("flags", []), "feedback_diff": run.get("last_diff"), "scenarios": run.get("scenarios"),
            "assumptions": (run.get("spec") or {}).get("assumptions", []), "saved": run.get("saved"),
            "totals": totals(events)}


# ---------------------------------------------------------------- app
def create_app(service: RunService | None = None, db_path: Path | None = None, corpus: Corpus | None = None) -> FastAPI:
    holder: dict[str, Any] = {}

    def build() -> RunService:
        s = settings()
        db = Path(db_path or s.db_path)
        corp = corpus if corpus is not None else Corpus.load()
        if s.mcp_transport == "stdio":
            env = {"HIRESENSE_DB": str(db), "HIRESENSE_DATA_DIR": str(s.data_dir), "HIRESENSE_EMBEDDER": s.embedder}
            gw = MCPGateway(stdio_target(env))
        else:
            gw = MCPGateway(build_server(corpus=corp, db_path=db))
        holder["gw"] = gw
        return RunService(gw, Store(db))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if "gw" in holder:
            holder["gw"].close()

    app = FastAPI(title="HireSense agentic shortlist API", version="0.1.0", lifespan=lifespan)
    app.state.service = service

    def svc() -> RunService:
        if app.state.service is None:
            app.state.service = build()
        return app.state.service

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > safety.MAX_BODY_BYTES:
            return JSONResponse(status_code=413, content={"error_code": "payload_too_large",
                                                          "message": f"body exceeds {safety.MAX_BODY_BYTES} bytes"})
        return await call_next(request)

    @app.exception_handler(ServiceError)
    async def _svc_err(_req, exc: ServiceError):
        return JSONResponse(status_code=exc.status, content={"error_code": exc.code, "message": exc.message})

    @app.exception_handler(RequestValidationError)
    async def _val_err(_req, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors())[:500]
        return JSONResponse(status_code=422, content={"error_code": "validation_error", "message": msg or "invalid request"})

    @app.exception_handler(ToolError)
    async def _tool_err(_req, exc: ToolError):
        return JSONResponse(status_code=503, headers={"Retry-After": "5"},
                            content={"error_code": f"tool_{exc.code}", "message": exc.message[:300]})

    @app.exception_handler(Exception)
    async def _internal(_req, exc: Exception):
        return JSONResponse(status_code=500, content={"error_code": "internal_error", "message": type(exc).__name__})

    def check_id(run_id: str) -> None:
        if not safety.valid_id(run_id):
            raise ServiceError(404, "run_not_found", "invalid run id")

    def idempotent(key: str | None, scope: str, body: Any, fn, status: int = 200):
        if not key:
            return JSONResponse(status_code=status, content=fn())
        if len(key) > 200:
            raise ServiceError(422, "validation_error", "Idempotency-Key too long")
        st = svc().store
        h = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        prev = st.idem_get(key, scope)
        if prev:
            if prev["request_hash"] != h:
                raise ServiceError(409, "idempotency_key_reused", "same Idempotency-Key with a different request body")
            return JSONResponse(status_code=prev["status_code"], content=json.loads(prev["response"]),
                                headers={"Idempotent-Replay": "true"})
        out = fn()
        st.idem_put(key, scope, h, status, out)
        return JSONResponse(status_code=status, content=out)

    @app.post("/runs", status_code=201)
    def create_run(body: CreateRun, idempotency_key: str | None = Header(default=None)):
        if not body.brief_id and not body.brief_text:
            raise ServiceError(422, "validation_error", "provide brief_id or brief_text")
        budgets = {k: v for k, v in (body.budgets.model_dump() if body.budgets else {}).items() if v is not None}
        return idempotent(idempotency_key, "POST /runs", body.model_dump(),
                          lambda: run_view(svc().create(body.brief_id, body.brief_text, body.variant, budgets)), 201)

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        check_id(run_id)
        return run_view(svc().get(run_id))

    @app.post("/runs/{run_id}/clarify")
    def clarify(run_id: str, body: Clarify, idempotency_key: str | None = Header(default=None)):
        check_id(run_id)
        return idempotent(idempotency_key, f"clarify {run_id}", body.model_dump(),
                          lambda: run_view(svc().clarify(run_id, body.answers, body.skip)))

    @app.post("/runs/{run_id}/refine")
    def refine(run_id: str, body: Refine, idempotency_key: str | None = Header(default=None)):
        check_id(run_id)

        def go():
            run = svc().refine(run_id, [f.model_dump(exclude_none=True) for f in body.feedback],
                               [c.model_dump(exclude_none=True) for c in body.requirement_changes], body.expected_version)
            return {**run_view(run), "feedback_diff": run.get("last_diff")}
        return idempotent(idempotency_key, f"refine {run_id}", body.model_dump(), go)

    @app.post("/runs/{run_id}/approve")
    def approve(run_id: str, body: Decide, idempotency_key: str | None = Header(default=None)):
        check_id(run_id)
        return idempotent(idempotency_key, f"approve {run_id}", body.model_dump(),
                          lambda: run_view(svc().approve(run_id, body.target, body.approver, body.proposal_id,
                                                         body.expected_version)))

    @app.post("/runs/{run_id}/reject")
    def reject(run_id: str, body: Decide, idempotency_key: str | None = Header(default=None)):
        check_id(run_id)
        return idempotent(idempotency_key, f"reject {run_id}", body.model_dump(),
                          lambda: run_view(svc().reject(run_id, body.target, body.approver, body.reason or "",
                                                        body.proposal_id, body.expected_version)))

    @app.post("/runs/{run_id}/scenarios")
    def scenarios(run_id: str, idempotency_key: str | None = Header(default=None)):
        check_id(run_id)
        return idempotent(idempotency_key, f"scenarios {run_id}", {}, lambda: svc().scenarios(run_id)["scenarios"])

    @app.get("/runs/{run_id}/results")
    def results(run_id: str):
        check_id(run_id)
        s = svc()
        run = s.get(run_id)
        return results_view(run, s.store.events(run_id))

    @app.get("/runs/{run_id}/trace")
    def trace(run_id: str):
        check_id(run_id)
        s = svc()
        ev = s.trace(run_id)
        return {"run_id": run_id, "events": ev, "totals": totals(ev)}

    return app


app = create_app()


def main() -> None:
    import uvicorn
    uvicorn.run("hiresense.api:app", host=os.environ.get("HIRESENSE_HOST", "127.0.0.1"),
                port=int(os.environ.get("HIRESENSE_PORT", "8000")))


if __name__ == "__main__":
    main()
