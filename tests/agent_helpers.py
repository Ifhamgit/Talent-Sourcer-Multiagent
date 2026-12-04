"""Helpers to run the agent over the in-memory MCP server."""

from __future__ import annotations

import json
from functools import lru_cache

from conftest import DATA, ROOT

from hiresense.agent.brief import apply_answers, parse_brief_rules
from hiresense.agent.loop import SearchAgent, initial_state
from hiresense.budget import Budget
from hiresense.config import Budgets
from hiresense.corpus import Corpus
from hiresense.evidence.verdicts import Assessor
from hiresense.gateway import MCPGateway
from hiresense.mcp_server import build_server
from hiresense.ranking import build_results
from hiresense.trace import Tracer

BRIEFS = {b["id"]: b["text"] for b in json.loads((DATA / "briefs.json").read_text(encoding="utf-8"))}
GOLD = json.loads((ROOT / "eval/labels/gold_requirements.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def corpus() -> Corpus:
    return Corpus.load()


@lru_cache(maxsize=1)
def assessor() -> Assessor:
    return Assessor()


def gateway(db_path, corp=None) -> MCPGateway:
    return MCPGateway(build_server(corpus=corp if corp is not None else corpus(), db_path=db_path))


def spec_for(bid: str):
    spec = parse_brief_rules(BRIEFS[bid])
    if spec.clarifying_questions:
        spec = apply_answers(spec, {q.id: GOLD["b2"]["scripted_answers"][q.targets] for q in spec.clarifying_questions})
    return spec


def run_agent(gw, spec, *, planner=None, llm=None, budgets: Budgets | None = None, allow_proposals=True, state=None):
    tr = Tracer("test")
    bud = Budget(budgets or Budgets())
    agent = SearchAgent(gw, assessor(), tr, bud, llm=llm, planner=planner, allow_proposals=allow_proposals,
                        retry_sleep=0.0)
    st = agent.run(spec, state or initial_state(spec))
    return st, tr, bud, build_results(st["assessments"]), agent
