"""Structured trace events (OBS-01..04). Decisions are logged as short reasons, never chain-of-thought."""

from __future__ import annotations

import json
import time
from typing import Any

EVENT_TYPES = {"state_transition", "llm_call", "tool_call", "decision", "signal", "strategy_change", "guard",
               "fallback", "approval", "feedback", "error", "assessment"}
FORBIDDEN_KEYS = {"reasoning", "thinking", "chain_of_thought", "reasoning_content"}


def summarise(obj: Any, limit: int = 300) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (int, float, bool)):
        return obj
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str, ensure_ascii=False)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _scrub(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: _scrub(v) for k, v in d.items() if k not in FORBIDDEN_KEYS}
    if isinstance(d, list):
        return [_scrub(x) for x in d]
    return d


class Tracer:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.events: list[dict[str, Any]] = []
        self._flushed = 0

    def event(self, type: str, name: str, *, chooser: str | None = None, input: Any = None, output: Any = None,
              decision: Any = None, reason: str | None = None, tokens_in: int = 0, tokens_out: int = 0,
              cost_usd: float = 0.0, latency_ms: float = 0.0, error: str | None = None, **extra: Any) -> dict:
        assert type in EVENT_TYPES, type
        e = {
            "run_id": self.run_id, "ts": time.time(), "type": type, "name": name, "chooser": chooser,
            "input_summary": summarise(_scrub(input)), "output_summary": summarise(_scrub(output)),
            "decision": summarise(_scrub(decision), 500), "reason": (reason or "")[:200] or None,
            "tokens_in": int(tokens_in), "tokens_out": int(tokens_out), "cost_usd": round(float(cost_usd), 8),
            "latency_ms": round(float(latency_ms), 2), "error": error,
        }
        e.update(_scrub({k: v for k, v in extra.items()}))
        self.events.append(e)
        return e

    def drain(self) -> list[dict[str, Any]]:
        new = self.events[self._flushed:]
        self._flushed = len(self.events)
        return new

    def totals(self) -> dict[str, Any]:
        return totals(self.events)


def totals(events: list[dict[str, Any]]) -> dict[str, Any]:
    llm = [e for e in events if e["type"] == "llm_call"]
    return {
        "llm_calls": len(llm),
        "tokens_in": sum(e["tokens_in"] for e in llm),
        "tokens_out": sum(e["tokens_out"] for e in llm),
        "cost_usd": round(sum(e["cost_usd"] for e in llm), 8),
        "tool_calls": sum(1 for e in events if e["type"] == "tool_call"),
        "llm_latency_ms": round(sum(e["latency_ms"] for e in llm), 2),
        "fallbacks": sum(1 for e in events if e["type"] == "fallback"),
        "strategy_changes": sum(1 for e in events if e["type"] == "strategy_change"),
    }


def export_jsonl(events: list[dict[str, Any]], path) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
