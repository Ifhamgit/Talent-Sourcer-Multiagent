"""Per-run budgets (AGENT-08): steps, LLM calls, tokens, cost, wall time. Checked BEFORE each step/call."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Budgets


class BudgetExceeded(Exception):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"budget exceeded: {kind} {detail}".strip())
        self.kind = kind


@dataclass
class Budget:
    limits: Budgets = field(default_factory=Budgets)
    steps: int = 0
    llm_calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    started: float = field(default_factory=time.monotonic)
    clock: object = time.monotonic

    def elapsed(self) -> float:
        return self.clock() - self.started

    def _wall(self) -> None:
        if self.elapsed() >= self.limits.max_wall_s:
            raise BudgetExceeded("wall_time", f"{self.elapsed():.1f}s")

    def check_step(self) -> None:
        if self.steps >= self.limits.max_steps:
            raise BudgetExceeded("steps", str(self.steps))
        self._wall()

    def check_llm(self) -> None:
        if self.llm_calls >= self.limits.max_llm_calls:
            raise BudgetExceeded("llm_calls", str(self.llm_calls))
        if self.tokens >= self.limits.max_tokens:
            raise BudgetExceeded("tokens", str(self.tokens))
        if self.cost_usd >= self.limits.max_cost_usd:
            raise BudgetExceeded("cost", f"{self.cost_usd:.4f}")
        self._wall()

    def add_step(self) -> None:
        self.steps += 1

    def add_llm(self, tokens_in: int, tokens_out: int, cost: float) -> None:
        self.llm_calls += 1
        self.tokens += tokens_in + tokens_out
        self.cost_usd += cost

    def usage(self) -> dict:
        return {"steps": self.steps, "llm_calls": self.llm_calls, "tokens": self.tokens,
                "cost_usd": round(self.cost_usd, 6), "elapsed_s": round(self.elapsed(), 3),
                "limits": vars(self.limits)}

    def restore(self, usage: dict | None) -> None:
        """Carry counts across human pauses so a run's budget is cumulative."""
        if not usage:
            return
        self.steps = usage.get("steps", 0)
        self.llm_calls = usage.get("llm_calls", 0)
        self.tokens = usage.get("tokens", 0)
        self.cost_usd = usage.get("cost_usd", 0.0)
