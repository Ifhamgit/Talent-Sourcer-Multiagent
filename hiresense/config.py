"""Runtime configuration from environment variables (CFG-01..03). Read fresh on each call so tests can override."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional .env support; never required
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]

# Reference prices, USD per 1M tokens (A-12). Groq list prices for paid tier; free tier is billed $0.
DEFAULT_PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "_default": (0.15, 0.60),
}


def _env(name: str, default: str = "", *fallbacks: str) -> str:
    for key in (name, *fallbacks):
        val = os.environ.get(key)
        if val:
            return val
    return default


@dataclass(frozen=True)
class Budgets:
    max_steps: int = 15
    max_llm_calls: int = 12
    max_tokens: int = 40_000
    max_cost_usd: float = 0.05
    max_wall_s: float = 180.0


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_model: str
    llm_model_light: str
    llm_api_key: str
    llm_mode: str  # offline | live | replay
    llm_tpm: int
    llm_rpm: int
    llm_timeout_s: float
    as_of: tuple[int, int]
    recency_years: int
    year_tolerance: float
    tau_met: float
    tau_gray: float
    embedder: str  # auto | onnx | hash
    db_path: Path
    data_dir: Path
    output_dir: Path
    mcp_transport: str  # memory | stdio
    budgets: Budgets = field(default_factory=Budgets)
    prices: dict = field(default_factory=lambda: dict(DEFAULT_PRICES))

    @property
    def stale_before(self) -> tuple[int, int]:
        y, m = self.as_of
        return (y - self.recency_years, m)


def settings() -> Settings:
    key = _env("HIRESENSE_LLM_API_KEY", "", "OPENAI_API_KEY")
    mode = _env("HIRESENSE_LLM_MODE", "live" if key else "offline").lower()
    if mode not in {"offline", "live", "replay"}:
        mode = "offline"
    if mode == "live" and not key:
        mode = "offline"
    as_of_raw = _env("HIRESENSE_AS_OF", "2026-12")
    y, m = (int(x) for x in as_of_raw.split("-"))
    return Settings(
        llm_base_url=_env("HIRESENSE_LLM_BASE_URL", "https://api.groq.com/openai/v1", "OPENAI_BASE_URL"),
        llm_model=_env("HIRESENSE_LLM_MODEL", "openai/gpt-oss-120b", "OPENAI_MODEL"),
        llm_model_light=_env("HIRESENSE_LLM_MODEL_LIGHT", "", "HIRESENSE_LLM_MODEL", "OPENAI_MODEL")
        or "openai/gpt-oss-20b",
        llm_api_key=key,
        llm_mode=mode,
        llm_tpm=int(_env("HIRESENSE_LLM_TPM", "7000")),
        llm_rpm=int(_env("HIRESENSE_LLM_RPM", "25")),
        llm_timeout_s=float(_env("HIRESENSE_LLM_TIMEOUT_S", "45")),
        as_of=(y, m),
        recency_years=int(_env("HIRESENSE_RECENCY_YEARS", "5")),
        year_tolerance=float(_env("HIRESENSE_YEAR_TOLERANCE", "0.5")),
        tau_met=float(_env("HIRESENSE_TAU_MET", "0.6")),
        tau_gray=float(_env("HIRESENSE_TAU_GRAY", "0.35")),
        embedder=_env("HIRESENSE_EMBEDDER", "auto").lower(),
        db_path=Path(_env("HIRESENSE_DB", str(ROOT / ".cache" / "hiresense.db"))),
        data_dir=Path(_env("HIRESENSE_DATA_DIR", str(ROOT / "data"))),
        output_dir=Path(_env("HIRESENSE_OUTPUT_DIR", str(ROOT / "outputs"))),
        mcp_transport=_env("HIRESENSE_MCP_TRANSPORT", "memory").lower(),
    )
