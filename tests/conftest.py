"""Shared test setup. Every test runs offline: no key, no network, hashing embedder (TEST-01)."""

import os

# Must be set before any hiresense import reads the config.
os.environ["HIRESENSE_LLM_MODE"] = "offline"
os.environ["HIRESENSE_LLM_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["HIRESENSE_EMBEDDER"] = "hash"
os.environ["HIRESENSE_AS_OF"] = "2026-12"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "hiresense.db"
    monkeypatch.setenv("HIRESENSE_DB", str(path))
    return path
