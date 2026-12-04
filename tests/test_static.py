"""Static hygiene: no control characters in source (a regex `\\b` silently became a backspace three times during
the build; this guards that class of bug), and no secrets committed."""

import re

import pytest
from conftest import ROOT

pytestmark = pytest.mark.unit
SRC = [p for d in ("hiresense", "eval", "tools", "clients", "tests") for p in (ROOT / d).rglob("*.py")]


def test_no_control_characters_in_source():
    bad = [str(p) for p in SRC if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", p.read_text(encoding="utf-8"))]
    assert not bad, bad


def test_no_api_keys_in_repo():
    pat = re.compile(r"(gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})")
    files = SRC + [ROOT / ".env.example", ROOT / "README.md"]
    assert not [str(p) for p in files if p.exists() and pat.search(p.read_text(encoding="utf-8"))]
