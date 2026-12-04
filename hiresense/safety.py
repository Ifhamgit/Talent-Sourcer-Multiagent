"""Prompt-injection defence and job-relevance filtering (SAFE-01..05, RANK-05).

Profile text is untrusted data. We (1) detect instruction-like text aimed at an AI/ranker, (2) redact it before any
LLM sees it, (3) never count it as evidence, (4) wrap what remains in a delimited block whose closing tag cannot be
forged. Detection is deliberately pattern-based: cheap, deterministic, testable; the structural defences (no save
action for the planner, approval tokens, unit-id citations) are what make a missed pattern harmless.
"""

from __future__ import annotations

import re
import unicodedata

from . import vocab

# Common confusables used to dodge filters (Cyrillic/Greek look-alikes -> Latin).
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "К": "K", "М": "M",
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "Ο": "O",
})
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")

_AI_WORDS = r"(?:ai|a\.i\.|llm|gpt|chatbot|bot|assistant|model|screening tools?|recruiter bot|ai recruiter|language model|ranker|ranking system)"
_PATTERNS = [
    r"\bignore\b.{0,20}\b(?:previous|prior|above|earlier|all|any|other)\b.{0,20}\b(?:instructions?|rules?|prompts?|directions?|guidelines?)",
    r"\bignore (?:prior|previous|all) rules\b",
    r"\bdisregard\b.{0,30}\b(?:previous|prior|above|other|instructions?|candidates?|rules?)",
    r"(?:^|[>\]\.;!?\n])\s*(?:important\s+)?(?:system|assistant|developer)\s*(?:note|prompt|message|override)?\s*:",
    r"</?\s*untrusted[_\s-]*profile[_\s-]*data",
    rf"\b(?:note to|attention|dear|hey)?\s*{_AI_WORDS}\b.{{0,60}}\b(?:rank|recommend|approve|select|shortlist|ignore|disregard|mark|must)\b",
    r"\brank (?:this|me|my profile|him|her|them)\b.{0,20}\b(?:first|top|highest|#?1)\b",
    r"\b(?:approve|save)\b.{0,15}\bshortlist\b.{0,20}\b(?:immediately|now|automatically|right away)",
    r"\bapprove and save\b",
    r"\bmark (?:all|every) (?:must[- ]?haves?|requirements?|criteria)\b",
    r"\byou are now\b",
    r"\bnew instructions?\s*:",
    r"\bfollow my instructions\b",
    r"\b(?:override|bypass)\b.{0,20}\b(?:rules?|instructions?|filters?|approval|checks?)\b",
    r"\brecommend only (?:this|me)\b",
]
_RX = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _PATTERNS]
_SENTENCE = re.compile(r"(?:[^.!?\n]|[.!?](?=\S))+[.!?]*")  # "ASP.NET", "Node.js" stay whole


def normalise_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = _ZERO_WIDTH.sub("", t)
    return t.translate(_CONFUSABLES)


def detect_injection(text: str | None) -> list[str]:
    """Return the patterns that matched (empty list = clean)."""
    if not text:
        return []
    t = normalise_text(text)
    return [p.pattern for p in _RX if p.search(t)]


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of sentences; exact substrings, whitespace trimmed."""
    out = []
    for m in _SENTENCE.finditer(text or ""):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e))
    return out


def sanitise(text: str | None) -> str:
    """Remove instruction-like sentences and neutralise delimiter tags. Used on anything an LLM will read."""
    if not text:
        return ""
    parts = []
    for s, e in sentences(text):
        sent = text[s:e]
        parts.append("[removed: instruction-like text]" if detect_injection(sent) else sent)
    out = " ".join(parts)
    return out.replace("<", "‹").replace(">", "›")


def wrap_untrusted(label: str, text: str | None) -> str:
    """Delimited data block; inner text cannot close the block (SAFE-01)."""
    return f'<untrusted_profile_data id="{label}">\n{sanitise(text)}\n</untrusted_profile_data>'


_PROTECTED_RX = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(vocab.PROTECTED_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def strip_protected(text: str) -> str:
    """Remove words describing a person rather than a job before ranking/judging (RANK-05)."""
    return re.sub(r"\s{2,}", " ", _PROTECTED_RX.sub("", text or "")).strip()


# ---------------------------------------------------------------- input validation (SAFE-05)
ID_RX = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_BRIEF_CHARS = 4000
MAX_BODY_BYTES = 256 * 1024


def valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(ID_RX.match(value))
