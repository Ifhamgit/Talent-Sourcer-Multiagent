"""OpenAI-compatible LLM client with guard rails (CFG-01/02, REL-01/02/04/05, AGENT-08, OBS-01).

- JSON-only tasks, validated by a pydantic schema; one repair round with the validation error, then LLMError.
- Transport errors: 429 honours Retry-After, timeouts/5xx back off; at most 2 retries, then LLMError.
- Client-side token/request rate limiter keeps free-tier runs under provider limits.
- Every call is a trace event with tokens, cost, latency, model. Model "reasoning" output is dropped.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..budget import Budget
from ..config import ROOT, settings
from ..trace import Tracer


class LLMError(Exception):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind  # malformed | transport | budget


class RateLimited(Exception):
    def __init__(self, retry_after: float | None = None):
        super().__init__(f"rate limited (retry after {retry_after})")
        self.retry_after = retry_after


class TransportTimeout(Exception):
    pass


class TransportError(Exception):
    pass


class TransportFatal(Exception):
    """Not worth retrying: bad key (401/403), unknown model (404), other 4xx. Fails fast to the fallback path."""


# ---------------------------------------------------------------- transports
class OpenAITransport:
    def __init__(self, base_url: str, api_key: str, timeout: float):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def chat(self, model: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
        import openai

        kw: dict[str, Any] = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                                  response_format={"type": "json_object"})
        if "gpt-oss" in model:
            kw["extra_body"] = {"reasoning_effort": "low"}
        try:
            r = self.client.chat.completions.create(**kw)
        except openai.RateLimitError as e:
            ra = None
            try:
                ra = float(e.response.headers.get("retry-after"))
            except Exception:
                pass
            raise RateLimited(ra) from e
        except openai.APITimeoutError as e:
            raise TransportTimeout(str(e)) from e
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            raise TransportError(str(e)) from e
        except openai.BadRequestError as e:  # e.g. json_object unsupported, or JSON validation failure upstream
            body = getattr(e, "body", None) or {}
            failed = (body.get("error") or {}).get("failed_generation") if isinstance(body, dict) else None
            if failed:
                return {"text": failed, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
            raise TransportError(str(e)) from e
        except openai.APIStatusError as e:  # 401/403/404/422...: misconfiguration, not transient
            raise TransportFatal(f"{e.status_code}: {str(e)[:160]}") from e
        msg = r.choices[0].message
        u = r.usage
        return {"text": msg.content or "", "usage": {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                                                    "completion_tokens": getattr(u, "completion_tokens", 0) or 0},
                "finish_reason": r.choices[0].finish_reason}


class ScriptedTransport:
    """Test seam: returns scripted strings/dicts, raises scripted exceptions, or calls a function(messages)."""

    def __init__(self, script: list[Any] | Callable[[list[dict]], Any]):
        self.script = script if callable(script) else list(script)
        self.calls: list[dict] = []

    def chat(self, model, messages, max_tokens, temperature) -> dict:
        self.calls.append({"model": model, "messages": messages})
        item = self.script(messages) if callable(self.script) else (self.script.pop(0) if self.script else "{}")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict) and "text" in item:
            return {"usage": {"prompt_tokens": 50, "completion_tokens": 20}, **item}
        text = item if isinstance(item, str) else json.dumps(item)
        return {"text": text, "usage": {"prompt_tokens": max(1, len(json.dumps(messages)) // 4),
                                        "completion_tokens": max(1, len(text) // 4)}}


class ReplayTransport:
    """Record/replay by prompt hash (CFG-02). Development only; measured numbers never use replay."""

    def __init__(self, inner, cache_dir: Path | None = None):
        self.inner = inner
        self.dir = cache_dir or ROOT / ".cache" / "llm"
        self.dir.mkdir(parents=True, exist_ok=True)

    def chat(self, model, messages, max_tokens, temperature) -> dict:
        key = hashlib.sha256(json.dumps([model, messages], sort_keys=True).encode()).hexdigest()[:32]
        path = self.dir / f"{key}.json"
        if path.exists():
            out = json.loads(path.read_text(encoding="utf-8"))
            out["replayed"] = True
            return out
        if self.inner is None:
            raise TransportError("replay miss and no live transport")
        out = self.inner.chat(model, messages, max_tokens, temperature)
        path.write_text(json.dumps({k: v for k, v in out.items() if k != "reasoning"}), encoding="utf-8")
        return out


# ---------------------------------------------------------------- rate limiter
class RateLimiter:
    def __init__(self, tpm: int, rpm: int, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.rpm, self.clock, self.sleep = tpm, rpm, clock, sleep
        self.window: deque[list] = deque()
        self.last: list | None = None
        self.lock = threading.Lock()

    def settle(self, entry: list | None, actual_tokens: int) -> None:
        """Replace the pre-call estimate with the tokens actually used (estimates assume max_tokens)."""
        if entry is not None:
            with self.lock:
                entry[1] = actual_tokens

    def acquire(self, est_tokens: int) -> float:
        waited = 0.0
        with self.lock:
            while True:
                now = self.clock()
                while self.window and now - self.window[0][0] >= 60:
                    self.window.popleft()
                used = sum(e[1] for e in self.window)
                if (used + est_tokens <= self.tpm or not self.window) and len(self.window) < self.rpm:
                    self.window.append([now, est_tokens])
                    self.last = self.window[-1]
                    return waited
                wait = max(0.05, 60 - (now - self.window[0][0]))
                self.sleep(wait)
                waited += wait


_LIMITERS: dict[str, RateLimiter] = {}


def shared_limiter(model: str) -> RateLimiter:
    s = settings()
    if model not in _LIMITERS:
        _LIMITERS[model] = RateLimiter(s.llm_tpm, s.llm_rpm)
    return _LIMITERS[model]


# ---------------------------------------------------------------- client
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


def extract_json(text: str) -> Any:
    t = _FENCE.sub("", (text or "").strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start = t.find("{")
        end = t.rfind("}")
        if start >= 0 and end > start:
            return json.loads(t[start:end + 1])
        raise


class LLMClient:
    def __init__(self, transport, *, tracer: Tracer, budget: Budget | None = None, model: str | None = None,
                 model_light: str | None = None, sleep=time.sleep, limiter_factory=None, prices=None):
        s = settings()
        self.t, self.tracer, self.budget = transport, tracer, budget
        self.models = {"primary": model or s.llm_model, "light": model_light or s.llm_model_light}
        self.sleep = sleep
        self.prices = prices or s.prices
        self.limiter_factory = limiter_factory  # None -> no client-side limiting (tests); live uses shared limiter

    def cost(self, model: str, tin: int, tout: int) -> float:
        pin, pout = self.prices.get(model, self.prices["_default"])
        return (tin * pin + tout * pout) / 1_000_000

    def _chat(self, task: str, model: str, messages: list[dict], max_tokens: int) -> dict:
        attempts = 0
        while True:
            if self.budget:
                self.budget.check_llm()
            entry = None
            if self.limiter_factory:
                lim = self.limiter_factory(model)
                waited = lim.acquire(max_tokens + sum(len(m["content"]) for m in messages) // 4)
                entry = lim.last
                if waited:
                    self.tracer.event("guard", "rate_limiter_wait", reason=f"waited {waited:.1f}s to respect TPM/RPM")
            t0 = time.perf_counter()
            try:
                out = self.t.chat(model, messages, max_tokens, 0.0)
            except RateLimited as e:
                attempts += 1
                wait = min(20.0, e.retry_after or 2.0 * attempts)
                self.tracer.event("guard", "rate_limited", reason=f"429, retry after {wait:.1f}s (attempt {attempts})")
                if attempts > 2:
                    raise LLMError("transport", "rate limited") from e
                self.sleep(wait)
                continue
            except TransportFatal as e:
                self.tracer.event("error", f"{task}:fatal", error=str(e)[:200],
                                  reason="provider rejected the request (check key/model/base URL); using fallback")
                raise LLMError("transport", str(e)[:200]) from e
            except (TransportTimeout, TransportError) as e:
                attempts += 1
                self.tracer.event("error", f"{task}:transport", error=type(e).__name__, reason=f"attempt {attempts}")
                if attempts > 2:
                    raise LLMError("transport", type(e).__name__) from e
                self.sleep(min(8.0, 0.5 * 2 ** attempts))
                continue
            latency = (time.perf_counter() - t0) * 1000
            u = out.get("usage") or {}
            tin, tout = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
            cost = 0.0 if out.get("replayed") else self.cost(model, tin, tout)
            if entry is not None:
                self.limiter_factory(model).settle(entry, tin + tout)
            if self.budget:
                self.budget.add_llm(tin, tout, cost)
            self.tracer.event("llm_call", task, model=model, input={"messages": len(messages)},
                              output=out.get("text", "")[:300], tokens_in=tin, tokens_out=tout, cost_usd=cost,
                              latency_ms=latency, replayed=bool(out.get("replayed")))
            return {"text": out.get("text", ""), "finish_reason": out.get("finish_reason")}

    def json_call(self, task: str, system: str, user: str, schema: type[BaseModel], role: str = "primary",
                  max_tokens: int = 900) -> BaseModel:
        model = self.models[role]
        messages = [{"role": "system", "content": system + "\nRespond with a single JSON object only."},
                    {"role": "user", "content": user}]
        out = self._chat(task, model, messages, max_tokens)
        try:
            return schema.model_validate(extract_json(out["text"]))
        except (ValidationError, json.JSONDecodeError, TypeError) as e:
            err = str(e)[:400]
        messages += [{"role": "assistant", "content": out["text"][:2000]},
                     {"role": "user", "content": f"That was not valid. Error: {err}\nReturn ONLY the corrected JSON object."}]
        out = self._chat(f"{task}:repair", model, messages, max_tokens)
        try:
            return schema.model_validate(extract_json(out["text"]))
        except (ValidationError, json.JSONDecodeError, TypeError) as e:
            raise LLMError("malformed", str(e)[:200]) from e


def build_llm(tracer: Tracer, budget: Budget | None) -> LLMClient | None:
    """Live/replay client from env settings, or None for offline mode (deterministic components)."""
    s = settings()
    if s.llm_mode == "offline":
        return None
    live = OpenAITransport(s.llm_base_url, s.llm_api_key, s.llm_timeout_s) if s.llm_api_key else None
    transport = ReplayTransport(live) if s.llm_mode == "replay" else live
    if transport is None:
        return None
    return LLMClient(transport, tracer=tracer, budget=budget, limiter_factory=shared_limiter)
