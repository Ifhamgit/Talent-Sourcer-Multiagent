"""ToolGateway: the agent's ONLY way to reach candidate data (MCP-02). Synchronous facade over an async MCP Client
running on a dedicated event-loop thread. Targets: an in-process server (memory transport, tests/API default) or
StdioServerParameters (separate process, demo/production).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
from typing import Any

from mcp import Client, StdioServerParameters


class ToolError(Exception):
    def __init__(self, code: str, message: str = "", retryable: bool = False):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.retryable = code, message, retryable


class MCPGateway:
    def __init__(self, target: Any, timeout: float = 60.0):
        self.target, self.timeout = target, timeout
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="mcp-gateway", daemon=True)
        self.thread.start()
        if not self.ready.wait(timeout):
            raise ToolError("transport_error", "MCP client did not start", retryable=False)
        if self.error:
            raise ToolError("transport_error", f"MCP client failed to start: {self.error}", retryable=False)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._main())

    async def _main(self) -> None:
        self.queue: asyncio.Queue = asyncio.Queue()
        try:
            async with Client(self.target) as c:
                self.ready.set()
                while True:
                    item = await self.queue.get()
                    if item is None:
                        break
                    name, args, fut = item
                    try:
                        fut.set_result(await c.call_tool(name, args))
                    except BaseException as e:  # noqa: BLE001 - surface to caller
                        fut.set_exception(e)
        except BaseException as e:  # noqa: BLE001
            self.error = e
            self.ready.set()
        finally:
            self.closed = True

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.closed:
            raise ToolError("transport_error", f"MCP connection closed ({self.error})", retryable=False)
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.loop.call_soon_threadsafe(self.queue.put_nowait, (name, args, fut))
        try:
            res = fut.result(self.timeout)
        except concurrent.futures.TimeoutError as e:
            raise ToolError("timeout", f"{name} timed out", retryable=True) from e
        except ToolError:
            raise
        except BaseException as e:  # noqa: BLE001
            raise ToolError("transport_error", f"{type(e).__name__}: {e}"[:200], retryable=False) from e
        sc = res.structured_content or {}
        if res.is_error:
            raise ToolError(sc.get("error_code", "tool_error"), sc.get("message", ""), bool(sc.get("retryable")))
        return sc

    # convenience
    def search(self, **args) -> dict:
        return self.call("search_profiles", {k: v for k, v in args.items() if v is not None})

    def read(self, profile_id: str) -> dict:
        return self.call("read_profile", {"profile_id": profile_id})

    def save(self, run_id: str, token: str, version: int) -> dict:
        return self.call("save_shortlist", {"run_id": run_id, "approval_token": token, "shortlist_version": version})

    def close(self) -> None:
        if not self.closed and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.queue.put_nowait, None)
            self.thread.join(timeout=10)


def stdio_target(env: dict[str, str]) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=["-m", "hiresense.mcp_server"], env=env)


class FlakyGateway:
    """Test seam (fault injection). fail = {"read_profile": {"P001": 1, "P002": "always"},
    "search_profiles": {"lexical": "always"}}; ints = number of transient failures before success."""

    def __init__(self, inner, fail: dict[str, dict[str, Any]]):
        self.inner, self.fail = inner, {k: dict(v) for k, v in fail.items()}
        self.calls: list[tuple[str, dict]] = []

    def _maybe_fail(self, tool: str, key: str) -> None:
        spec = self.fail.get(tool, {})
        for k in (key, "*"):
            if k in spec:
                v = spec[k]
                if v == "always":
                    raise ToolError("injected_failure", f"{tool}:{key}", retryable=True)
                if isinstance(v, int) and v > 0:
                    spec[k] = v - 1
                    raise ToolError("injected_failure", f"{tool}:{key}", retryable=True)

    def call(self, name: str, args: dict) -> dict:
        self.calls.append((name, args))
        key = args.get("profile_id") or args.get("mode", "lexical")
        self._maybe_fail(name, key)
        return self.inner.call(name, args)

    def search(self, **args) -> dict:
        return self.call("search_profiles", {k: v for k, v in args.items() if v is not None})

    def read(self, profile_id: str) -> dict:
        return self.call("read_profile", {"profile_id": profile_id})

    def save(self, run_id: str, token: str, version: int) -> dict:
        return self.call("save_shortlist", {"run_id": run_id, "approval_token": token, "shortlist_version": version})

    def close(self) -> None:
        self.inner.close()
