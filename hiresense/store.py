"""SQLite persistence (STATE-02..04, HC-01): runs, trace events, idempotency, approval tokens, saved shortlists.

Shared by the HTTP API and the MCP server process (the save tool verifies tokens here). One connection per
operation, WAL mode, a process-wide write lock, and optimistic concurrency via a `version` column.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, state TEXT NOT NULL, version INTEGER NOT NULL, data TEXT NOT NULL,
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, ts REAL NOT NULL, type TEXT NOT NULL, name TEXT NOT NULL,
  payload TEXT NOT NULL, PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS idempotency (
  key TEXT NOT NULL, scope TEXT NOT NULL, request_hash TEXT NOT NULL, status_code INTEGER NOT NULL,
  response TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (key, scope));
CREATE TABLE IF NOT EXISTS approval_tokens (
  token_hash TEXT PRIMARY KEY, run_id TEXT NOT NULL, shortlist_version INTEGER NOT NULL, approver TEXT NOT NULL,
  issued_at REAL NOT NULL, expires_at REAL NOT NULL, used_at REAL);
CREATE TABLE IF NOT EXISTS saved_shortlists (
  run_id TEXT NOT NULL, shortlist_version INTEGER NOT NULL, saved_at REAL NOT NULL, approver TEXT NOT NULL,
  data TEXT NOT NULL, PRIMARY KEY (run_id, shortlist_version));
"""

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
TOKEN_TTL_S = 15 * 60


class VersionConflict(Exception):
    pass


class NotFound(Exception):
    pass


def _lock_for(path: Path) -> threading.RLock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(path.resolve()), threading.RLock())


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or settings().db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = _lock_for(self.path)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=10000")
        try:
            yield c
        finally:
            c.close()

    @contextmanager
    def tx(self):
        with self.lock, self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------ runs
    def create_run(self, run: dict[str, Any]) -> None:
        now = time.time()
        with self.tx() as c:
            c.execute("INSERT INTO runs VALUES (?,?,?,?,?,?)",
                      (run["run_id"], run["state"], run["version"], json.dumps(run), now, now))

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self.conn() as c:
            row = c.execute("SELECT data FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            raise NotFound(run_id)
        return json.loads(row["data"])

    def save_run(self, run: dict[str, Any], expected_version: int) -> dict[str, Any]:
        """Write if the stored version still equals `expected_version`; bumps version (STATE-03)."""
        with self.tx() as c:
            row = c.execute("SELECT version FROM runs WHERE run_id=?", (run["run_id"],)).fetchone()
            if not row:
                raise NotFound(run["run_id"])
            if row["version"] != expected_version:
                raise VersionConflict(f"run {run['run_id']} is at version {row['version']}, not {expected_version}")
            run["version"] = expected_version + 1
            c.execute("UPDATE runs SET state=?, version=?, data=?, updated_at=? WHERE run_id=?",
                      (run["state"], run["version"], json.dumps(run), time.time(), run["run_id"]))
        return run

    # ------------------------------------------------------------ events
    def append_events(self, run_id: str, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        with self.tx() as c:
            seq = c.execute("SELECT COALESCE(MAX(seq), 0) FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
            for e in events:
                seq += 1
                e["seq"] = seq
                c.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
                          (run_id, seq, e.get("ts", time.time()), e["type"], e["name"], json.dumps(e)))

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with self.conn() as c:
            rows = c.execute("SELECT payload FROM events WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    # ------------------------------------------------------------ idempotency (STATE-04)
    def idem_get(self, key: str, scope: str) -> dict[str, Any] | None:
        with self.conn() as c:
            row = c.execute("SELECT * FROM idempotency WHERE key=? AND scope=?", (key, scope)).fetchone()
        return dict(row) if row else None

    def idem_put(self, key: str, scope: str, request_hash: str, status: int, response: Any) -> None:
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO idempotency VALUES (?,?,?,?,?,?)",
                      (key, scope, request_hash, status, json.dumps(response), time.time()))

    # ------------------------------------------------------------ approvals (HC-01)
    def issue_token(self, run_id: str, shortlist_version: int, approver: str) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self.tx() as c:
            c.execute("INSERT INTO approval_tokens VALUES (?,?,?,?,?,?,NULL)",
                      (_hash(token), run_id, shortlist_version, approver, now, now + TOKEN_TTL_S))
        return token

    def consume_token(self, run_id: str, token: str, shortlist_version: int) -> tuple[bool, str, str | None]:
        """Single-use, run-bound, version-bound. Returns (ok, error_code, approver)."""
        with self.tx() as c:
            row = c.execute("SELECT * FROM approval_tokens WHERE token_hash=?", (_hash(token or ""),)).fetchone()
            if not row or row["run_id"] != run_id:
                return False, "approval_required", None
            if row["used_at"] is not None:
                return False, "token_already_used", None
            if row["expires_at"] < time.time():
                return False, "token_expired", None
            if row["shortlist_version"] != shortlist_version:
                return False, "stale_shortlist_version", None
            c.execute("UPDATE approval_tokens SET used_at=? WHERE token_hash=?", (time.time(), row["token_hash"]))
            return True, "", row["approver"]

    def save_shortlist(self, run_id: str, version: int, approver: str, data: Any) -> bool:
        """Returns True if newly saved, False if this version was already saved (idempotent)."""
        with self.tx() as c:
            cur = c.execute("INSERT OR IGNORE INTO saved_shortlists VALUES (?,?,?,?,?)",
                            (run_id, version, time.time(), approver, json.dumps(data)))
            return cur.rowcount == 1

    def saved_shortlists(self, run_id: str) -> list[dict[str, Any]]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM saved_shortlists WHERE run_id=? ORDER BY shortlist_version",
                             (run_id,)).fetchall()
        return [{**dict(r), "data": json.loads(r["data"])} for r in rows]
