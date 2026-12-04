"""Run any briefs against any profiles (unseen inputs in the assignment's format), end to end through the HTTP API.

    python -m hiresense.run_briefs --data-dir path/to/dir          # needs profiles.json + briefs.json
    python -m hiresense.run_briefs --data-dir data --approve-proposals --out outputs/my_run

Scripted recruiter: vague briefs get `skip` (stated defaults become assumptions, listed in the output); agent
requirement-change proposals are REJECTED by default (strict brief) or approved with --approve-proposals. Nothing
is approved or saved: shortlists stop at awaiting_approval for a human. Writes run.json, results.json, trace.jsonl per
brief and prints a summary. In live mode it first pings the model so a bad key/model is reported, not silently
replaced by fallbacks.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import BaseModel

from .api import create_app
from .config import settings
from .corpus import Corpus
from .gateway import MCPGateway
from .mcp_server import build_server
from .service import RunService
from .store import Store
from .trace import Tracer, export_jsonl


def check_llm() -> str:
    s = settings()
    if s.llm_mode == "offline":
        return "offline (no API key): deterministic rule parser + policy planner; set HIRESENSE_LLM_API_KEY for live"

    class Ping(BaseModel):
        ok: bool

    from .llm.client import build_llm
    llm = build_llm(Tracer("ping"), None)
    out = []
    for role in ("primary", "light"):
        try:
            llm.json_call("ping", 'Return {"ok": true}.', "ping", Ping, role=role, max_tokens=200)
            out.append(f"{llm.models[role]} OK")
        except Exception as e:  # noqa: BLE001
            out.append(f"{llm.models[role]} FAILED ({str(e)[:120]}) -> runs will use deterministic fallbacks")
    return f"live via {s.llm_base_url}: " + "; ".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True, help="directory with profiles.json and briefs.json")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default outputs/run_<timestamp>)")
    ap.add_argument("--approve-proposals", action="store_true", help="approve agent must-have relaxations")
    ap.add_argument("--briefs", nargs="*", help="only these brief ids")
    a = ap.parse_args(argv)
    profiles, briefs_path = a.data_dir / "profiles.json", a.data_dir / "briefs.json"
    for p in (profiles, briefs_path):
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            return 2
    briefs = json.loads(briefs_path.read_text(encoding="utf-8"))
    if a.briefs:
        briefs = [b for b in briefs if b["id"] in set(a.briefs)]
    out = a.out or Path("outputs") / f"run_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print("LLM:", check_llm())
    corpus = Corpus.load(profiles)
    db = Path(tempfile.mkdtemp()) / "run.db"
    gw = MCPGateway(build_server(corpus=corpus, db_path=db))
    svc = RunService(gw, Store(db), briefs={b["id"]: b["text"] for b in briefs})
    client = TestClient(create_app(service=svc))
    print(f"corpus: {len(corpus)} profiles from {profiles}; {len(briefs)} brief(s); output -> {out}\n")
    try:
        for b in briefs:
            t0 = time.perf_counter()
            v = client.post("/runs", json={"brief_id": b["id"]}).json()
            if "run_id" not in v:
                print(f"[{b['id']}] failed to start: {v}")
                continue
            rid, steps = v["run_id"], [f"start -> {v['state']}"]
            if v["state"] == "awaiting_clarification":
                qs = [q["question"] for q in v["pending_questions"]]
                v = client.post(f"/runs/{rid}/clarify", json={"skip": True}).json()
                steps.append(f"asked {len(qs)} question(s), skipped -> defaults")
            while v["state"] == "awaiting_requirement_approval":
                p = v["pending_proposal"]
                action = "approve" if a.approve_proposals else "reject"
                v = client.post(f"/runs/{rid}/{action}", json={"target": "proposal", "approver": "run_briefs",
                                                              "proposal_id": p["proposal_id"], "reason": "scripted"}).json()
                steps.append(f"proposal '{p['text']}' {'approved' if a.approve_proposals else 'rejected'}")
            res = client.get(f"/runs/{rid}/results").json()
            d = out / b["id"]
            d.mkdir(exist_ok=True)
            (d / "run.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
            (d / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            export_jsonl(svc.store.events(rid), d / "trace.jsonl")
            t = res["totals"]
            print(f"[{b['id']}] {b['text'][:90]}{'…' if len(b['text']) > 90 else ''}")
            print(f"   {' | '.join(steps)} | stop: {res['stop_reason']} | {time.perf_counter() - t0:.1f}s | "
                  f"LLM calls {t['llm_calls']}, tokens {t['tokens_in'] + t['tokens_out']}, strategy changes {t['strategy_changes']}")
            if not res["shortlist"]:
                print("   no qualified candidates (see provisional / excluded_reasons in results.json)")
            for e in res["shortlist"]:
                miss = [x["req_id"] for x in e["verdicts"] if x["status"] != "met"]
                print(f"   #{e['rank']} {e['profile_id']} {e.get('name') or ''} score={e['score']} confidence={e['confidence_level']}"
                      + (f" (!{miss})" if miss else ""))
            if res["provisional"]:
                print("   provisional: " + ", ".join(f"{p['profile_id']} (unknown: {', '.join(x['req_id'] for x in p['verdicts'] if x['status'] == 'unknown')})"
                                                   for p in res["provisional"][:5]))
            if res["assumptions"]:
                print(f"   assumptions: {res['assumptions']}")
            print()
    finally:
        gw.close()
    print(f"done. Inspect {out}/<brief>/results.json and trace.jsonl, or start the API for interactive use.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
