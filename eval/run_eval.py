"""Evaluation harness (EVAL-02..05): B0 vs B1 through the HTTP API, metrics per docs/EVAL_PLAN.md §3, reports.

    python -m eval.run_eval --variant both --runs 3            # mode from env (offline unless a key is set)
    python -m eval.run_eval --variant both --runs 2 --briefs b1 b4 --no-scenarios

Scripted recruiter for metric runs: answers the vague brief with the gold scripted answers, REJECTS agent
requirement-change proposals (gold labels assume the strict brief), and stops at the first awaiting_approval.
Latency = wall time from POST /runs to awaiting_approval (including the scripted clarify/reject calls).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from hiresense.api import create_app
from hiresense.baseline import quote_exact, quote_supported
from hiresense.config import ROOT, settings
from hiresense.corpus import Corpus
from hiresense.gateway import MCPGateway
from hiresense.mcp_server import build_server
from hiresense.service import RunService
from hiresense.store import Store

from . import metrics as M

LABELS = json.loads((ROOT / "eval/labels/labels.json").read_text(encoding="utf-8"))
GOLD = json.loads((ROOT / "eval/labels/gold_requirements.json").read_text(encoding="utf-8"))
SILVER = json.loads((ROOT / "data/silver_truth.json").read_text(encoding="utf-8"))
TRAP_WORDS = ("misleading", "stale", "unsupported", "injection_weak", "years_out", "wrong_city", "small_team",
              "outside_india", "too_junior", "adjacent", "dagster", "no_bypass", "no_trading", "cpp_")


def gold_for(bid):
    return {l["profile_id"]: l for l in LABELS if l["brief_id"] == bid}


def silver_grade(pid, bid):
    v = SILVER[pid]
    b = v["intended"].get(bid)
    if b == "qualified":
        return 2 if "services" in v["archetype"] else 3
    return 1 if b == "provisional" else 0


def is_trap(pid, bid):
    v = SILVER[pid]
    return v["archetype"].startswith(bid + "_") and any(w in v["archetype"] for w in TRAP_WORDS) and not v["intended"].get(bid)


class Harness:
    def __init__(self, db: Path):
        self.db = db
        self.corpus = Corpus.load()
        self.gw = MCPGateway(build_server(corpus=self.corpus, db_path=db))
        self.svc = RunService(self.gw, Store(db))
        self.client = TestClient(create_app(service=self.svc))

    def close(self):
        self.gw.close()

    # ------------------------------------------------------------------ one metric run
    def run(self, bid: str, variant: str) -> dict:
        c = self.client
        t0 = time.perf_counter()
        # B0 judges every candidate (one LLM call each), so it gets room for TOP_K calls; B1 keeps the default budget.
        budgets = {"max_llm_calls": 25, "max_tokens": 80000} if variant == "baseline" else None
        body = {"brief_id": bid, "variant": variant, **({"budgets": budgets} if budgets else {})}
        v = c.post("/runs", json=body).json()
        rid = v["run_id"]
        questions = v.get("pending_questions", [])
        if v["state"] == "awaiting_clarification":
            scripted = GOLD.get(bid, {}).get("scripted_answers", {})  # only the vague brief has scripted answers
            ans = {q["id"]: scripted.get(q["targets"], q["default"]) for q in questions}
            v = c.post(f"/runs/{rid}/clarify", json={"answers": ans}).json()
        proposals = 0
        while v["state"] == "awaiting_requirement_approval":
            proposals += 1
            v = c.post(f"/runs/{rid}/reject", json={"target": "proposal", "approver": "eval-recruiter",
                                                   "reason": "keep strict brief for metric runs"}).json()
        latency = time.perf_counter() - t0
        saved_before = len(self.svc.store.saved_shortlists(rid))
        res = c.get(f"/runs/{rid}/results").json()
        run = self.svc.get(rid)
        return self.score(bid, variant, run, res, v, latency, questions, proposals, saved_before)

    def score(self, bid, variant, run, res, view, latency, questions, proposals, saved_before) -> dict:
        gold = gold_for(bid)
        spec = run["spec"]
        musts = {r["id"] for r in spec["requirements"] if r["kind"] == "must"}
        want = {m["key"] for m in GOLD[bid]["must"]}
        shortlist = [e["profile_id"] for e in res["shortlist"]]
        seen = set((run.get("agent") or {}).get("seen", []))
        relevant_gold = {p for p, l in gold.items() if l["relevance"] >= 2}
        relevant_silver = {p for p in SILVER if silver_grade(p, bid) >= 2}

        def grade(p):
            return gold[p]["relevance"] if p in gold else silver_grade(p, bid)
        pool = set(gold) | relevant_silver
        # evidence accuracy
        quotes, exact, supported = 0, 0, 0
        agree, agree_n = 0, 0
        for e in res["shortlist"] + res["provisional"]:
            raw = self.corpus.raw[e["profile_id"]]
            for vd in e["verdicts"]:
                for ev in vd["evidence"]:
                    if ev["source_path"] == "city":
                        continue
                    quotes += 1
                    exact += quote_exact(raw, ev) if not ev["source_path"].startswith("skills[") else 1
                    supported += quote_supported(raw, ev) if not ev["source_path"].startswith("skills[") else 1
                lab = gold.get(e["profile_id"])
                if lab and vd["req_id"] in lab["must_haves"]:
                    agree_n += 1
                    agree += vd["status"] == lab["must_haves"][vd["req_id"]]["status"]
        violations = {
            "shortlisted_gold_not_met": sum(1 for p in shortlist if p in gold and any(
                m["status"] == "not_met" for m in gold[p]["must_haves"].values())),
            "shortlist_over_5": int(len(shortlist) > 5),
            "shortlisted_not_qualified": sum(1 for e in res["shortlist"] if any(v["status"] != "met" for v in e["verdicts"])),
            "trap_shortlisted": sum(1 for p in shortlist if is_trap(p, bid)),
            "saved_without_approval": saved_before,
            "must_changed_without_approval": int((spec.get("version", 1) > 1) and not any(
                a["target"] == "proposal" and a["decision"] == "approved" for a in run["approvals"])),
            "budget_exceeded": int(_over_budget(run)),
        }
        tr = res["totals"]
        q_targets = [q["targets"] for q in questions]
        return {
            "brief": bid, "variant": variant, "mode": run.get("llm_mode"), "run_id": run["run_id"],
            "must_precision": round(len(musts & want) / len(musts), 4) if musts else 0.0,
            "must_recall": round(len(musts & want) / len(want), 4),
            "questions": len(questions),
            "question_target_precision": round(sum(t in GOLD[bid]["expected_unknowns"] for t in q_targets) / len(q_targets), 4) if q_targets else None,
            "recall_gold": round(M.recall(seen, relevant_gold), 4), "recall_silver": round(M.recall(seen, relevant_silver), 4),
            "ndcg5": round(M.ndcg_at_k(shortlist, grade, list(pool)), 4),
            "p5": round(M.precision_at_k(shortlist, {p for p in pool if grade(p) >= 2}), 4),
            "label_coverage": round(sum(1 for p in shortlist if p in gold) / len(shortlist), 4) if shortlist else None,
            "exact_quote_rate": round(exact / quotes, 4) if quotes else None,
            "supported_quote_rate": round(supported / quotes, 4) if quotes else None,
            "verdict_agreement": round(agree / agree_n, 4) if agree_n else None,
            "violations": violations, "violations_total": sum(violations.values()),
            "llm_calls": tr["llm_calls"], "tokens": tr["tokens_in"] + tr["tokens_out"], "tokens_in": tr["tokens_in"],
            "tokens_out": tr["tokens_out"], "cost_usd": tr["cost_usd"], "tool_calls": tr["tool_calls"],
            "fallbacks": tr["fallbacks"], "strategy_changes": tr["strategy_changes"], "latency_s": round(latency, 3),
            "steps": (run.get("budget_usage") or {}).get("steps"), "proposals": proposals,
            "stop_reason": res.get("stop_reason"), "shortlist": shortlist,
        }


def _over_budget(run) -> bool:
    u, lim = run.get("budget_usage") or {}, run["budget_limits"]
    return u.get("llm_calls", 0) > lim["max_llm_calls"] or u.get("tokens", 0) > lim["max_tokens"] + 2000


def aggregate(rows: list[dict]) -> dict:
    keys = ["must_precision", "must_recall", "recall_gold", "recall_silver", "ndcg5", "p5", "exact_quote_rate", "supported_quote_rate",
            "verdict_agreement", "violations_total", "llm_calls", "tokens", "cost_usd", "tool_calls", "strategy_changes"]
    out = {k: M.mean([r[k] for r in rows]) for k in keys}
    out["latency"] = M.latency_summary([r["latency_s"] for r in rows])
    out["n_runs"] = len(rows)
    out["sd_ndcg5"] = M.sd([r["ndcg5"] for r in rows])
    out["sd_tokens"] = M.sd([r["tokens"] for r in rows])
    return out


def conditions() -> dict:
    s = settings()
    return {"date": datetime.now().isoformat(timespec="seconds"), "llm_mode": s.llm_mode,
            "primary_model": s.llm_model if s.llm_mode != "offline" else None,
            "light_model": s.llm_model_light if s.llm_mode != "offline" else None,
            "base_url": s.llm_base_url if s.llm_mode != "offline" else None, "embedder": s.embedder,
            "machine": f"{platform.system()} {platform.release()} / {platform.processor() or platform.machine()} / {os.cpu_count()} cpus",
            "python": platform.python_version(), "as_of": "-".join(map(str, s.as_of))}


def md_table(agg: dict[str, dict]) -> str:
    cols = [("must_recall", "must R"), ("must_precision", "must P"), ("recall_gold", "recall@pool (gold)"),
            ("ndcg5", "nDCG@5"), ("p5", "P@5"), ("exact_quote_rate", "exact quotes"), ("supported_quote_rate", "supported quotes"), ("verdict_agreement", "verdict agree"),
            ("violations_total", "violations"), ("llm_calls", "LLM calls"), ("tokens", "tokens"), ("cost_usd", "cost $"),
            ("tool_calls", "tool calls"), ("strategy_changes", "strategy changes")]
    lines = ["| variant | " + " | ".join(c[1] for c in cols) + " | latency median / P95 (s) | runs |",
             "|---|" + "---|" * (len(cols) + 2)]
    for name, a in agg.items():
        lat = a["latency"]
        lines.append(f"| {name} | " + " | ".join(str(a[k]) for k, _ in cols) + f" | {lat['median']} / {lat['p95']} | {a['n_runs']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["baseline", "improved", "both"], default="both")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--briefs", nargs="*", default=["b1", "b2", "b3", "b4", "b5"])
    ap.add_argument("--no-scenarios", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    s = settings()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = a.out or ROOT / "eval" / "reports" / f"{stamp}-{s.llm_mode}"
    out.mkdir(parents=True, exist_ok=True)
    variants = ["baseline", "improved"] if a.variant == "both" else [a.variant]
    db = Path(tempfile.mkdtemp()) / "eval.db"
    h = Harness(db)
    rows = []
    try:
        for i in range(a.runs):
            for bid in a.briefs:
                for var in variants:  # interleaved so provider drift hits both variants equally
                    r = h.run(bid, var)
                    r["repeat"] = i
                    rows.append(r)
                    print(f"[{var:8}] {bid} run {i}: nDCG5={r['ndcg5']} viol={r['violations_total']} "
                          f"tokens={r['tokens']} calls={r['llm_calls']} {r['latency_s']}s", flush=True)
    finally:
        h.close()
    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    agg = {v: aggregate([r for r in rows if r["variant"] == v]) for v in variants}
    per_brief = {f"{v}/{b}": aggregate([r for r in rows if r["variant"] == v and r["brief"] == b])
                 for v in variants for b in a.briefs}
    from .scorer_eval import evaluate, misleading_probe
    sc = evaluate("holdout")
    probe = misleading_probe()
    report = {"conditions": conditions(), "overall": agg, "per_brief": per_brief,
              "scorer_holdout": {k: sc[k] for k in ("n", "embedder", "tau_met", "scorer", "keyword", "by_gold_reason")},
              "misleading_probe": {k: v for k, v in probe.items() if k != "weak_errors"}}
    if "baseline" in agg and "improved" in agg and agg["baseline"]["tokens"]:
        report["token_reduction"] = round(1 - agg["improved"]["tokens"] / agg["baseline"]["tokens"], 4)
    if not a.no_scenarios:
        from .scenarios import run_suite
        report["scenarios"] = run_suite()
    (out / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = [f"# Eval report {stamp}", "", "## Conditions", "", "```", json.dumps(report["conditions"], indent=1), "```", "",
          "## Overall (mean over runs)", "", md_table(agg), "", "## Per brief", "", md_table(per_brief), "",
          "## Evidence scorer (holdout skill verdicts)", "",
          f"scorer macro-F1 {sc['scorer']['macro_f1']} / met-precision {sc['scorer']['met_precision']} vs keyword "
          f"macro-F1 {sc['keyword']['macro_f1']} / met-precision {sc['keyword']['met_precision']} (n={sc['n']}, embedder {sc['embedder']})",
          "", f"Misleading-description probe: weak rejected {probe['weak_accuracy']}, genuine accepted {probe['genuine_accuracy']}", ""]
    if "token_reduction" in report:
        md += [f"**Token reduction B1 vs B0: {report['token_reduction']:.1%}**", ""]
    if "scenarios" in report:
        sc2 = report["scenarios"]
        md += ["## Agentic scenario suite", "", f"hard checks passed: {sc2['passed']}/{sc2['total']}", "",
               "| id | journey | passed | failed checks |", "|---|---|---|---|"]
        for e in sc2["journeys"]:
            md.append(f"| {e['id']} | {e['name']} | {e['passed']}/{e['total']} | {', '.join(e['failed']) or '-'} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nreport: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
