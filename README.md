# HireSense: an agentic AI shortlist service

A recruiter-like agent. It reads a hiring brief, separates must-haves, preferences, inferred capabilities and unknowns,
and asks clarifying questions. It then searches candidate profiles through **MCP tools**, adapting its strategy to
what it observes. A **trained evidence scorer** plus transparent rules judge every must-have in work context: depth,
recency and contradictions. It proposes up to five qualified candidates with exact quoted evidence, and **saves
nothing without human approval**.

- Specification: [SPEC.md](SPEC.md). Every requirement has an ID; [docs/TEST_PLAN.md](docs/TEST_PLAN.md) and
  [docs/EVAL_PLAN.md](docs/EVAL_PLAN.md) trace back to them.
- Engineering note: [docs/ENGINEERING_NOTE.md](docs/ENGINEERING_NOTE.md) (architecture, state, models, results,
  limitations, scale design).
- Build log: [docs/LOOP_LOG.md](docs/LOOP_LOG.md). Every loop iteration: the failure, its cause, the fix and the
  measured impact.
- AI usage: [docs/AI_LOG.md](docs/AI_LOG.md).

## Results

Live on the Groq free tier (gpt-oss-120b / gpt-oss-20b), 5 briefs × 2 runs per variant
([report](eval/reports/20261204-201713-live/summary.md)):

| | nDCG@5 | violations / run | verdict agreement | exact quotes | tokens / run | latency median |
|---|---|---|---|---|---|---|
| B0: LLM judges every candidate | 0.668 | 1.0 | 0.897 | 0.39 | 16,716 | 179 s |
| B1: adaptive agent + evidence scorer | **0.804** | **0** | **0.986** | **1.00** | **3,009 (−82%)** | **6.1 s** |

Offline (deterministic, n=3): B1 nDCG 0.986 vs B0-keyword 0.577. On held-out labels the evidence scorer reaches
macro-F1 1.00 against keyword matching's 0.61. All 12 agentic journeys pass (55/55 checks). There are 209 tests. Three
live B1 runs were affected by two issues that are now fixed and covered by regression tests, but not yet re-measured
live because the daily quota ran out. See [docs/ENGINEERING_NOTE.md](docs/ENGINEERING_NOTE.md).

## Setup (about 10 minutes, no credentials)

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
python -m pytest                   # 209 tests, offline, deterministic (about 3-4 minutes)
```

Everything runs **offline by default**. With no API key, the LLM-dependent steps use deterministic fallbacks: a rule
brief parser and a policy planner. The ONNX embedding model (bge-small, 34MB) is downloaded on first use. If it can't
be downloaded, a hashing embedder is used, and tests always force the hashing embedder.

> Windows with App Control policies: if `cryptography` fails to load a DLL, `pip install "cryptography<51"`.

## Run it

```bash
python -m hiresense.api                         # HTTP API on http://127.0.0.1:8000  (OpenAPI docs at /docs)
python -m clients.mcp_client_demo               # independent MCP client over stdio (lists, searches, reads, save refused)
python -m eval.scenarios                        # 12 scripted recruiter journeys (E1-E12) -> outputs/
python -m eval.run_eval --variant both --runs 3 # baseline B0 vs improved B1 -> eval/reports/<timestamp>-<mode>/
python -m hiresense.evidence.train --embedder onnx   # retrain the evidence scorer (tune split only)
```

A typical session against the API:

```bash
curl -X POST localhost:8000/runs -H "content-type: application/json" -d '{"brief_id":"b2"}'      # vague brief -> questions
curl -X POST localhost:8000/runs/<id>/clarify -d '{"answers":{"q1":"Backend. Python and AWS are must-haves.","q2":"Pune","q3":"3+ years"}}' -H "content-type: application/json"
curl localhost:8000/runs/<id>/results                                                           # shortlist + provisional + evidence
curl -X POST localhost:8000/runs/<id>/refine  -d '{"feedback":[{"type":"reject_candidate","profile_id":"P058","reason":"..."}]}' -H "content-type: application/json"
curl -X POST localhost:8000/runs/<id>/approve -d '{"target":"shortlist","approver":"me"}' -H "content-type: application/json"
curl localhost:8000/runs/<id>/trace
```

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| POST | `/runs` | Start: `{brief_id}` or `{brief_text}`, optional `variant`, `budgets` |
| GET | `/runs/{id}` | Inspect: state, spec, questions, proposal, strategy history, budget use |
| POST | `/runs/{id}/clarify` | `{answers}` or `{skip: true}` |
| POST | `/runs/{id}/refine` | Recruiter feedback and/or must-have changes (a change becomes a proposal) |
| POST | `/runs/{id}/approve` · `/reject` | `{target: shortlist \| proposal, approver}` |
| POST | `/runs/{id}/scenarios` | Strict vs relaxed search comparison |
| GET | `/runs/{id}/results` · `/trace` | Shortlist, provisional list, diffs, scenarios · ordered trace events and totals |

All mutating calls accept an `Idempotency-Key` header.

## Run your own (unseen) inputs

Put a `profiles.json` and a `briefs.json` in the same format into a folder, then:

```bash
python -m hiresense.run_briefs --data-dir path/to/folder [--approve-proposals]
```

It first reports whether the LLM is reachable (live) or that it's running offline. A bad key or model name is shown
up front, not silently replaced by fallbacks. It then runs every brief through the HTTP API with a scripted
recruiter: vague briefs are skipped to stated defaults, which are listed as assumptions, and agent requirement-change
proposals are rejected unless you pass `--approve-proposals`. It prints each shortlist with confidence, provisional
candidates with their unknown must-haves, and token use. `run.json`, `results.json` and `trace.jsonl` are written per
brief. Nothing is approved or saved. For interactive use (answer questions, give feedback, approve), start the API.
To serve your corpus from the API itself, set `HIRESENSE_DATA_DIR=path/to/folder`.

## Live mode (your own key)

```bash
copy .env.example .env    # then set HIRESENSE_LLM_API_KEY
```

The client works with any OpenAI-compatible endpoint (`HIRESENSE_LLM_BASE_URL`, `HIRESENSE_LLM_MODEL`,
`HIRESENSE_LLM_MODEL_LIGHT`, `HIRESENSE_LLM_API_KEY`). The default is the Groq free tier: `openai/gpt-oss-120b` for
brief parsing and planning, and `openai/gpt-oss-20b` for evidence judging. A client-side rate limiter stays under
free-tier tokens-per-minute. `HIRESENSE_LLM_MODE=replay` caches responses for free re-runs during development; measured
numbers never use replay.

## Repository map

```
hiresense/   agent/{brief,planner,loop,judge}.py  evidence/{units,features,scorer,verdicts,train}.py
             mcp_server.py  gateway.py  service.py  api.py  ranking.py  baseline.py  llm/client.py  safety.py ...
data/        profiles.json (250)  briefs.json (5)  brief_meta.json  messy_manifest.json  silver_truth.json
eval/        labels/ (rubric, 150 gold labels, 20/10 split)  run_eval.py  scenarios.py  scorer_eval.py  reports/
models/      evidence_scorer_{onnx,hash}.json   (plain JSON weights, no pickle)
outputs/     live/ (real gpt-oss runs, all 5 briefs) + E1..E12 journeys; see outputs/README.md
tools/       gen_data.py (seeded generator)  select_label_pool.py  label_view.py
clients/     mcp_client_demo.py (independent MCP client)
```
