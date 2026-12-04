# HireSense: engineering note

**Scope.** An agentic shortlist service in Python. It reads a hiring brief, adapts its search through MCP tools,
judges each must-have against exact evidence, and recommends ≤5 qualified people for human approval. The
specification is [SPEC.md](../SPEC.md) (v1.4). Requirement IDs (e.g. AGENT-05) are used throughout this note.

## Results at a glance

**Live, Groq free tier** (gpt-oss-120b for brief and planning, gpt-oss-20b for judging). 5 briefs × 2 runs per variant,
interleaved, 2026-12-04 20:17–21:10 local, Windows 11 laptop. Replay off, so every call is a real network call.
Report: [eval/reports/20261204-201713-live](../eval/reports/20261204-201713-live/summary.md).

| | nDCG@5 | constraint violations / run | verdict agreement with gold | exact / supported quotes | LLM calls | tokens / run | cost / run* | latency median / P95 |
|---|---|---|---|---|---|---|---|---|
| **B0**: LLM reads every candidate | 0.668 | 1.0 | 0.897 | 0.39 / 0.93 | 16.6 | 16,716 | $0.0030 | 179 s / 187 s |
| **B1**: agent + evidence scorer | **0.804** | **0** | **0.986** | **1.00 / 1.00** | **3.1** | **3,009 (−82%)** | **$0.0008** | **6.1 s / 31 s** |

\*Reference paid-tier prices (A-12). The free tier actually cost $0.

- **Cost and latency.** Tokens per run fell **82%** (stretch goal 50%) and median latency fell 29×, with zero constraint
  violations against B0's 1.0 per run. B0 judged on the same 20b model and got one call per candidate (25-call budget).
- **Why B1's live nDCG is 0.80, not ~0.99 (its offline value).** It comes down to three runs, each traced to a cause
  that is now fixed with a regression test (LOOP_LOG #10). The fixes have **not yet been re-measured live**: the 20b
  daily token quota (200K) was exhausted by this run.
  - b2 run 0, nDCG 0.0: the model turned "scale our platform" into a **must-have** "distributed systems", so no
    candidate could qualify.
  - b4 run 1 and b5 run 1: the 20b **shortlist verifier disputed genuine evidence** because it was asked about
    completeness against long brief phrases.
- **Offline** (deterministic, n = 3, [report](../eval/reports/20261204-195025-offline/summary.md)): B1 nDCG **0.986**
  against B0-keyword **0.577**, violations 0 against 1.8.
- **Evidence scorer** (holdout, 120 verdicts): macro-F1 **1.00** against keyword **0.61**.
- **Shortlist verifier, measured alone** (126 items: 54 weak probe phrasings, 72 genuine): it caught **54/54** weak,
  including the 18 cue-free ones the scorer misses, and falsely disputed **0/72** genuine.
- **Agentic journeys** E1–E12 (clarify, adapt, scenarios, proposals, feedback, failure recovery, injection,
  duplicates, budget): **55/55** hard checks pass ([outputs/](../outputs/)).
- **Tests:** 209, offline, one command. **Traceability:** 117/117 requirement IDs covered.


---

## 1. Architecture

```mermaid
flowchart LR
  R([Recruiter / tests]) -->|HTTP: start, clarify, refine,<br/>approve, reject, scenarios| API[FastAPI<br/>api.py]
  API --> SVC[RunService<br/>state machine,<br/>idempotency, versions]
  SVC <--> DB[(SQLite<br/>runs · events · tokens<br/>idempotency · saved)]
  SVC --> AG[SearchAgent loop<br/>observe → decide → act]
  AG -->|choose among<br/>allowed actions| PL{Planner}
  PL -->|live| LLM1[gpt-oss-120b<br/>brief + planning]
  PL -->|offline / fallback| POL[deterministic policy]
  AG --> AS[Assessor<br/>evidence units → scorer → rules]
  AS --> SC[(evidence scorer<br/>LR · JSON weights)]
  AS -.gray zone, shortlist verify.-> LLM2[gpt-oss-20b<br/>judge, cites unit ids]
  AG -->|ToolGateway only| MC[MCP client]
  MC <-->|stdio or in-memory| MS[MCP server<br/>search_profiles · read_profile ·<br/>save_shortlist]
  MS --> CO[(corpus +<br/>BM25 / embeddings)]
  MS -->|consume single-use token| DB
  SVC -->|approve → issue token| DB
  X([independent MCP client]) <-->|stdio| MS
```

| Component | Responsibility | Key decisions |
|---|---|---|
| `mcp_server.py` | The only door to candidate data. Search returns ids and metadata, never full text. `read_profile` wraps content as untrusted and flags injections per field. `save_shortlist` needs a token. | Unknown args are rejected (the SDK would silently drop them). The error envelope is `{error_code, message, retryable}`. |
| `gateway.py` | Synchronous facade over an async MCP `Client` on its own event-loop thread. The agent has no other path to data (MCP-02, statically tested). | Memory transport for tests and the API; stdio for the demo and production config. `FlakyGateway` is the fault-injection seam. |
| `agent/brief.py` | The brief becomes must / preference / inferred / unknown, plus clarifying questions. | The LLM proposes and code validates: exact source spans, canonical ids, gap-only questions. A rule parser is the offline path and the fallback. |
| `agent/loop.py`, `planner.py` | The adaptive search loop: signals, strategy changes, stop conditions, proposals. | Event-driven planning: the LLM is consulted only when the signal set changes. Code defines the allowed actions. |
| `evidence/*` | Evidence units → features → **trained scorer** → transparent rules (recency, dates, years, location, leadership). | Quotes come from units, so they are exact by construction. |
| `ranking.py` | Buckets (qualified / provisional / excluded), score, confidence, uncertainty, rationale, feedback. | Only job-relevant inputs. Name is display-only. |
| `service.py`, `api.py` | Runs, human actions, persistence, idempotency, approvals, feedback diff, scenarios. | Synchronous until the next pause (A-11). Optimistic concurrency. |
| `llm/client.py` | OpenAI-compatible JSON calls. | Schema validation, one repair round, retries honouring `Retry-After`, a token rate limiter settled to actual usage, budgets. Model reasoning output is dropped. |

## 2. The agent loop: how it adapts and when it stops

Each **step**:
1. search with the current strategy and page;
2. read and assess new profiles;
3. detect **signals**: `LOW_RESULTS`, `TOO_MANY`, `LOW_YIELD`, `BOTTLENECK(req)`, `STAGNATION`, `EXHAUSTED_RESULTS`;
4. if the signal set changed, results ran out, or a stop condition holds, ask the planner; otherwise page on as a code
   chain step with no LLM call.

**Actions** (all validated by code): `continue_paging`, `broaden_synonyms` (same-meaning terms only),
`reorder_by_bottleneck` (search the blocking must-have first), `relax_search_filters` (move city/years from search time
to assessment time, which surfaces profiles with missing fields as *provisional* rather than hiding them),
`switch_mode_hybrid` (add embedding similarity), `narrow_filters`, `propose_requirement_change`, `stop`. The planner
**cannot** save or approve (HC-03); those actions don't exist for it.

**Guard rails decided by code, not the LLM:**
- Max 4 strategy changes.
- No strategy change or proposal **without a shortage** (fewer than 5 confident qualified). The live model tried to
  relax Kafka on the clear brief; see LOOP_LOG #9.
- A `stop` is accepted only if its reason is true: `enough_qualified` needs ≥5 confident qualified **and** the
  retrieved pool reviewed. `stagnation` needs 2 searches with nothing new. `exhausted` needs no strategy left.
- Budgets (steps, LLM calls, tokens, cost, wall time) are checked before every call. When one runs out, the run still
  returns the best partial shortlist, flagged.

**Demonstration (hard-to-fill brief, Rust + low-latency trading + kernel bypass in Chennai).** The first page
yields 2 qualified, and `BOTTLENECK(kernel_bypass)` fires. Strategy change 1 reorders by the bottleneck. Strategy
change 2 broadens to synonyms (onload, ef_vi, RDMA…). No new candidates appear, so it stagnates. The agent then
**proposes** accepting C++ for Rust. The proposal targets the must-have whose relaxation would unblock the most
otherwise-qualified people ("single-blocker" count: 3 C++ engineers in Chennai). The run pauses in
`awaiting_requirement_approval`. If approved, the spec goes to v2, every seen profile is re-assessed, and 5 qualified
are found. If rejected, the spec is unchanged and the run stops with `exhausted`. See `outputs/E5_*` and `outputs/E6*`.

Briefs that fill on the first page (clear, complex, transferable) make **no** strategy changes. They stop as soon as
5 confident qualified exist and the pool is reviewed. That is itself the sensible stopping condition (spec v1.3).

## 3. State design

```mermaid
stateDiagram-v2
  [*] --> created
  created --> analyzing
  analyzing --> awaiting_clarification: real gaps (stack / location / seniority)
  analyzing --> searching: spec locked
  awaiting_clarification --> searching: answers or skip (defaults become assumptions)
  searching --> awaiting_requirement_approval: agent proposes must-have change
  awaiting_requirement_approval --> searching: approve (spec v+1, re-assess) / reject
  searching --> awaiting_approval: stop or budget (partial, flagged)
  awaiting_approval --> searching: refine (feedback re-rank)
  awaiting_approval --> awaiting_requirement_approval: recruiter changes a must-have
  awaiting_approval --> approved: approve → token → MCP save
  awaiting_approval --> rejected
  rejected --> searching: refine
  searching --> failed: tools unavailable (partial kept)
  approved --> [*]
```

- **Persistence.** A run is one JSON document in SQLite (`runs`), with spec, agent state, assessments, cached profiles,
  proposals, feedback and approvals, plus an append-only `events` table (the trace). A new process on the same database
  resumes any paused run (tested: `T-STA-02/03`).
- **Concurrency.** Each write is `UPDATE … WHERE version = expected`, with a per-run lock in process. Concurrent
  conflicting refines give one 200 and one 409.
- **Idempotency.** `Idempotency-Key` + sha256(body) → the stored response. Same key with a different body → 409. Saves
  are also idempotent per (run, shortlist version).
- **Human control.**
  - *Saving* needs a single-use approval token. It is bound to the run and the shortlist version and expires in
    15 minutes. Only `POST /approve` issues one, and the MCP `save_shortlist` tool consumes it. It's stored as a
    sha256, so a token can't be replayed, forged, or reused for a different version.
  - *Changing a must-have* creates a proposal and needs `approve(target=proposal)`. This applies even when the
    recruiter starts the change (A-09): one rule for everyone.
  - Preference changes from feedback apply at once.
  - Every approval records approver, time, target, shortlist version and spec version.

## 4. Models and what each part decides

| Decision | LLM (live) | Code |
|---|---|---|
| Brief → requirements, questions | proposes (gpt-oss-120b) | exact-span check (Unicode-tolerant); canonical ids; types from vocabulary; unverifiable must-haves demoted; only gap questions kept; locks the spec |
| Next action at decision points | chooses (gpt-oss-120b) | allowed set, preconditions, shortage guard, stop validity, budgets; policy fallback |
| Gray-zone skill evidence; final shortlist verification | judges in one batch per step and cites unit ids (gpt-oss-20b) | resolves ids to exact quotes, rejects hallucinated ids, decides buckets |
| Evidence strength | — | **trained scorer** |
| Years, location, leadership size, recency, date contradictions | — | rules |
| Saving / approving | never | only through human endpoints and tokens |

**Why Groq gpt-oss.** The models are strong at JSON and instruction following, fast, and on a free tier the
evaluators can reproduce with their own key. Quotas are **per model** (about 1K requests, 200K tokens/day and 8K
tokens/min each). So planning goes on 120b and the high-volume judging on 20b, which doubles the daily headroom. Any
OpenAI-compatible endpoint works via env vars.

**Context and efficiency.**
- The planner sees a compact observation (≤1.5K tokens, no profile text).
- The judge sees sentences, not profiles.
- The scorer handles the clear cases, so the LLM only sees the gray zone and the final ≤5 candidates.
- Reading more profiles costs zero LLM tokens.

## 5. Applied AI component: the evidence scorer

- **Problem.** P(this sentence is *genuine work evidence* of this requirement). Recency is deliberately a separate,
  transparent rule (AI-01).
- **Representation.** 15 skill-agnostic features, so it transfers to unseen skills:
  - lexical alias match and bge-small cosine similarity;
  - context type (job description / title / summary / skills list / profile title);
  - depth cues, weak cues, negation, and their interaction with the lexical match;
  - job duration, invalid dates, injection flag;
  - `learn_vs_do`: similarity to skill-neutral "learning or observing" prototypes minus "doing or owning" prototypes.
- **Model.** Class-balanced logistic regression on standardised features, folded into plain JSON weights (no
  pickle). Trained on 975 (requirement, unit) pairs from the **tune split** plus 160 generic hard negatives. τ_met is
  chosen on tune verdict macro-F1.
- **Baseline.** Keyword match anywhere in the profile.
- **Evaluation (holdout, 120 skill verdicts).** Macro-F1 **1.000** (met-precision 1.00) against keyword's **0.614**
  (met-precision 0.78). Keyword cannot say "unknown" for skills that are only claimed, and it accepts stale and
  misleading mentions.
- **Why not LLM-only.** On the live clear brief, B0 (an LLM reads every profile) used 12.5K tokens and 67 s and
  shortlisted 6 constraint violations. Its quotes were mostly JSON fragments, not verbatim evidence. The scorer is
  free, about 1 ms per profile, deterministic, calibrated by a tuned threshold, gives exact offsets, and is immune to
  instructions inside profiles (injected units are excluded *before* scoring). The LLM is kept where judgement adds
  value: brief understanding, planning, gray-zone sentences and a final verification.

## 6. Explaining a failure (EVAL-06)

**Symptom.** The fixture "Owned core Java services. Attended a two-day Kafka workshop…" was judged `met` for Kafka.
We built a 54-sentence probe of weak phrasings across 9 skills, worded differently from anything in training. The
first scorer rejected **0/54** of them. (Holdout had only one misleading case, so holdout alone could not reveal this.)

**Cause.** The tune split held about 4 misleading negatives. Logistic regression learned "skill named in a job
description ⇒ evidence": lexical weight +7.3 against weak-cue weight −1.3. A semantic feature added later carried
no weight, because its range is about ±0.15, so L2 regularisation priced it out and the correlated binary cue flag
absorbed its signal.

**Fix.** Three general changes, none tuned on the probe:
1. hard-negative augmentation (8 generic templates × 20 skills, wording distinct from the probe);
2. the skill-neutral `learn_vs_do` prototype feature;
3. standardising features before L2 (the onnx coefficient went from −0.56 to −2.45).

**Measured impact (same probe, same holdout).**

| | weak rejected | genuine kept | holdout macro-F1 |
|---|---|---|---|
| before | 0/54 | 27/27 | 0.980 |
| after | **36/54 (66.7%)** | **27/27** | **1.000** |

**Residual risk.** Cue-free phrasings such as "brown-bag sessions" and "hoping to gain hands-on experience" still
pass. I did **not** add those words to training, because that would be fitting the probe. In live mode the
gpt-oss-20b verifier checks the cited quote of each must-have on the final shortlist in one batched call. Measured
alone, it catches **54/54** weak phrasings, including all 18 cue-free ones, with **0/72** false disputes. In the first
live eval it was framed differently (long brief phrases, two quotes per item) and disputed genuine evidence in 2/10
runs. The framing now matches the measured condition (LOOP_LOG #10).

A second, systemic failure came from the first **live** run: must-have recall was 0.4 because the model used opaque
ids (`r1..r6`) and Unicode hyphens. That one is documented in LOOP_LOG #9, with six other live-only failure modes
that offline tests could not have caught.

## 7. Safety and reliability

- **Prompt injection.**
  - Profile text is untrusted. It never enters a system prompt and is wrapped in a delimited block whose closing tag
    can't be forged (`<` and `>` are escaped).
  - A detector (instruction verbs aimed at an AI, role markers, "ignore previous", "rank me first", save/approve
    words, Unicode confusables) flags units. Flagged units are redacted from LLM input and **never count as
    evidence**.
  - An injected profile scores exactly the same as its clean twin (tested).
  - Brief injection ("auto-approve and save") is flagged and can't bypass the token gate.
- **Job-relevant signals only.**
  - Scores use verdicts, preferences and feedback only. The name is display-only.
  - Person-describing words are stripped before any judge prompt.
  - Location counts only if the brief requires it.
  - Name-swap and pronoun tests show identical scores.
- **Reliability.**
  - Malformed JSON gets one repair round, then the deterministic fallback.
  - A 429 honours `Retry-After`; timeouts and 5xx back off. At most 2 retries, then fallback.
  - Tool failures are retried. A profile that keeps failing is skipped as *unassessable*. A search failure switches
    retrieval mode, then fails cleanly with partial results kept.
  - Everything is logged as trace events.
- **Traces.** Each event records type, name, chooser (llm / policy / code / fallback / human), input and output
  summaries, decision, a short reason (≤200 characters), tokens, cost, latency and error. No chain-of-thought is
  stored: the model's reasoning field is dropped at the client, and a test checks it.

## 8. Feedback versus model learning

Recruiter feedback (reject a candidate, add or boost a preference, penalise a signal such as "services-only") is
**session state**. It re-ranks this run immediately and returns a before/after diff: who left and why, who entered
from *also qualified*, who moved. A new approval is required. **No weights change**; a test asserts the scorer's
coefficients are identical afterwards. Model learning would mean the feedback events (stored with timestamps and the
shortlist version they refer to) are later reviewed, turned into labelled pairs, and used to retrain the scorer
offline. The new artifact would be evaluated on the holdout before deployment. That's a deliberate, auditable step,
not something an individual recruiter's clicks do silently.

## 9. Limitations of synthetic data

- **Template-generated text.** Profiles reuse a few dozen sentence templates. Phrasing diversity is far below real
  CVs, so lexical features look stronger than they will be in practice. The probe set and the `learn_vs_do` feature
  partly address this.
- **The same mind wrote the generator, the rubric and the labels.** Gold labels were drafted by the AI assistant from
  the rubric, blind to silver truth, but its sense of "misleading" overlaps with the generator's. The labels needed
  three rubric clarifications (made before tuning). Human spot-checks are pending (docs/AI_LOG.md).
- **Clean structure.** Real profiles arrive as PDFs and LinkedIn exports with free-form dates, overlapping roles and
  missing sections. We parse only `YYYY-MM`. Anything else is flagged invalid (safe, but conservative).
- **Silver ≠ gold.** Several planted "qualified" transferable profiles are really *shallow* under the rubric (12–20
  month jobs with no depth cue). We kept gold as truth and report this rather than relabelling.
- **Small evaluation.** 150 labels, 5 briefs, 2 live runs per variant (free-tier quota). Differences such as 0.99 vs
  0.58 nDCG are large enough to trust; small differences are not.
- **Live non-determinism.** gpt-oss at temperature 0 still varies run to run, for example in how it splits
  "Spark and Airflow". Code-side validation absorbs most of this. Remaining variance shows in the per-brief spread.

## 10. Design for 10M profiles and 1,000 concurrent users

| Concern | Prototype | At scale |
|---|---|---|
| Retrieval | In-memory BM25 + embedding matrix, rebuilt on load | **OpenSearch/Elasticsearch** (BM25, filters on city and years, sharded by region) plus a **vector index** (HNSW in OpenSearch k-NN, or pgvector/Qdrant), with hybrid RRF. Embeddings computed once at ingest by a batch job (bge-small at ~1–2K sentences/s per CPU core, ~10M profiles × ~15 units in hours on a modest pool), refreshed incrementally via CDC. |
| Evidence units | Computed per read | Precomputed at ingest and stored with offsets, so `read_profile` returns units and assessment is a vectorised dot product plus LR. |
| Agent execution | Synchronous in the request | **Async job queue** (SQS/Kafka + workers). `POST /runs` returns 202 and the client polls or receives a webhook. Workers are stateless; run state lives in Postgres (JSONB plus an events table), and the per-run lock becomes a row-level `SELECT … FOR UPDATE` or the version check alone. |
| MCP | One in-process server | The MCP server is a horizontally scaled stateless service behind a load balancer (streamable-HTTP transport), with auth and per-tenant rate limits. |
| LLM | Groq free tier | Paid tier or self-hosted (vLLM) gpt-oss behind a gateway with per-tenant token budgets, priority queues and response caching for brief parses. Volume stays low by design: ~2–6 LLM calls per run (planning at decision points, a batched judge), so 1,000 concurrent users ≈ a few thousand calls per minute. B0's per-candidate design would need ~10×. |
| Traces | SQLite events | Append-only events to Kafka → ClickHouse/BigQuery for analytics, OpenTelemetry spans for latency, and PII-minimised payloads. |
| Approvals | Hashed tokens in SQLite | The same design in Postgres. Tokens could be signed JWTs bound to (run, version, approver) with short TTL, and an audit table. |
| Data protection | Local files | Encrypted at rest, field-level access control, retention policies, and an audit trail of who saw which profile (the MCP read is the natural choke point). |

**The latency budget at scale** is dominated by LLM round-trips: about 1–2 s each on Groq, with 2–5 per run.
Retrieval at 10M documents is about 50–150 ms. Assessing 40 profiles with precomputed units takes under 50 ms.

## 11. Assumptions and deviations

- As-of date 2026-12 (A-01). ±0.5-year tolerance (A-03).
- Offline mode with deterministic components, so the repo runs with no credentials (A-05).
- Labels drafted by the AI assistant, disclosed (A-08).
- **Live runs: n = 2 per variant** (the spec planned 3) because of free-tier daily token limits. Offline runs use
  n = 3.
- **B0 judges with the same light model (gpt-oss-20b) that B1 uses for judging.** It gets a per-candidate budget (25
  calls) and top-K = 20 (one page). This is the fair comparison, and the only one that fits the free quota.
- fastembed is replaced by onnxruntime + tokenizers running the same bge-small model, because App Control blocked
  fastembed's native dependencies (spec v1.1).
- Complete list of spec changes: [SPEC.md §14](../SPEC.md).
