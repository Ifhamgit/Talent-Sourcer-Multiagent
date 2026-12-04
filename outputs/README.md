# Outputs and traces (assignment §06)

Each folder holds `run.json` (state, spec, questions, proposals, strategy history, approvals, budget use),
`results.json` (shortlist with per-must-have status and exact evidence, provisional list, excluded reasons, scenarios,
feedback diff, totals) and `trace.jsonl`. The trace is one event per action: type, chooser
(llm / policy / code / fallback / human), input and output summaries, decision, a short reason, tokens, cost, latency.
No chain-of-thought is stored.

## Live runs: real gpt-oss decisions (`live/`)

Exported from the live evaluation ([report](../eval/reports/20261204-201713-live/summary.md)). All five briefs, B0 and
B1, two runs each.

| Brief | What to look at |
|---|---|
| `b1_B1_improved_run*` (clear) | LLM brief parse validated by code, no questions, stops after reviewing the pool, 0 violations, ~2.2K tokens. Compare with `b1_B0_baseline_run*`: 20 LLM calls, ~21K tokens, 2–4 violations, JSON-fragment "quotes". |
| `b2_B1_improved_run1` (vague) | Clarifying questions, scripted answers, spec locked, shortlist. `run0` is the documented failure: the model inferred a "distributed systems" must from "scale our platform", leaving an empty shortlist (fixed, LOOP_LOG #10). |
| `b3_B1_improved_run*` (complex) | Leadership "led a team of ≥3" decided by rule with quotes, provisional candidates with "no team size" unknowns. |
| `b4_B1_improved_run*` (hard to fill) | **LLM-chosen strategy changes** (reorder by bottleneck → synonyms …), then an agent **proposal** to accept C++ for Rust, rejected by the scripted recruiter. `run1` shows the verifier dispute later fixed (LOOP_LOG #10). |
| `b5_B1_improved_run*` (transferable) | SRE/DevOps/infra backgrounds shortlisted for an ML-platform role. ML tooling is only a preference. |

## Scripted recruiter journeys (offline, deterministic: `E*`)

Regenerate with `python -m eval.scenarios`. All 55/55 hard checks pass ([scenario_suite.json](scenario_suite.json)).

| Assignment item | Folder |
|---|---|
| Clarification (answered) | `E2_vague_clarify` |
| Clarification (skipped → stated defaults) | `E3_vague_skip` |
| Adaptation, two strategy changes, stopping | `E5_hard_adapt_scenarios` (`run.json` → `strategy_history` with trigger signals) |
| Scenario comparison for the hard-to-fill brief | `E5_hard_adapt_scenarios/extra.json` (strict vs relaxed, counts, overlap, trade-offs) |
| Human approval of a must-have change | `E6a_proposal_rejected`, `E6b_proposal_approved` (spec v1 → v2, shortlist widens) |
| Complex brief | `E4_complex` |
| Transferable skills | `E7_transferable` |
| Recruiter feedback changes recommendations | `E8_feedback` (`extra.json`: before, after, diff with reasons) |
| Failure recovery (malformed LLM JSON ×2, a 429, failing tools) | `E9_failure_recovery` |
| Prompt injection in profiles and brief | `E10_injection` |
| Duplicate and concurrent requests | `E11_duplicates` |
| Budget exhaustion → partial shortlist | `E12_budget` |
| Approve → saved through MCP | `E1_clear_approve` |
