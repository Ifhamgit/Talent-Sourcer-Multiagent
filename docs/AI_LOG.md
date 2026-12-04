# AI usage disclosure (DEL-04)

The assignment welcomes AI coding tools as long as they are disclosed. This file says what was AI-assisted, what was
decided by the candidate, and where AI output was wrong and had to be corrected.

## Tool

**Claude Code** (Anthropic, Claude Opus model) in VS Code, used as a pair programmer for the whole build.

## Who decided what

| Area | Candidate (human) | AI assistant |
|---|---|---|
| Method | Required spec-driven, then test-driven, then loop engineering, then review. Approved spec v1.0 before any code. Asked for categorised tests (happy, unhappy, edge, latency, hacking, …) and whole-journey evals. | Drafted SPEC/TEST_PLAN/EVAL_PLAN for approval. Ran the red→green loop. Kept LOOP_LOG and the spec changelog. |
| Model choice | "Balanced: accurate, and doesn't run out of quota while testing." | Researched the Groq free-tier limits. Proposed gpt-oss-120b for planning and gpt-oss-20b for judging, because quotas are per model. |
| Embeddings, labels, as-of date | Delegated ("use what you think is best"). | fastembed → onnxruntime (App Control blocked fastembed's DLLs). As-of 2026-12, ±0.5 years. |
| Data | — | Wrote the seeded template generator, with no LLM in data generation. |
| **Labels** | Spot-checks ≥15 labels (pending: see below). | **Drafted all 150 gold labels** by applying the written rubric to profile text, without reading the generator's silver truth or messy manifest. Labels were committed (92f4beb) before any scorer code existed. |
| Code | Reviews; final say on design. | Wrote the code and tests. |

## Where the AI was wrong (and how it was caught)

Every item below was caught by a failing test, a smoke run or an eval check, and is recorded in
[LOOP_LOG.md](LOOP_LOG.md):

1. **Misleading evidence accepted.** The first scorer treated "attended a Kafka workshop" as work evidence (probe 0/54).
   Fixed with hard-negative augmentation, a learn-vs-do prototype feature and standardisation (probe 66.7%). The
   residual cue-free cases are handled by an LLM verifier in live mode.
2. **Early stop traded away recall.** The agent stopped on page 1 while a grade-3 candidate was on page 2.
3. **Silly requirement proposal.** It proposed relaxing kernel-bypass to "linux/fpga". It now uses single-blocker counting.
4. **Regex escapes corrupted three times.** Shell heredocs turned `\b` into a backspace character, silently breaking
   word boundaries ("Misleading" would have matched "lead"). Caught by output inspection, fixed, and guarded by
   `tests/test_static.py`.
5. **Ambiguous title rewarded.** "Member of Technical *Staff*" matched the senior-title cue.
6. **Empty corpus treated as "no corpus".** `corpus or Corpus.load()` loaded the full corpus for an empty one.

## Human review still to do (before submission)

- [ ] Spot-check ≥15 gold labels (3 per brief) in `eval/labels/raw_labels.txt` and report the disagreement rate.
- [ ] Code review pass (the next stage of the method).
- [ ] Be ready to explain and change any part live.
