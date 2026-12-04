# Loop Log

One entry per build-loop iteration: the slice, the tests (red, then green), the eval
numbers, the decisions, and any spec changes. Newest at the bottom.

| # | Date | Slice | Tests (red → green) | Eval delta | Decision / spec change |
|---|---|---|---|---|---|
| 0 | 2026-12-04 | Spec v1.0, test plan (155 tests across 15 categories), eval plan (12 agentic journeys), labelling rubric | — | — | Awaiting user approval of spec before S1 |
| 1 | 2026-12-04 | S1 data + normalisation | 29 red → 29 green | — | Corpus: 250 profiles, 5 briefs, all 9 messy categories ≥3. Gold labels later showed some planted "qualified" B5 profiles are really *shallow* (12–20 month jobs with no depth cue): silver ≠ gold, kept as a synthetic-data limitation. |
| 2 | 2026-12-04 | S2 safety, units, search, store, MCP | 35 red → 64 green | — | "Operating system: Linux" was a false-positive injection, so the role-marker pattern is now position-anchored. The sentence splitter broke "ASP.NET" and was fixed **before** labelling (unit indices are label references). fastembed is blocked by App Control, so we use onnxruntime+tokenizers directly (spec v1.1). |
| 3 | 2026-12-04 | Labels | — | — | 150 labels, frozen and committed (92f4beb) before any scorer code. Rubric rules 5/7 were made operational during labelling (pre-tuning). |
| 4 | 2026-12-04 | S3 scorer v1 | 34 red → 33 green, 1 red | Holdout skill-verdict macro-F1: scorer 0.980 vs keyword 0.614 | **Failure:** "Attended a two-day Kafka workshop" was scored as genuine evidence (p≈0.75). Probe (54 weak phrasings in 9 skills, wording unseen in training): **0/54** rejected. Cause: only ~4 misleading negatives in tune, so the lexical weight (+7.3) swamps the weak-cue weight (−1.3). |
| 5 | 2026-12-04 | S3 scorer v2 | 98 green | Probe weak rejection **0% → 66.7%** (hash and onnx), genuine controls 100% → 100%, holdout macro-F1 0.980 → **1.000**, met-precision 1.0 | Fix: (a) generic hard-negative augmentation (8 templates × 20 skills, distinct from probe wording); (b) skill-neutral `learn_vs_do` prototype feature; (c) standardise before L2 so the small-range semantic feature keeps weight (onnx coef −0.56 → −2.45). Residual: cue-free phrasings ("brown-bag sessions", "hoping to gain…") still pass. Not tuned further: that would be fitting the probe. The risk is handled by design instead: live mode LLM-verifies shortlist evidence (spec v1.2, AI-06). |

