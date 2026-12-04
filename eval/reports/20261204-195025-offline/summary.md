# Eval report 20261204-195025

## Conditions

```
{
 "date": "2026-12-04T19:50:28",
 "llm_mode": "offline",
 "primary_model": null,
 "light_model": null,
 "base_url": null,
 "embedder": "hash",
 "machine": "Windows 11 / Intel64 Family 6 Model 183 Stepping 1, GenuineIntel / 20 cpus",
 "python": "3.12.10",
 "as_of": "2026-12"
}
```

## Overall (mean over runs)

| variant | must R | must P | recall@pool (gold) | nDCG@5 | P@5 | exact quotes | verdict agree | violations | LLM calls | tokens | cost $ | tool calls | strategy changes | latency median / P95 (s) | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1.0 | 1.0 | 1.0 | 0.5771 | 0.56 | 1.0 | 0.8837 | 1.8 | 0.0 | 0.0 | 0.0 | 20.2 | 0.0 | 0.059 / 0.314 | 15 |
| improved | 1.0 | 1.0 | 1.0 | 0.9863 | 0.84 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 23.2 | 0.4 | 0.072 / 0.124 | 15 |

## Per brief

| variant | must R | must P | recall@pool (gold) | nDCG@5 | P@5 | exact quotes | verdict agree | violations | LLM calls | tokens | cost $ | tool calls | strategy changes | latency median / P95 (s) | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline/b1 | 1.0 | 1.0 | 1.0 | 0.5158 | 0.4 | 1.0 | 0.76 | 4.0 | 0.0 | 0.0 | 0.0 | 28.0 | 0.0 | 0.063 / 0.314 | 3 |
| baseline/b2 | 1.0 | 1.0 | 1.0 | 0.6285 | 0.8 | 1.0 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 18.0 | 0.0 | 0.062 / 0.073 | 3 |
| baseline/b3 | 1.0 | 1.0 | 1.0 | 0.7565 | 0.8 | 1.0 | 0.95 | 2.0 | 0.0 | 0.0 | 0.0 | 14.0 | 0.0 | 0.05 / 0.054 | 3 |
| baseline/b4 | 1.0 | 1.0 | 1.0 | 0.6643 | 0.4 | 1.0 | 0.9333 | 2.0 | 0.0 | 0.0 | 0.0 | 10.0 | 0.0 | 0.037 / 0.039 | 3 |
| baseline/b5 | 1.0 | 1.0 | 1.0 | 0.3203 | 0.4 | 1.0 | 0.875 | 1.0 | 0.0 | 0.0 | 0.0 | 31.0 | 0.0 | 0.059 / 0.062 | 3 |
| improved/b1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 29.0 | 0.0 | 0.093 / 0.097 | 3 |
| improved/b2 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 18.0 | 0.0 | 0.072 / 0.074 | 3 |
| improved/b3 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 | 0.0 | 0.066 / 0.067 | 3 |
| improved/b4 | 1.0 | 1.0 | 1.0 | 0.958 | 0.4 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 13.0 | 2.0 | 0.065 / 0.066 | 3 |
| improved/b5 | 1.0 | 1.0 | 1.0 | 0.9735 | 0.8 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 42.0 | 0.0 | 0.117 / 0.124 | 3 |

## Evidence scorer (holdout skill verdicts)

scorer macro-F1 1.0 / met-precision 1.0 vs keyword macro-F1 0.6142 / met-precision 0.7759 (n=120, embedder hash)

Misleading-description probe: weak rejected 0.6667, genuine accepted 1.0

