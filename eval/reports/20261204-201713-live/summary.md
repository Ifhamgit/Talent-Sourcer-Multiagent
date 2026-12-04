# Eval report 20261204-201713

## Conditions

```
{
 "date": "2026-12-04T20:43:59",
 "llm_mode": "live",
 "primary_model": "openai/gpt-oss-120b",
 "light_model": "openai/gpt-oss-20b",
 "base_url": "https://api.groq.com/openai/v1",
 "embedder": "auto",
 "machine": "Windows 11 / Intel64 Family 6 Model 183 Stepping 1, GenuineIntel / 20 cpus",
 "python": "3.12.10",
 "as_of": "2026-12"
}
```

## Overall (mean over runs)

| variant | must R | must P | recall@pool (gold) | nDCG@5 | P@5 | exact quotes | supported quotes | verdict agree | violations | LLM calls | tokens | cost $ | tool calls | strategy changes | latency median / P95 (s) | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1.0 | 1.0 | 0.9714 | 0.6681 | 0.6 | 0.3948 | 0.9302 | 0.8974 | 1.0 | 16.6 | 16716.4 | 0.003 | 16.7 | 0.0 | 178.5765 / 186.521 | 10 |
| improved | 1.0 | 0.98 | 1.0 | 0.8041 | 0.68 | 1.0 | 1.0 | 0.9858 | 0.0 | 3.1 | 3009.3 | 0.0008 | 23.5 | 0.6 | 6.0955 / 31.453 | 10 |

## Per brief

| variant | must R | must P | recall@pool (gold) | nDCG@5 | P@5 | exact quotes | supported quotes | verdict agree | violations | LLM calls | tokens | cost $ | tool calls | strategy changes | latency median / P95 (s) | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline/b1 | 1.0 | 1.0 | 0.8571 | 0.5814 | 0.5 | 0.2118 | 0.8358 | 0.7467 | 3.0 | 19.5 | 21098.5 | 0.0038 | 20.5 | 0.0 | 182.2895 / 184.527 | 2 |
| baseline/b2 | 1.0 | 1.0 | 1.0 | 0.6386 | 0.8 | 0.7223 | 0.8889 | 0.875 | 0.0 | 18.5 | 16597.5 | 0.0026 | 18.0 | 0.0 | 179.084 / 181.067 | 2 |
| baseline/b3 | 1.0 | 1.0 | 1.0 | 0.8449 | 0.8 | 0.4286 | 0.9822 | 0.9714 | 2.0 | 14.0 | 15528.5 | 0.0028 | 14.0 | 0.0 | 123.7175 / 124.295 | 2 |
| baseline/b4 | 1.0 | 1.0 | 1.0 | 0.7727 | 0.3 | 0.25 | 1.0 | 1.0 | 0.0 | 10.5 | 10433.0 | 0.0021 | 10.0 | 0.0 | 81.7595 / 98.77 | 2 |
| baseline/b5 | 1.0 | 1.0 | 1.0 | 0.5027 | 0.6 | 0.3611 | 0.9444 | 0.8938 | 0.0 | 20.5 | 19924.5 | 0.0037 | 21.0 | 0.0 | 185.347 / 186.521 | 2 |
| improved/b1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 2.0 | 2245.5 | 0.0006 | 29.0 | 0.0 | 17.29 / 31.453 | 2 |
| improved/b2 | 1.0 | 0.9 | 1.0 | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 0.0 | 2.5 | 1927.0 | 0.0005 | 19.5 | 1.0 | 3.7255 / 3.817 | 2 |
| improved/b3 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 2.5 | 3186.5 | 0.001 | 14.0 | 0.0 | 8.426 / 11.841 | 2 |
| improved/b4 | 1.0 | 1.0 | 1.0 | 0.7727 | 0.3 | 1.0 | 1.0 | 0.95 | 0.0 | 6.0 | 4816.5 | 0.0012 | 13.0 | 2.0 | 6.109 / 7.138 | 2 |
| improved/b5 | 1.0 | 1.0 | 1.0 | 0.748 | 0.6 | 1.0 | 1.0 | 0.9861 | 0.0 | 2.5 | 2871.0 | 0.0008 | 42.0 | 0.0 | 13.596 / 20.081 | 2 |

## Evidence scorer (holdout skill verdicts)

scorer macro-F1 1.0 / met-precision 1.0 vs keyword macro-F1 0.6142 / met-precision 0.7759 (n=120, embedder onnx)

Misleading-description probe: weak rejected 0.6667, genuine accepted 1.0

**Token reduction B1 vs B0: 82.0%**

