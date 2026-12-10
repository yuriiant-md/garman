# Bench 2026-12-07T13-48-54

Farmer farmer_a, 22 questions and the cold one (b01_law_limitation).

Main model haiku-5.5.

Warm requests: 66 answered of 66, runs: 3.

| Stage, s | n | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| first text (any step) | 66 | 5.02 | 11.07 | 15.91 |
| TTFT (the answer) | 66 | 5.02 | 11.07 | 15.91 |
| e2e | 66 | 6.64 | 14.59 | 18.65 |
| model calls | 66 | 5.86 | 11.17 | 13.30 |
| tools (search and rerank in them) | 66 | 0.02 | 10.01 | 11.25 |
| search | 66 | 0.00 | 0.18 | 0.39 |
| rerank | 66 | 0.00 | 9.88 | 10.86 |
| guardrails | 66 | 0.01 | 0.03 | 0.04 |
| other (service, graph, HTTP) | 66 | 0.02 | 0.04 | 0.04 |

Cold request (the first to a fresh service, not in the percentiles):

| Question | Outcome | TTFT, s | e2e, s | model, s | tools, s | rerank, s |
| --- | --- | --- | --- | --- | --- | --- |
| b01_law_limitation | done | 18.66 | 21.8 | 10.88 | 17.74 | 16.69 |

Cost (main model $0.1 / $0.5 per 1M input / output tokens; embeddings and rerank local, $0; no judge call in a request):

- per request: mean $0.0055, p95 $0.0104 (n=66)
- 1000 requests: $5.54
- the bench spent $0.3727

Fallback model used: 0 requests.
Not answered: none.
