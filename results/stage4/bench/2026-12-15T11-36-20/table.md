# Bench 2026-12-15T11-36-20

Farmer farmer_a, 22 questions and the cold one (b01_law_limitation).

Main model haiku-5.5.

Warm requests: 66 answered of 66, runs: 3.

| Stage, s | n | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| first text (any step) | 66 | 4.33 | 11.88 | 15.54 |
| TTFT (the answer) | 66 | 4.33 | 11.88 | 15.54 |
| e2e | 66 | 5.40 | 13.64 | 18.28 |
| model calls | 66 | 4.71 | 9.69 | 11.32 |
| tools (search and rerank in them) | 66 | 0.03 | 10.52 | 11.25 |
| search | 66 | 0.00 | 0.19 | 0.28 |
| rerank | 66 | 0.00 | 10.36 | 11.03 |
| guardrails | 66 | 0.01 | 0.03 | 0.04 |
| other (service, graph, HTTP) | 66 | 0.03 | 0.04 | 0.04 |

Cold request (the first to a fresh service, not in the percentiles):

| Question | Outcome | TTFT, s | e2e, s | model, s | tools, s | rerank, s |
| --- | --- | --- | --- | --- | --- | --- |
| b01_law_limitation | done | 12.10 | 14.8 | 7.78 | 6.95 | 6.69 |

Cost (main model $0.1 / $0.5 per 1M input / output tokens; embeddings and rerank local, $0; no judge call in a request):

- per request: mean $0.0013, p95 $0.0027 (n=66)
- 1000 requests: $1.34
- the bench spent $0.0904
- prompt tokens read from the prompt cache: 93%, written to it: 7% (a read costs 0.1 of the input price, a write 1.25)

Fallback model used: 0 requests.
Not answered: none.
