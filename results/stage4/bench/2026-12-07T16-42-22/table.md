# Bench 2026-12-07T16-42-22

Farmer farmer_a, 22 questions and the cold one (b01_law_limitation).

Main model haiku-5.5.

Warm requests: 66 answered of 66, runs: 3.

| Stage, s | n | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| first text (any step) | 66 | 5.29 | 12.40 | 18.54 |
| TTFT (the answer) | 66 | 5.29 | 12.40 | 18.54 |
| e2e | 66 | 7.04 | 15.06 | 21.44 |
| model calls | 66 | 6.02 | 10.81 | 12.31 |
| tools (search and rerank in them) | 66 | 0.03 | 10.51 | 11.22 |
| search | 66 | 0.00 | 0.16 | 0.23 |
| rerank | 66 | 0.00 | 10.22 | 11.06 |
| guardrails | 66 | 0.01 | 0.03 | 0.06 |
| other (service, graph, HTTP) | 66 | 0.03 | 0.04 | 0.04 |

Cold request (the first to a fresh service, not in the percentiles):

| Question | Outcome | TTFT, s | e2e, s | model, s | tools, s | rerank, s |
| --- | --- | --- | --- | --- | --- | --- |
| b01_law_limitation | done | 17.03 | 20.2 | 11.89 | 8.26 | 7.82 |

Cost (main model $0.1 / $0.5 per 1M input / output tokens; embeddings and rerank local, $0; no judge call in a request):

- per request: mean $0.0014, p95 $0.0027 (n=66)
- 1000 requests: $1.38
- the bench spent $0.0928
- prompt tokens read from the prompt cache: 93%, written to it: 7% (a read costs 0.1 of the input price, a write 1.25)

Fallback model used: 0 requests.
Not answered: none.
