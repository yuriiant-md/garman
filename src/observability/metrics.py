"""The service's metrics (#54), in the Prometheus text format at GET /metrics.

The four signals of a service:
- latency: garman_request_seconds{route}, and garman_stage_seconds{stage} for where it went;
- traffic: garman_requests_total{route,code}, garman_runs_total{outcome}, the tokens and the cost;
- errors: the codes of garman_requests_total (5xx, 429), garman_runs_total{outcome=unavailable
  |partial}, garman_provider_errors_total{kind}, garman_guardrail_blocks_total{check};
- saturation: garman_requests_in_flight, garman_budget_used_ratio (the key nearest to its day's
  budget), garman_limit_hits_total{limit}.

The share of "don't know" answers: runs a limit or an error ended before the model's answer,
    sum(rate(garman_runs_total{outcome="partial"}[1h])) / sum(rate(garman_runs_total[1h]))

No label holds a farmer, a key or a question: the page is open (no API key), and a label of
unbounded values would grow the memory of the service and of Prometheus without end.

Each Metrics has its own registry, so every app and every test counts from zero. Money is summed
here in Python from the trace, never by the model.
"""

import re

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.agents.limits import StopReason
from src.agents.trace import StageTimings, Trace

CONTENT_TYPE = CONTENT_TYPE_LATEST  # of the /metrics page
# a request: a cached answer in milliseconds, a run of the agent up to its timeout
REQUEST_BUCKETS = (0.05, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120)
STAGE_BUCKETS = (0.005, 0.025, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
TOO_MANY_REQUESTS = 429
SERVER_ERROR = 500
CLIENT_ERROR = 400
# graph.py keeps a model's failure as model.failure_text writes it
_FAILURE = re.compile(
    r"ModelCallError \((?:status (?P<status>\d{3})|(?P<kind>timeout|connection))\)"
)


def provider_error_kind(failure: str) -> str:
    """The kind of a model's failure as the trace keeps it: 429, 5xx, 4xx, timeout, connection
    or other."""
    found = _FAILURE.match(failure)
    if found is None:
        return "other"
    if found["kind"]:
        return found["kind"]
    status = int(found["status"])
    if status == TOO_MANY_REQUESTS:
        return "429"
    if status >= SERVER_ERROR:
        return "5xx"
    return "4xx" if status >= CLIENT_ERROR else "other"


def run_outcome(trace: Trace) -> str:
    """answered, awaiting (the farmer's yes), unavailable (every model down) or partial."""
    if trace.stop_reason is StopReason.UNAVAILABLE:
        return "unavailable"
    if trace.stop_reason is StopReason.AWAITING_CONFIRMATION:
        return "awaiting"
    return "partial" if trace.partial else "answered"


def model_failures(trace: Trace) -> tuple[str, ...]:
    """The failures of a model this request met: each fallback's cause, and the last failure of
    a run with every model down (graph.py keeps only that one)."""
    failures = [step.fallback_from for step in trace.own_steps if step.fallback_from]
    if trace.stop_reason is StopReason.UNAVAILABLE and trace.error:
        failures.append(trace.error)
    return tuple(failures)


class Metrics:
    """The metrics of one app; mutable as counters are."""

    def __init__(self) -> None:
        self.registry = registry = CollectorRegistry()
        self.requests = Counter(
            "garman_requests",
            "HTTP requests by route and status code",
            ["route", "code"],
            registry=registry,
        )
        self.request_seconds = Histogram(
            "garman_request_seconds",
            "HTTP request latency",
            ["route"],
            buckets=REQUEST_BUCKETS,
            registry=registry,
        )
        self.in_flight = Gauge(
            "garman_requests_in_flight", "HTTP requests being served", registry=registry
        )
        self.stage_seconds = Histogram(
            "garman_stage_seconds",
            "Seconds of a request's stage",
            ["stage"],
            buckets=STAGE_BUCKETS,
            registry=registry,
        )
        self.runs = Counter(
            "garman_runs", "Agent runs by how they ended", ["outcome"], registry=registry
        )
        self.tokens = Counter(
            "garman_tokens",
            "Model tokens; input: the uncached prompt, cache_write and cache_read: the rest",
            ["model", "direction"],
            registry=registry,
        )
        self.cost = Counter("garman_cost_usd", "Model cost, USD", ["model"], registry=registry)
        self.cache_hits = Counter(
            "garman_cache_hits", "Answers served from the cache", registry=registry
        )
        self.provider_errors = Counter(
            "garman_provider_errors", "Failed model calls by kind", ["kind"], registry=registry
        )
        self.guardrail_blocks = Counter(
            "garman_guardrail_blocks",
            "What the guardrails stopped",
            ["check"],
            registry=registry,
        )
        self.limit_hits = Counter(
            "garman_limit_hits", "Requests refused by a limit", ["limit"], registry=registry
        )
        self.budget_ratio = Gauge(
            "garman_budget_used_ratio",
            "Share of the daily budget spent by the key nearest to it",
            registry=registry,
        )

    def request_done(self, route: str, code: int, seconds: float) -> None:
        self.requests.labels(route=route, code=str(code)).inc()
        self.request_seconds.labels(route=route).observe(seconds)

    def run_done(self, trace: Trace, stages: StageTimings) -> None:
        """What one run of the agent did: only its own steps, for a /confirm too."""
        self.runs.labels(outcome=run_outcome(trace)).inc()
        for step in trace.own_steps:
            model = step.model or trace.model
            self._spent(model, step.input_tokens, step.output_tokens, step.cost_usd)
            # the prompt cache (#57): reads near zero on a warm service mean it broke
            self.tokens.labels(model=model, direction="cache_write").inc(step.cache_write_tokens)
            self.tokens.labels(model=model, direction="cache_read").inc(step.cache_read_tokens)
            blocked = sum(1 for call in step.tool_calls if call.injection_signals)
            self.guardrail_blocks.labels(check="tool_result").inc(blocked)
        summary = trace.summary
        if summary is not None and trace.usage_before is None:
            self._spent(trace.model, summary.input_tokens, summary.output_tokens, summary.cost_usd)
        for failure in model_failures(trace):
            self.provider_errors.labels(kind=provider_error_kind(failure)).inc()
        for stage, seconds in stages.model_dump().items():
            self.stage_seconds.labels(stage=stage.removesuffix("_s")).observe(seconds)

    def cache_hit(self) -> None:
        self.cache_hits.inc()

    def guardrail_block(self, check: str) -> None:
        """A refused question (`question`) or a withdrawn answer (`answer`)."""
        self.guardrail_blocks.labels(check=check).inc()

    def limit_hit(self, limit: str) -> None:
        self.limit_hits.labels(limit=limit).inc()

    def budget_used(self, ratio: float) -> None:
        self.budget_ratio.set(ratio)

    def exposition(self) -> bytes:
        return generate_latest(self.registry)

    def _spent(self, model: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        self.tokens.labels(model=model, direction="input").inc(input_tokens)
        self.tokens.labels(model=model, direction="output").inc(output_tokens)
        self.cost.labels(model=model).inc(cost_usd)
