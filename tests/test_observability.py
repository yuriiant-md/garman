"""Observability (#54): stage timings, the metrics, the alert. No network, no Prometheus server."""

import asyncio
import json
import logging
from collections.abc import Iterator, Sequence
from datetime import datetime

import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send

from src.agents.limits import StopReason, Usage
from src.agents.trace import ToolCall, Trace, TraceStep
from src.observability.alert import AlertRule, FailureAlert, LogNotifier, TelegramNotifier
from src.observability.metrics import Metrics, provider_error_kind
from src.observability.middleware import ObservedRequests
from src.observability.stages import (
    StageClock,
    TimedReranker,
    TimedSearch,
    current_scope,
    request_scope,
    stage_timings,
    timed,
)

DOWN = "ModelCallError (status 529): overloaded"
TOKEN = "123456:secret-token"

pytestmark = pytest.mark.anyio


class Ticks:
    """A clock that moves only when told: each reading is the next number."""

    def __init__(self, *readings: float) -> None:
        self.readings: Iterator[float] = iter(readings)

    def __call__(self) -> float:
        return next(self.readings)


def call(latency_s: float, signals: tuple[str, ...] = ()) -> ToolCall:
    return ToolCall(
        id="c1",
        name="search_corpus",
        arguments={"query": "ціна"},
        result="знайдено",
        attempts=1,
        latency_s=latency_s,
        injection_signals=signals,
    )


def step(
    number: int,
    latency_s: float,
    calls: Sequence[ToolCall] = (),
    *,
    model: str = "haiku-5.5",
    fallback_from: str | None = None,
) -> TraceStep:
    return TraceStep(
        step=number,
        input_tokens=100,
        output_tokens=10,
        cost_usd=0.0002,
        latency_s=latency_s,
        tool_calls=tuple(calls),
        model=model,
        fallback_from=fallback_from,
    )


def trace(
    *steps: TraceStep,
    stop_reason: StopReason = StopReason.ANSWERED,
    error: str | None = None,
    usage_before: Usage | None = None,
) -> Trace:
    return Trace(
        request_id="r1",
        thread_id="t1",
        started_at=datetime(2026, 12, 7, 12, 0).astimezone(),
        model="haiku-5.5",
        prompt_version="v5",
        question="Яка ціна?",
        steps=steps,
        usage=Usage(
            steps=len(steps),
            input_tokens=100 * len(steps),
            output_tokens=10 * len(steps),
            cost_usd=0.0002 * len(steps),
        ),
        stop_reason=stop_reason,
        answer=None if stop_reason is StopReason.UNAVAILABLE else "Ціна 9 000 грн/т.",
        error=error,
        latency_s=5.0,
        usage_before=usage_before,
    )


class FakeReranker:
    def rerank(self, query: str, texts: Sequence[str]) -> tuple[float, ...]:
        return tuple(0.5 for _ in texts)


class FakeSearch:
    """A search that reranks inside, as Searcher does in hybrid_rerank."""

    def __init__(self, reranker: TimedReranker) -> None:
        self.reranker = reranker

    def search(
        self, query: str, mode: object = None, k: int = 5, search_filter: object = None
    ) -> tuple[()]:
        self.reranker.rerank(query, ["a", "b"])
        return ()


# --- stages


def test_timed_adds_nothing_outside_a_request() -> None:
    with timed("search"):
        pass

    assert current_scope() is None


def test_a_stage_timed_twice_is_summed() -> None:
    with request_scope("trace-1", StageClock(now=Ticks(0.0, 1.0, 10.0, 10.5))) as scope:
        with timed("guardrails"):
            pass
        with timed("guardrails"):
            pass

    assert scope.clock.seconds("guardrails") == pytest.approx(1.5)
    assert current_scope() is None  # the scope ends with its block


async def test_a_worker_thread_adds_to_the_clock_of_its_request() -> None:
    def in_thread() -> None:
        with timed("search"):
            pass

    with request_scope("trace-1", StageClock(now=Ticks(0.0, 2.0))) as scope:
        await asyncio.to_thread(in_thread)

    assert scope.clock.seconds("search") == pytest.approx(2.0)


def test_search_and_rerank_are_timed_apart_the_rerank_inside_the_search() -> None:
    # the search starts at 0, the rerank runs 1..3, the search ends at 4
    clock = StageClock(now=Ticks(0.0, 1.0, 3.0, 4.0))
    search = TimedSearch(FakeSearch(TimedReranker(FakeReranker())))

    with request_scope("trace-1", clock):
        search.search("ціна пшениці")

    assert clock.seconds("search") == pytest.approx(4.0)
    assert clock.seconds("rerank") == pytest.approx(2.0)


def test_stage_timings_split_the_request_into_its_stages() -> None:
    clock = StageClock()
    clock.add("search", 4.0)
    clock.add("rerank", 2.0)
    clock.add("guardrails", 0.25)
    done = trace(step(1, 1.5, [call(4.5)]), step(2, 2.0))

    stages = stage_timings(done, clock)

    assert stages.search_s == pytest.approx(2.0)  # the rerank left out
    assert stages.rerank_s == pytest.approx(2.0)
    assert stages.model_s == pytest.approx(3.5)
    assert stages.tools_s == pytest.approx(4.5)  # the search ran inside this tool call
    assert stages.guardrails_s == pytest.approx(0.25)


def test_a_continuation_times_only_its_own_steps() -> None:
    asked = Usage(steps=1, input_tokens=100, output_tokens=10, cost_usd=0.0002)
    resumed = trace(step(1, 9.0, [call(9.0)]), step(2, 1.0), usage_before=asked)

    stages = stage_timings(resumed, StageClock())

    assert stages.model_s == pytest.approx(1.0)
    assert stages.tools_s == 0


# --- metrics


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("ModelCallError (status 429): rate limited", "429"),
        ("ModelCallError (status 529): overloaded", "5xx"),
        ("ModelCallError (status 500): internal", "5xx"),
        ("ModelCallError (status 404): not found", "4xx"),
        ("ModelCallError (timeout): timed out", "timeout"),
        ("ModelCallError (connection): refused", "connection"),
        ("MalformedReply: no text", "other"),
    ],
)
def test_a_provider_error_is_counted_by_its_kind(text: str, kind: str) -> None:
    assert provider_error_kind(text) == kind


def value(metrics: Metrics, name: str, **labels: str) -> float:
    return metrics.registry.get_sample_value(name, labels) or 0.0


def test_a_request_is_counted_by_route_and_code_and_timed() -> None:
    metrics = Metrics()

    metrics.request_done("/ask", 200, 1.25)
    metrics.request_done("/ask", 429, 0.01)

    assert value(metrics, "garman_requests_total", route="/ask", code="200") == 1
    assert value(metrics, "garman_requests_total", route="/ask", code="429") == 1
    assert value(metrics, "garman_request_seconds_count", route="/ask") == 2


def test_a_run_counts_its_outcome_tokens_cost_stages_and_blocked_results() -> None:
    metrics = Metrics()
    done = trace(step(1, 1.5, [call(0.5, signals=("ignore_rules",))]), step(2, 2.0))
    clock = StageClock()
    clock.add("guardrails", 0.1)

    metrics.run_done(done, stage_timings(done, clock))

    assert value(metrics, "garman_runs_total", outcome="answered") == 1
    assert value(metrics, "garman_tokens_total", model="haiku-5.5", direction="input") == 200
    assert value(metrics, "garman_tokens_total", model="haiku-5.5", direction="output") == 20
    assert value(metrics, "garman_cost_usd_total", model="haiku-5.5") == pytest.approx(
        done.request_cost_usd
    )
    assert value(metrics, "garman_stage_seconds_sum", stage="model") == pytest.approx(3.5)
    assert value(metrics, "garman_stage_seconds_sum", stage="guardrails") == pytest.approx(0.1)
    assert value(metrics, "garman_guardrail_blocks_total", check="tool_result") == 1
    assert value(metrics, "garman_provider_errors_total", kind="5xx") == 0


def test_the_tokens_of_the_prompt_cache_are_counted_apart() -> None:
    # the standing check of #57: reads near zero on a warm service mean the cache broke
    cached = step(1, 1.0).model_copy(update={"cache_write_tokens": 300, "cache_read_tokens": 9000})
    metrics = Metrics()

    metrics.run_done(trace(cached), stage_timings(trace(cached), StageClock()))

    assert value(metrics, "garman_tokens_total", model="haiku-5.5", direction="input") == 100
    assert value(metrics, "garman_tokens_total", model="haiku-5.5", direction="cache_write") == 300
    assert value(metrics, "garman_tokens_total", model="haiku-5.5", direction="cache_read") == 9000


def test_a_fallback_run_counts_the_main_models_failure() -> None:
    metrics = Metrics()
    done = trace(step(1, 1.0, model="haiku-4.5", fallback_from=DOWN))

    metrics.run_done(done, stage_timings(done, StageClock()))

    assert value(metrics, "garman_provider_errors_total", kind="5xx") == 1
    assert value(metrics, "garman_tokens_total", model="haiku-4.5", direction="input") == 100


def test_a_run_with_every_model_down_is_unavailable_with_its_error_counted() -> None:
    metrics = Metrics()
    down = trace(stop_reason=StopReason.UNAVAILABLE, error="ModelCallError (timeout): slow")

    metrics.run_done(down, stage_timings(down, StageClock()))

    assert value(metrics, "garman_runs_total", outcome="unavailable") == 1
    assert value(metrics, "garman_provider_errors_total", kind="timeout") == 1


def test_a_run_stopped_by_a_limit_is_partial() -> None:
    metrics = Metrics()
    cut = trace(step(1, 1.0), stop_reason=StopReason.MAX_STEPS)

    metrics.run_done(cut, stage_timings(cut, StageClock()))

    assert value(metrics, "garman_runs_total", outcome="partial") == 1


def test_a_continuation_counts_only_what_it_spent() -> None:
    metrics = Metrics()
    asked = Usage(steps=1, input_tokens=100, output_tokens=10, cost_usd=0.0002)
    resumed = trace(step(1, 1.0), step(2, 1.0), usage_before=asked)

    metrics.run_done(resumed, stage_timings(resumed, StageClock()))

    assert value(metrics, "garman_tokens_total", model="haiku-5.5", direction="input") == 100
    assert value(metrics, "garman_cost_usd_total", model="haiku-5.5") == pytest.approx(0.0002)


def test_the_exposition_shows_the_four_signals() -> None:
    metrics = Metrics()
    metrics.request_done("/ask", 503, 0.5)
    metrics.budget_used(0.4)

    text = metrics.exposition().decode()

    for name in (
        "garman_request_seconds",  # latency
        "garman_requests_total",  # traffic, and the errors by code
        "garman_requests_in_flight",  # saturation of the service
        "garman_budget_used_ratio",  # saturation of the money
    ):
        assert name in text


async def test_a_request_cancelled_before_its_reply_is_counted_as_499_not_500() -> None:
    metrics = Metrics()

    async def gone(scope: Scope, receive: Receive, send: Send) -> None:
        raise asyncio.CancelledError  # the farmer closed the connection mid-way

    async def nothing() -> Message:
        return {}

    async def ignore(message: Message) -> None:
        pass

    with pytest.raises(asyncio.CancelledError):
        await ObservedRequests(gone, metrics, frozenset({"/ask"}))(
            {"type": "http", "path": "/ask"}, nothing, ignore
        )

    assert value(metrics, "garman_requests_total", route="/ask", code="499") == 1
    assert value(metrics, "garman_requests_total", route="/ask", code="500") == 0


# --- the alert


class Kept:
    """A notifier that keeps what it was told."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, text: str) -> None:
        self.sent.append(text)


RULE = AlertRule(failures=3, window_s=600, cooldown_s=1800)
FELL_BACK = trace(step(1, 1.0, model="haiku-4.5", fallback_from=DOWN))
FINE = trace(step(1, 1.0))


async def test_the_alert_fires_on_the_third_failure_in_the_window() -> None:
    kept = Kept()
    alert = FailureAlert(RULE, kept, now=Ticks(0, 100, 200))

    for _ in range(3):
        alert.record(FELL_BACK)
    await alert.drain()

    assert len(kept.sent) == 1
    assert "3" in kept.sent[0]


async def test_failures_older_than_the_window_do_not_count() -> None:
    kept = Kept()
    alert = FailureAlert(RULE, kept, now=Ticks(0, 100, 700))

    for _ in range(3):
        alert.record(FELL_BACK)
    await alert.drain()

    assert kept.sent == []


async def test_a_run_on_the_main_model_is_no_failure() -> None:
    kept = Kept()
    alert = FailureAlert(RULE, kept, now=Ticks(0, 1, 2))

    for _ in range(3):
        alert.record(FINE)
    await alert.drain()

    assert kept.sent == []


async def test_every_model_down_is_a_failure_too() -> None:
    kept = Kept()
    alert = FailureAlert(RULE, kept, now=Ticks(0, 1, 2))
    down = trace(stop_reason=StopReason.UNAVAILABLE, error=DOWN)

    for _ in range(3):
        alert.record(down)
    await alert.drain()

    assert len(kept.sent) == 1


async def test_the_alert_keeps_quiet_through_its_cooldown_then_fires_again() -> None:
    kept = Kept()
    # fires at 2; 3..5 fall in the cooldown; fires again at 1804
    alert = FailureAlert(RULE, kept, now=Ticks(0, 1, 2, 3, 4, 5, 1802, 1803, 1804))

    for _ in range(9):
        alert.record(FELL_BACK)
    await alert.drain()

    assert len(kept.sent) == 2


async def test_telegram_gets_the_alert_in_the_chat() -> None:
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, json={"ok": True})

    notifier = TelegramNotifier(TOKEN, "42", transport=httpx.MockTransport(answer))

    await notifier.send("модель недоступна")

    assert asked[0].url.path == f"/bot{TOKEN}/sendMessage"
    assert json.loads(asked[0].read()) == {"chat_id": "42", "text": "модель недоступна"}


async def test_a_failed_telegram_call_never_logs_the_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    notifier = TelegramNotifier(
        TOKEN, "42", transport=httpx.MockTransport(lambda _: httpx.Response(401))
    )

    with caplog.at_level(logging.ERROR):
        await notifier.send("модель недоступна")  # never raises into the request

    assert "401" in caplog.text
    assert TOKEN not in caplog.text


async def test_without_telegram_the_alert_goes_to_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        await LogNotifier().send("модель недоступна")

    assert "модель недоступна" in caplog.text
