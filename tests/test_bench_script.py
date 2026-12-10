"""scripts/bench.py without a service (#56): the client over a fake transport, no network."""

import httpx
import pytest
import redis

from scripts import bench
from src.api.keys import API_KEYS_ENV, key_hash
from src.observability.bench import BenchQuestion, StreamTiming

STREAM = (
    b'event: token\r\ndata: {"step": 1, "text": "\xd0\x97\xd0\xb0"}\r\n\r\n'
    b": ping\r\n\r\n"
    b'event: step\r\ndata: {"step": 1, "tools": []}\r\n\r\n'
    b'event: done\r\ndata: {"trace_id": "abc", "cached": false}\r\n\r\n'
)


def client_of(*replies: httpx.Response) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(replies)

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0)

    return httpx.Client(transport=httpx.MockTransport(handle)), seen


def test_service_env_gives_the_service_its_own_key_and_redis_and_no_drill() -> None:
    environ = {"ANTHROPIC_API_KEY": "sk", API_KEYS_ENV: "farmer_c:" + "0" * 64, "FAULTS": "x"}

    env = bench.service_env("farmer_a", "the-key", environ)

    assert env[API_KEYS_ENV] == f"farmer_a:{key_hash('the-key')}"
    assert env["REDIS_URL"] == bench.BENCH_REDIS_URL
    assert env["ANTHROPIC_API_KEY"] == "sk"
    assert "FAULTS" not in env


def test_the_bench_redis_is_never_the_services() -> None:
    assert not bench.BENCH_REDIS_URL.endswith("/0")


def test_ask_times_the_stream_and_sends_the_key() -> None:
    client, seen = client_of(httpx.Response(200, content=STREAM))

    asked = bench.ask(client, "http://svc", "the-key", "Які договори?")

    assert asked.status == 200
    assert asked.timing is not None
    assert asked.timing.outcome == "done"
    assert asked.timing.trace_id == "abc"
    assert asked.timing.ttft_s is not None
    assert seen[0].headers["X-API-Key"] == "the-key"
    assert seen[0].url.path == "/ask/stream"


def test_ask_keeps_the_status_and_retry_after_of_a_reply_that_is_no_stream() -> None:
    client, _ = client_of(httpx.Response(429, headers={"Retry-After": "12"}, json={}))

    asked = bench.ask(client, "http://svc", "k", "q")

    assert (asked.timing, asked.status, asked.retry_after_s) == (None, 429, 12.0)


def test_ask_turns_a_client_failure_into_status_zero() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(broken)) as client:
        asked = bench.ask(client, "http://svc", "k", "q")

    assert (asked.timing, asked.status) == (None, 0)


def test_a_rate_limit_is_waited_out_and_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(bench.time, "sleep", waits.append)
    limited = httpx.Response(429, headers={"Retry-After": "3"}, json={})
    client, seen = client_of(limited, httpx.Response(200, content=STREAM))

    asked = bench.ask_within_limit(client, "http://svc", "k", "q")

    assert asked.status == 200
    assert len(seen) == 2
    assert waits == [3 + bench.RATE_WAIT_MARGIN_S]


def test_another_refusal_is_not_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench.time, "sleep", lambda _: pytest.fail("no wait for a 500"))
    client, seen = client_of(httpx.Response(500, json={}))

    assert bench.ask_within_limit(client, "http://svc", "k", "q").status == 500
    assert len(seen) == 1


def test_to_record_names_a_reply_without_a_stream_by_its_status() -> None:
    refused = bench.Sample(1, "t01", bench.Asked(None, 503, 60.0, 0.2))
    failed = bench.Sample(1, "t02", bench.Asked(None, 0, None, 0.1))

    assert bench.to_record(refused, {}).outcome == "http_503"
    assert bench.to_record(failed, {}).outcome == "client_error"


def test_to_record_without_its_trace_line_keeps_the_times() -> None:
    timing = StreamTiming(1.0, 2.0, 3.0, "done", "lost", False)

    record = bench.to_record(bench.Sample(2, "t01", bench.Asked(timing, 200, None, 3.0)), {})

    assert (record.ttft_s, record.e2e_s, record.cost_usd) == (2.0, 3.0, None)


# --- review of #56: a budget 429 is no wait, a broken run keeps what it paid for


def test_a_wait_longer_than_the_cap_is_not_waited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench.time, "sleep", lambda _: pytest.fail("no wait till midnight"))
    budget = httpx.Response(429, headers={"Retry-After": "36000"}, json={})
    client, seen = client_of(budget)

    assert bench.ask_within_limit(client, "http://svc", "k", "q").status == 429
    assert len(seen) == 1


def test_retry_after_may_be_a_fraction() -> None:
    client, _ = client_of(httpx.Response(429, headers={"Retry-After": "1.5"}, json={}))

    assert bench.ask(client, "http://svc", "k", "q").retry_after_s == 1.5


class FlakyStore:
    """A Redis whose flush fails from its `fails_at`-th call."""

    def __init__(self, fails_at: int) -> None:
        self.calls = 0
        self.fails_at = fails_at

    def flushdb(self) -> None:
        self.calls += 1
        if self.calls >= self.fails_at:
            raise redis.ConnectionError("gone")


def test_ask_all_keeps_the_samples_of_a_run_broken_off(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [httpx.Response(200, content=STREAM) for _ in range(3)]
    client, _ = client_of(*replies)
    cold = BenchQuestion(id="b01", question="Закон?")
    questions = (BenchQuestion(id="t01", question="Договори?"),)

    # flush 1 before the cold question, 2 before run 1, 3 before run 2: that one fails
    samples, broken = bench.ask_all(
        client, FlakyStore(fails_at=3), "http://svc", "k", cold, questions, runs=3
    )

    assert [(s.run, s.question_id) for s in samples] == [(0, "b01"), (1, "t01")]
    assert broken is not None and "ConnectionError" in broken


def test_the_cold_question_comes_after_a_flush_too() -> None:
    # an answer cached by an earlier bench of the day would answer it in no time, for $0 (#57)
    client, _ = client_of(httpx.Response(200, content=STREAM))
    cold = BenchQuestion(id="b01", question="Закон?")

    samples, broken = bench.ask_all(
        client, FlakyStore(fails_at=1), "http://svc", "k", cold, (), runs=1
    )

    assert samples == []  # the flush failed before the cold question was asked
    assert broken is not None
