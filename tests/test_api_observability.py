"""Observability of the service over HTTP (#54): the trace id, the stages, /metrics, the alert.

A fake model, tools and Redis behind dependency_overrides, no network.
"""

import dataclasses
import io
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import fakeredis
import httpx
import pytest
from fastapi import FastAPI
from prometheus_client.parser import text_string_to_metric_families

from src.agents.corpus_tool import search_corpus_tool
from src.agents.trace import Trace
from src.api.app import create_app
from src.api.config import RateLimit
from src.api.keys import key_hash
from src.api.limits import charge
from src.api.service import FarmerDesk, Service
from src.api.uploads import Reading
from src.llm.calls import CallKind, ModelCallError
from src.observability.alert import AlertRule, FailureAlert, TelegramNotifier
from src.observability.logs import traced_logs
from src.observability.stages import TimedReranker, TimedSearch, request_scope
from tests.agent_fixtures import FakeModel, turn
from tests.agent_fixtures import ask as tool_request
from tests.test_api import (
    CLOCK_AT,
    CONFIG,
    KEY_A,
    OVERLOADED,
    QUESTION,
    TAGGED,
    events,
    make_desk,
)
from tests.test_api import make_service as service_of
from tests.test_api_guardrails import ATTACK
from tests.test_corpus_tool import SETTINGS
from tests.test_observability import TOKEN, FakeReranker, FakeSearch, Kept

pytestmark = pytest.mark.anyio


def app_of(service: Service) -> FastAPI:
    app = create_app()
    app.state.service = service
    return app


def client_of(service: Service | FastAPI, key: str | None = KEY_A) -> httpx.AsyncClient:
    """A client of `service` in an app of its own, or of an app made by app_of: two clients of
    one app count in the same metrics."""
    app = service if isinstance(service, FastAPI) else app_of(service)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    headers = {"X-API-Key": key} if key is not None else {}
    return httpx.AsyncClient(transport=transport, base_url="http://test", headers=headers)


def sample(page: str, name: str, **labels: str) -> float:
    """The value of one sample of a /metrics page; 0 when it is not there."""
    for family in text_string_to_metric_families(page):
        for found in family.samples:
            if found.name == name and found.labels == labels:
                return float(found.value)
    return 0.0


def searching_desk(tmp_path: Path) -> FarmerDesk:
    """A desk whose search_corpus runs on a timed fake search that reranks inside."""
    corpus = search_corpus_tool(TimedSearch(FakeSearch(TimedReranker(FakeReranker()))), SETTINGS)
    model = FakeModel(turn("Шукаю.", tool_request(query="пеня")), turn(TAGGED))
    desk = make_desk(model, tmp_path)
    return dataclasses.replace(desk, agent=dataclasses.replace(desk.agent, tools=(corpus,)))


def questions(count: int) -> Sequence[dict[str, str]]:
    """Different questions: the same one again is an answer from the cache, no run."""
    return [{"question": f"Яка ціна пшениці в договорі {number}?"} for number in range(count)]


# --- the trace id and the stages


async def test_every_response_carries_its_trace_id_the_same_as_in_the_body(
    tmp_path: Path,
) -> None:
    service = service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)))
    async with client_of(service) as client:
        answered = await client.post("/ask", json=QUESTION)
    async with client_of(service, key=None) as stranger:
        refused = await stranger.post("/ask", json=QUESTION)

    assert answered.headers["X-Trace-Id"] == answered.json()["trace_id"]
    assert refused.status_code == 401
    assert refused.headers["X-Trace-Id"] not in ("", answered.headers["X-Trace-Id"])


async def test_the_trace_line_holds_the_trace_id_and_every_stage(tmp_path: Path) -> None:
    traces = tmp_path / "traces.jsonl"
    service = dataclasses.replace(
        service_of(("farmer_a", searching_desk(tmp_path))), trace_file=traces
    )
    async with client_of(service) as client:
        reply = await client.post("/ask", json=QUESTION)

    [line] = traces.read_text(encoding="utf-8").splitlines()
    written = Trace.model_validate_json(line)
    assert written.trace_id == reply.headers["X-Trace-Id"]
    assert written.answer == TAGGED  # what the model wrote, before the farmer's details
    stages = written.stages
    assert stages is not None
    assert stages.model_s == pytest.approx(0.2)  # two calls of FakeModel, 0.1 s each
    assert stages.rerank_s > 0
    assert stages.tools_s >= stages.search_s + stages.rerank_s  # the search ran in the tool
    assert stages.guardrails_s > 0  # the question, the tool result and the answer checked


async def test_a_confirmation_of_nothing_writes_no_line(tmp_path: Path) -> None:
    traces = tmp_path / "traces.jsonl"
    desk = make_desk(FakeModel(turn("Готово.")), tmp_path)
    service = dataclasses.replace(service_of(("farmer_a", desk)), trace_file=traces)
    async with client_of(service) as client:
        reply = await client.post("/confirm", json={"thread_id": "a" * 32, "approved": True})

    assert reply.status_code == 409  # nothing waits: no run, no line
    assert not traces.exists()


# --- /metrics


async def test_metrics_need_no_key_and_show_the_four_signals(tmp_path: Path) -> None:
    app = app_of(service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path))))
    async with client_of(app) as client:
        await client.post("/ask", json=QUESTION)
    async with client_of(app, key=None) as anyone:
        reply = await anyone.get("/metrics")

    page = reply.text
    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/plain")
    assert sample(page, "garman_requests_total", route="/ask", code="200") == 1  # traffic
    assert sample(page, "garman_request_seconds_count", route="/ask") == 1  # latency
    assert sample(page, "garman_runs_total", outcome="answered") == 1  # errors: none
    assert sample(page, "garman_tokens_total", model="haiku-5.5", direction="input") == 100
    assert sample(page, "garman_requests_in_flight") == 1  # saturation: this very scrape
    assert "garman_budget_used_ratio" in page


async def test_an_unknown_path_is_counted_as_other(tmp_path: Path) -> None:
    service = service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)))
    async with client_of(service) as client:
        await client.get("/no/such/path/1")
        page = (await client.get("/metrics")).text

    assert sample(page, "garman_requests_total", route="other", code="404") == 1


async def test_a_path_with_a_parameter_is_counted_under_its_route(tmp_path: Path) -> None:
    service = service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)))
    async with client_of(service) as client:
        await client.get(f"/jobs/{'0' * 32}")
        page = (await client.get("/metrics")).text

    assert sample(page, "garman_requests_total", route="/jobs/{job_id}", code="404") == 1


async def test_the_work_after_the_reply_is_not_in_the_request_s_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_s = 0.5

    def slow_read(*args: object, **kwargs: object) -> Reading:  # the upload's background job
        time.sleep(slow_s)
        return Reading(pages=1, clauses=1)

    monkeypatch.setattr("src.api.app.read_upload", slow_read)
    desk = make_desk(FakeModel(turn(TAGGED)), tmp_path)
    desk.contracts.mkdir(parents=True)
    async with client_of(service_of(("farmer_a", desk))) as client:
        files = {"file": ("k.pdf", b"%PDF-1.7", "application/pdf")}
        accepted = await client.post("/contracts", files=files, data={"contract_id": "k_002"})
        page = (await client.get("/metrics")).text

    assert accepted.status_code == 202
    assert sample(page, "garman_request_seconds_count", route="/contracts") == 1
    assert sample(page, "garman_request_seconds_sum", route="/contracts") < slow_s


async def test_a_refused_question_is_counted_as_a_guardrail_block(tmp_path: Path) -> None:
    service = service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)))
    async with client_of(service) as client:
        await client.post("/ask", json={"question": ATTACK})
        page = (await client.get("/metrics")).text

    assert sample(page, "garman_requests_total", route="/ask", code="422") == 1
    assert sample(page, "garman_guardrail_blocks_total", check="question") == 1


async def test_a_request_over_the_rate_is_counted_as_a_limit_hit(tmp_path: Path) -> None:
    one_a_minute = CONFIG.model_copy(update={"rate_limit": RateLimit(requests=1, window_s=60)})
    desk = make_desk(FakeModel(turn(TAGGED)), tmp_path)
    service = service_of(("farmer_a", desk), config=one_a_minute)
    async with client_of(service) as client:
        await client.post("/ask", json=QUESTION)
        await client.post("/ask", json=QUESTION)
        page = (await client.get("/metrics")).text

    assert sample(page, "garman_requests_total", route="/ask", code="429") == 1
    assert sample(page, "garman_limit_hits_total", limit="rate") == 1


async def test_an_answer_from_the_cache_is_counted(tmp_path: Path) -> None:
    service = service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)))
    async with client_of(service) as client:
        await client.post("/ask", json=QUESTION)
        await client.post("/ask", json=QUESTION)
        page = (await client.get("/metrics")).text

    assert sample(page, "garman_cache_hits_total") == 1
    assert sample(page, "garman_runs_total", outcome="answered") == 1


async def test_the_budget_gauge_shows_the_key_nearest_to_its_daily_budget(
    tmp_path: Path,
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    await charge(redis, key_hash(KEY_A), 0.4, CLOCK_AT)
    service = service_of(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)), redis=redis)
    async with client_of(service, key=None) as anyone:
        page = (await anyone.get("/metrics")).text

    assert sample(page, "garman_budget_used_ratio") == pytest.approx(0.4 / CONFIG.daily_budget_usd)


# --- the alert


async def test_the_alert_fires_after_three_requests_on_the_fallback(tmp_path: Path) -> None:
    kept = Kept()
    desk = make_desk(FakeModel(OVERLOADED), tmp_path, fallback=FakeModel(turn(TAGGED)))
    service = dataclasses.replace(
        service_of(("farmer_a", desk)), alert=FailureAlert(AlertRule(), kept)
    )
    async with client_of(service) as client:
        for question in questions(3):
            assert (await client.post("/ask", json=question)).status_code == 200
        page = (await client.get("/metrics")).text
    assert service.alert is not None
    await service.alert.drain()

    assert len(kept.sent) == 1
    assert sample(page, "garman_provider_errors_total", kind="5xx") == 3


async def test_every_model_down_counts_toward_the_alert_too(tmp_path: Path) -> None:
    kept = Kept()
    desk = make_desk(FakeModel(OVERLOADED), tmp_path, fallback=FakeModel(OVERLOADED))
    service = dataclasses.replace(
        service_of(("farmer_a", desk)), alert=FailureAlert(AlertRule(), kept)
    )
    async with client_of(service) as client:
        for question in questions(3):
            assert (await client.post("/ask", json=question)).status_code == 503
        page = (await client.get("/metrics")).text
    assert service.alert is not None
    await service.alert.drain()

    assert len(kept.sent) == 1
    assert sample(page, "garman_runs_total", outcome="unavailable") == 3


# --- the stream, a failure, a lost line


async def test_a_streamed_run_writes_its_line_and_tells_its_trace_id_in_done(
    tmp_path: Path,
) -> None:
    traces = tmp_path / "traces.jsonl"
    desk = make_desk(FakeModel(turn(TAGGED)), tmp_path)
    service = dataclasses.replace(service_of(("farmer_a", desk)), trace_file=traces)
    async with client_of(service) as client:
        reply = await client.post("/ask/stream", json=QUESTION)

    kind, done = events(reply.text)[-1]
    [line] = traces.read_text(encoding="utf-8").splitlines()
    assert kind == "done"
    assert done["trace_id"] == reply.headers["X-Trace-Id"]
    assert Trace.model_validate_json(line).trace_id == reply.headers["X-Trace-Id"]


async def test_streams_with_every_model_down_count_once_each_toward_the_alert(
    tmp_path: Path,
) -> None:
    kept = Kept()
    desk = make_desk(FakeModel(OVERLOADED), tmp_path, fallback=FakeModel(OVERLOADED))
    service = dataclasses.replace(
        service_of(("farmer_a", desk)), alert=FailureAlert(AlertRule(), kept)
    )
    app = app_of(service)
    async with client_of(app) as client:
        for question in questions(3):
            await client.post("/ask/stream", json=question)
        page = (await client.get("/metrics")).text
    assert service.alert is not None
    await service.alert.drain()

    assert len(kept.sent) == 1
    assert sample(page, "garman_runs_total", outcome="unavailable") == 3


async def test_a_failure_of_the_service_is_a_500_that_tells_its_trace_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    wrong = ModelCallError(CallKind.STATUS, "bad request", 400)  # a bug: the agent raises it
    app = app_of(service_of(("farmer_a", make_desk(FakeModel(wrong), tmp_path))))
    with caplog.at_level(logging.ERROR, logger="src.api.app"):
        async with client_of(app) as client:
            reply = await client.post("/ask", json=QUESTION)
            page = (await client.get("/metrics")).text

    assert reply.status_code == 500
    assert reply.headers["X-Trace-Id"] in caplog.text
    assert sample(page, "garman_requests_total", route="/ask", code="500") == 1
    assert sample(page, "garman_requests_in_flight") == 1  # the scrape alone: the 500 has left


async def test_a_trace_line_that_cannot_be_written_loses_neither_the_answer_nor_the_metrics(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "a_folder"
    folder.mkdir()  # the trace file is a folder: the write fails
    desk = make_desk(FakeModel(turn(TAGGED)), tmp_path)
    app = app_of(dataclasses.replace(service_of(("farmer_a", desk)), trace_file=folder))
    async with client_of(app) as client:
        reply = await client.post("/ask", json=QUESTION)
        page = (await client.get("/metrics")).text

    assert reply.status_code == 200
    assert sample(page, "garman_runs_total", outcome="answered") == 1


async def test_the_telegram_token_never_reaches_the_log_even_at_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    notifier = TelegramNotifier(
        TOKEN, "42", transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    )

    with caplog.at_level(logging.INFO), traced_logs(io.StringIO()):
        await notifier.send("модель недоступна")

    assert TOKEN not in caplog.text


# --- the logs


def test_a_log_line_carries_the_trace_id_of_its_request() -> None:
    written = io.StringIO()

    with traced_logs(written), request_scope("abc123"):
        logging.getLogger("src.api.app").warning("answer withdrawn")
    logging.getLogger("src.api.app").warning("after the request")

    lines = written.getvalue().splitlines()
    assert len(lines) == 1  # the handler is gone with its block
    assert "abc123" in lines[0]
    assert "answer withdrawn" in lines[0]


def test_a_log_line_outside_a_request_has_no_trace_id() -> None:
    written = io.StringIO()

    with traced_logs(written):
        logging.getLogger("src.api.service").warning("serving farmers")

    assert "[-]" in written.getvalue()
