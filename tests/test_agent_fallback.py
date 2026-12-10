"""The fallback model (#52): the main model down, the next one in the chain answers; all down,
the run stops as unavailable. No API call: scripted models only."""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path

import anthropic
import httpx2
import pytest
from anthropic.types import MessageParam, ToolParam

from src.agents.events import AgentEvent, FallbackEvent, StepEvent
from src.agents.faults import NO_FAULTS, FaultKind, FaultPlan
from src.agents.graph import Agent
from src.agents.limits import Limits, StopReason
from src.agents.model import (
    AnthropicChatModel,
    ChatModel,
    MalformedReply,
    ModelChoice,
    ModelTurn,
    TextSink,
    without_thinking,
)
from src.agents.reminder_tool import save_reminder_tool
from src.agents.reminders import ReminderStore
from src.agents.tools import AgentTool
from src.extraction.anthropic_extractor import AnthropicConfig
from src.llm.calls import CallKind, ModelCallError
from src.servers.contract_access import ContractShelf
from tests.agent_fixtures import Clock, FakeModel, ask, turn
from tests.test_agent_confirm import NOW, TODAY, remind
from tests.test_agent_graph import LIMITS, PRICES, SEARCH

FALLBACK_PRICES = (10.0, 50.0)  # ten times the main model's, as Haiku 4.5 is to Haiku 5.5
OVERLOADED = ModelCallError(CallKind.STATUS, "overloaded", 529)
THOUGHT: MessageParam = {
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "Шукаю договір.", "signature": "sig"},
        {"type": "redacted_thinking", "data": "…"},
        {"type": "text", "text": "Шукаю."},
        {"type": "tool_use", "id": "t1", "name": "search_corpus", "input": {"query": "x"}},
    ],
}

pytestmark = pytest.mark.anyio


def with_fallback(
    main: ChatModel,
    fallback: ChatModel,
    *,
    limits: Limits = LIMITS,
    fallback_max_cost_usd: float | None = None,
    fallback_max_tokens: int | None = None,
    model_faults: FaultPlan = NO_FAULTS,
    tools: tuple[AgentTool, ...] = (SEARCH,),
    clock: Clock | None = None,
) -> Agent:
    return Agent(
        model=main,
        tools=tools,
        system="Ти помічник фермера.",
        limits=limits,
        prices=PRICES,
        model_name="haiku-5.5",
        prompt_version="v1",
        clock=clock or Clock(),
        fallbacks=(
            ModelChoice(
                name="haiku-4.5",
                model=fallback,
                prices=FALLBACK_PRICES,
                max_cost_usd=fallback_max_cost_usd,
                max_tokens=fallback_max_tokens,
            ),
        ),
        model_faults=model_faults,
    )


# --- the main model down


@pytest.mark.parametrize(
    "error",
    [
        OVERLOADED,
        ModelCallError(CallKind.STATUS, "slow down", 429),
        ModelCallError(CallKind.TIMEOUT, "Request timed out."),
        ModelCallError(CallKind.CONNECTION, "Connection error."),
    ],
    ids=["5xx", "429", "timeout", "connection"],
)
async def test_the_fallback_answers_when_the_main_model_is_down(error: ModelCallError) -> None:
    main, fallback = FakeModel(error), FakeModel(turn("Через 5 днів."))

    trace = await with_fallback(main, fallback).run("Коли мені заплатять?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert trace.answer == "Через 5 днів."
    assert trace.error is None
    assert [step.model for step in trace.steps] == ["haiku-4.5"]
    assert len(main.requests) == 1 and len(fallback.requests) == 1


async def test_a_fallback_step_pays_its_cached_tokens_at_its_own_prices() -> None:
    # the two models share no cache: the fallback's first call writes the prompt anew (#57)
    cached = replace(turn("Через 5 днів."), cache_write_tokens=1000, cache_read_tokens=2000)
    main, fallback = FakeModel(OVERLOADED), FakeModel(cached)

    trace = await with_fallback(main, fallback).run("Коли мені заплатять?")

    step = trace.steps[0]
    assert step.fallback_from is not None
    assert (step.cache_write_tokens, step.cache_read_tokens) == (1000, 2000)
    # (100 * 10 + 20 * 50 + 1000 * 10 * 1.25 + 2000 * 10 * 0.1) / 1M
    assert step.cost_usd == pytest.approx(0.0165)


def sse(event: str, data: object) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


class BrokenBody(httpx2.AsyncByteStream):
    """A stream the API started to send, then a connection lost under it."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        message = {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        }
        yield sse("message_start", {"type": "message_start", "message": message})
        start = {"type": "content_block_start", "index": 0}
        yield sse("content_block_start", start | {"content_block": {"type": "text", "text": ""}})
        delta = {"type": "content_block_delta", "index": 0}
        text = {"type": "text_delta", "text": "Шукаю "}
        yield sse("content_block_delta", delta | {"delta": text})
        raise httpx2.RemoteProtocolError("peer closed connection without sending complete message")


async def test_the_fallback_answers_when_the_main_models_stream_breaks_mid_way() -> None:
    # the real SDK on a transport that breaks after some text: its error is the transport's,
    # not the SDK's, and must still count as the model down (#77)
    def broken(request: httpx2.Request) -> httpx2.Response:
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, stream=BrokenBody())

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(broken))
    config = AnthropicConfig(model="claude-haiku-5-5", timeout_s=5, max_retries=0, max_tokens=100)
    async with anthropic.AsyncAnthropic(api_key="test", max_retries=0, http_client=http) as client:
        main = AnthropicChatModel(config, client=client)
        fallback = FakeModel(turn("Через 5 днів."))
        events: list[AgentEvent] = []

        agent = with_fallback(main, fallback)
        trace = await agent.run("Коли мені заплатять?", on_event=events.append)

    assert trace.stop_reason == StopReason.ANSWERED
    assert trace.answer == "Через 5 днів."
    assert [step.model for step in trace.steps] == ["haiku-4.5"]
    assert FallbackEvent(step=1, model="haiku-4.5") in events


async def test_each_step_names_the_model_that_made_it() -> None:
    main = FakeModel(turn("", ask(query="x")), OVERLOADED)
    fallback = FakeModel(turn("Знайшов."))

    trace = await with_fallback(main, fallback).run("?")

    assert [step.model for step in trace.steps] == ["haiku-5.5", "haiku-4.5"]
    assert trace.model == "haiku-5.5"  # the run's own model, as configured


async def test_a_step_of_the_fallback_is_paid_at_the_fallbacks_prices() -> None:
    main = FakeModel(turn("", ask(query="x"), tokens=(1000, 100)), OVERLOADED)
    fallback = FakeModel(turn("Знайшов.", tokens=(1000, 100)))

    trace = await with_fallback(main, fallback).run("?")

    first, second = trace.steps
    assert first.cost_usd == pytest.approx((1000 * 1.0 + 100 * 5.0) / 1e6)
    assert second.cost_usd == pytest.approx((1000 * 10.0 + 100 * 50.0) / 1e6)
    assert trace.usage.cost_usd == pytest.approx(first.cost_usd + second.cost_usd)


async def test_once_down_the_main_model_is_not_asked_again_in_the_run() -> None:
    main = FakeModel(OVERLOADED, turn("не має викликатися"))
    fallback = FakeModel(turn("", ask(query="x")), turn("Знайшов."))

    trace = await with_fallback(main, fallback).run("?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert len(main.requests) == 1  # only the failed call
    assert [step.model for step in trace.steps] == ["haiku-4.5", "haiku-4.5"]


async def test_the_fallback_reads_the_dialogue_without_the_main_models_thinking() -> None:
    thought = replace(turn("", ask(query="x")), assistant_message=THOUGHT)
    main = FakeModel(thought, turn("", ask(query="x")), OVERLOADED)
    fallback = FakeModel(turn("Знайшов."))

    await with_fallback(main, fallback).run("?")

    sent = fallback.requests[0]["messages"]
    assert isinstance(sent, list)
    kinds = [block["type"] for block in sent[1]["content"]]
    assert kinds == ["text", "tool_use"]
    # the main model got its own thinking back on its second call
    second = main.requests[1]["messages"]
    assert isinstance(second, list)
    assert second[1]["content"][0]["type"] == "thinking"


async def test_the_fallback_is_told_as_an_event_with_its_step() -> None:
    main = FakeModel(turn("", ask(query="x")), OVERLOADED)
    fallback = FakeModel(turn("Знайшов."))
    events: list[AgentEvent] = []

    await with_fallback(main, fallback).run("?", on_event=events.append)

    told = [event for event in events if not hasattr(event, "text")]
    assert told == [
        StepEvent(step=1, tools=("search_corpus",)),
        FallbackEvent(step=2, model="haiku-4.5"),
        StepEvent(step=2, tools=()),
    ]


async def test_the_step_of_the_fallback_names_why_the_main_model_failed() -> None:
    main = FakeModel(turn("", ask(query="x")), OVERLOADED)

    trace = await with_fallback(main, FakeModel(turn("Знайшов."))).run("?")

    first, second = trace.steps
    assert first.fallback_from is None
    assert second.fallback_from == "ModelCallError (status 529): overloaded"


async def test_a_run_waiting_for_the_farmer_resumes_on_the_fallback(tmp_path: Path) -> None:
    folder = tmp_path / "contracts" / "farmer_a"
    folder.mkdir(parents=True)
    (folder / "k_001.pdf").write_bytes(b"%PDF-1.7")
    reminder_tool = save_reminder_tool(
        ReminderStore(root=tmp_path / "outbox", farmer_id="farmer_a"),
        ContractShelf(root=tmp_path / "contracts", farmer_id="farmer_a"),
        today=lambda: TODAY,
        now=lambda: NOW,
    )
    main = FakeModel(OVERLOADED, turn("не має викликатися"))
    fallback = FakeModel(turn("Збережу.", remind()), turn("Готово."))  # type: ignore[arg-type]
    agent = with_fallback(main, fallback, tools=(SEARCH, reminder_tool))

    asked = await agent.run("Нагадай про оплату.")
    done = await agent.resume(asked.thread_id, approved=True)

    assert asked.stop_reason == StopReason.AWAITING_CONFIRMATION
    assert done.stop_reason == StopReason.ANSWERED
    assert [step.model for step in done.steps] == ["haiku-4.5", "haiku-4.5"]
    assert len(main.requests) == 1


class DownAfter:
    """A model down after `seconds` of the request's clock: an outage of timeouts."""

    def __init__(self, clock: Clock, seconds: float) -> None:
        self.clock, self.seconds = clock, seconds

    async def call(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        tools: Sequence[ToolParam],
        on_text: TextSink | None = None,
    ) -> ModelTurn:
        self.clock.now += self.seconds
        raise ModelCallError(CallKind.TIMEOUT, "Request timed out.")


async def test_no_fallback_is_called_when_the_request_has_no_time_left() -> None:
    clock = Clock()
    fallback = FakeModel(turn("не має викликатися"))
    main = DownAfter(clock, LIMITS.request_timeout_s)

    trace = await with_fallback(main, fallback, clock=clock).run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert fallback.requests == []


async def test_the_fallback_is_called_while_the_request_has_time() -> None:
    clock = Clock()
    main = DownAfter(clock, LIMITS.request_timeout_s - 1)

    trace = await with_fallback(main, FakeModel(turn("Знайшов.")), clock=clock).run("?")

    assert trace.stop_reason == StopReason.ANSWERED


# --- what the fallback does not cure


async def test_a_wrong_request_is_raised_and_the_fallback_never_asked() -> None:
    main = FakeModel(ModelCallError(CallKind.STATUS, "bad key", 401))
    fallback = FakeModel(turn("не має викликатися"))

    with pytest.raises(ModelCallError, match="bad key"):
        await with_fallback(main, fallback).run("?")

    assert fallback.requests == []


async def test_a_malformed_reply_stops_the_run_as_error_without_the_fallback() -> None:
    main = FakeModel(MalformedReply("tool input is not JSON"))
    fallback = FakeModel(turn("не має викликатися"))

    trace = await with_fallback(main, fallback).run("?")

    assert trace.stop_reason == StopReason.ERROR
    assert fallback.requests == []


@pytest.mark.parametrize(
    "error",
    [
        ModelCallError(CallKind.STATUS, "model not found", 404),
        ModelCallError(CallKind.STATUS, "bad request", 400),
    ],
)
async def test_a_fallback_that_refuses_the_request_is_down_too_not_a_crash(
    error: ModelCallError,
) -> None:
    trace = await with_fallback(FakeModel(OVERLOADED), FakeModel(error)).run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert trace.error is not None and str(error.status_code) in trace.error


async def test_a_fallback_already_thinking_that_refuses_ends_the_run_as_unavailable() -> None:
    main = FakeModel(OVERLOADED)
    fallback = FakeModel(turn("", ask(query="x")), ModelCallError(CallKind.STATUS, "bad key", 401))

    trace = await with_fallback(main, fallback).run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert [step.model for step in trace.steps] == ["haiku-4.5"]
    assert len(main.requests) == 1  # the main model is not asked again


# --- every model down


async def test_every_model_down_stops_the_run_as_unavailable_with_the_last_failure() -> None:
    main = FakeModel(turn("", ask(query="x")), OVERLOADED)
    fallback = FakeModel(ModelCallError(CallKind.TIMEOUT, "Request timed out."))

    trace = await with_fallback(main, fallback).run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert trace.partial
    assert trace.error is not None and trace.error.startswith("ModelCallError (timeout)")
    assert "знайдено: x" in (trace.answer or "")  # what the tools found before
    assert trace.usage.steps == 1


async def test_without_a_fallback_a_model_down_stops_the_run_as_unavailable() -> None:
    agent = with_fallback(FakeModel(OVERLOADED), FakeModel(OVERLOADED))
    alone = replace(agent, fallbacks=())

    trace = await alone.run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE


# --- limits on the fallback


async def test_the_fallback_runs_under_its_own_cost_limit() -> None:
    limits = LIMITS.model_copy(update={"max_cost_usd": 0.005})
    main = FakeModel(OVERLOADED)
    # each fallback step costs 0.0105 USD: over the agent's limit, under the fallback's
    fallback = FakeModel(turn("", ask(query="x"), tokens=(1000, 10)), turn("Знайшов."))

    trace = await with_fallback(main, fallback, limits=limits, fallback_max_cost_usd=0.1).run("?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert trace.usage.steps == 2


async def test_without_a_limit_of_its_own_the_fallback_keeps_the_agents() -> None:
    limits = LIMITS.model_copy(update={"max_cost_usd": 0.005})
    fallback = FakeModel(turn("", ask(query="x"), tokens=(1000, 10)), turn("не дійде"))

    trace = await with_fallback(FakeModel(OVERLOADED), fallback, limits=limits).run("?")

    assert trace.stop_reason == StopReason.BUDGET


async def test_the_fallback_runs_under_its_own_token_limit() -> None:
    # Haiku 4.5 counts the same prompt as ≈ 3 times the tokens of Haiku 5.5 (drill of 09.12)
    limits = LIMITS.model_copy(update={"max_tokens": 1500})
    # the first fallback step alone (2010 tokens) is over the agent's limit, under the fallback's
    fallback = FakeModel(turn("", ask(query="x"), tokens=(2000, 10)), turn("Знайшов."))

    trace = await with_fallback(
        FakeModel(OVERLOADED), fallback, limits=limits, fallback_max_tokens=10_000
    ).run("?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert trace.usage.steps == 2


async def test_without_a_token_limit_of_its_own_the_fallback_keeps_the_agents() -> None:
    limits = LIMITS.model_copy(update={"max_tokens": 1500})
    fallback = FakeModel(turn("", ask(query="x"), tokens=(2000, 10)), turn("не дійде"))

    trace = await with_fallback(FakeModel(OVERLOADED), fallback, limits=limits).run("?")

    assert trace.stop_reason == StopReason.BUDGET


# --- MODEL_FAULTS: the drill


async def test_a_fault_on_the_main_model_is_answered_by_the_fallback_without_calling_it() -> None:
    main, fallback = FakeModel(turn("не має викликатися")), FakeModel(turn("Знайшов."))
    faults = FaultPlan(kinds=(FaultKind.UNAVAILABLE,))

    trace = await with_fallback(main, fallback, model_faults=faults).run("?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert main.requests == []
    assert trace.model_faults == (FaultKind.UNAVAILABLE,)
    assert trace.faults == ()  # the tools' faults are another plan


@pytest.mark.parametrize(
    "kinds",
    [(FaultKind.UNAVAILABLE, FaultKind.UNAVAILABLE), (FaultKind.TIMEOUT, FaultKind.RATE_LIMIT)],
)
async def test_faults_on_both_models_stop_the_run_as_unavailable(
    kinds: tuple[FaultKind, ...],
) -> None:
    main, fallback = FakeModel(turn("не має")), FakeModel(turn("не має"))

    trace = await with_fallback(main, fallback, model_faults=FaultPlan(kinds=kinds)).run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert main.requests == [] and fallback.requests == []


# --- without_thinking


def test_without_thinking_keeps_every_other_block_and_message() -> None:
    question: MessageParam = {"role": "user", "content": "?"}

    kept = without_thinking([question, THOUGHT])

    assert kept[0] == question
    assert [block["type"] for block in kept[1]["content"]] == ["text", "tool_use"]  # type: ignore[index, union-attr]
    assert THOUGHT["content"][0]["type"] == "thinking"  # type: ignore[index]  # not changed


def test_a_reply_of_thinking_only_keeps_a_placeholder_so_the_api_takes_it() -> None:
    only: MessageParam = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "…", "signature": "sig"}],
    }

    kept = without_thinking([only])

    assert kept[0]["content"] == [{"type": "text", "text": "…"}]
