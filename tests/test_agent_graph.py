import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import MessageParam, ToolParam
from pydantic import BaseModel, Field

from src.agents.events import AgentEvent, StepEvent, TokenEvent
from src.agents.graph import Agent
from src.agents.limits import Limits, StopReason
from src.agents.model import (
    AnthropicChatModel,
    ChatModel,
    MalformedReply,
    ModelTurn,
    TextSink,
)
from src.agents.tools import AgentTool, Tool, ToolArgs, ToolDescription
from src.agents.trace import SummaryCall, Trace
from src.extraction.anthropic_extractor import AnthropicConfig
from src.llm.calls import CallKind, ModelCallError
from src.rag.documents import read_jsonl
from tests.agent_fixtures import Clock, FakeModel, ask, tool_results, turn

LIMITS = Limits(
    max_steps=5, max_tokens=10_000, max_cost_usd=1.0, tool_timeout_s=1, request_timeout_s=60
)
PRICES = (1.0, 5.0)  # USD per 1M tokens
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
MODEL_CONFIG = AnthropicConfig(
    model="claude-haiku-5-5", timeout_s=60, max_retries=0, max_tokens=8192
)

pytestmark = pytest.mark.anyio


class QueryArgs(ToolArgs):
    query: str = Field(min_length=1)


class NoArgs(ToolArgs):
    pass


class Found(BaseModel):
    """The output schema of the test tools."""

    text: str


def found(text: str) -> str:
    return Found(text=text).model_dump_json()


def tool(name: str, run: Callable[..., object], args: type[ToolArgs] = QueryArgs) -> Tool[Any]:
    description = ToolDescription(
        name=name, version="v1", side_effect=False, description=f"{name} for tests"
    )
    return Tool(description=description, args=args, func=run, output=Found)  # type: ignore[arg-type]


def search(args: QueryArgs) -> str:
    return found(f"знайдено: {args.query}")


SEARCH = tool("search_corpus", search)


def make_agent(
    model: ChatModel,
    tools: tuple[AgentTool, ...] = (SEARCH,),
    limits: Limits = LIMITS,
    clock: Clock | None = None,
) -> Agent:
    return Agent(
        model=model,
        tools=tools,
        system="Ти помічник фермера.",
        limits=limits,
        prices=PRICES,
        model_name="haiku-5.5",
        prompt_version="v1",
        clock=clock or Clock(),
    )


# --- answering


async def test_a_direct_answer_ends_the_run_as_answered_with_one_step_and_its_cost() -> None:
    model = FakeModel(turn("Через 5 днів [S1]."))

    trace = await make_agent(model).run("Коли мені заплатять?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert trace.answer == "Через 5 днів [S1]."
    assert not trace.partial
    assert len(trace.steps) == 1
    assert trace.usage.steps == 1
    assert trace.usage.cost_usd == pytest.approx((100 * 1 + 20 * 5) / 1_000_000)
    assert trace.steps[0].cost_usd == pytest.approx(trace.usage.cost_usd)


async def test_a_step_keeps_its_cached_tokens_and_pays_the_cache_rates_for_them() -> None:
    cached = replace(turn("Через 5 днів [S1]."), cache_write_tokens=400, cache_read_tokens=8000)
    model = FakeModel(cached)

    trace = await make_agent(model).run("Коли мені заплатять?")

    step = trace.steps[0]
    assert (step.input_tokens, step.cache_write_tokens, step.cache_read_tokens) == (100, 400, 8000)
    # (100 * 1 + 20 * 5 + 400 * 1.25 + 8000 * 0.1) / 1M
    assert step.cost_usd == pytest.approx(0.0015)
    assert trace.usage.tokens == 100 + 20 + 400 + 8000


async def test_the_trace_names_the_model_and_the_version_of_the_prompt() -> None:
    trace = await make_agent(FakeModel(turn("ok"))).run("Коли мені заплатять?")

    assert (trace.model, trace.prompt_version) == ("haiku-5.5", "v1")


async def test_the_model_gets_the_system_prompt_the_question_and_the_tool_specs() -> None:
    model = FakeModel(turn("ok"))

    await make_agent(model).run("Коли мені заплатять?")

    request = model.requests[0]
    assert request["system"] == "Ти помічник фермера."
    assert request["messages"] == [{"role": "user", "content": "Коли мені заплатять?"}]
    assert request["tools"] == [SEARCH.spec]


# --- memory: the dialogue so far, the profile and the summary (conversation.py)


async def test_the_dialogue_so_far_goes_before_the_question() -> None:
    model = FakeModel(turn("Так, до 15 грудня."))
    history = (
        {"role": "user", "content": "Коли мені заплатять за own_001?"},
        {"role": "assistant", "content": "Протягом 5 днів після поставки, п. 5.2."},
    )

    trace = await make_agent(model).run("А якщо поставка 10 грудня?", history=history)

    assert model.requests[0]["messages"] == [
        *history,
        {"role": "user", "content": "А якщо поставка 10 грудня?"},
    ]
    assert trace.question == "А якщо поставка 10 грудня?"  # the trace keeps this question only


async def test_the_context_follows_the_system_prompt() -> None:
    model = FakeModel(turn("ok"))
    context = "# Farmer profile\n- region: Одеська область"

    await make_agent(model).run("?", context=context)

    assert model.requests[0]["system"] == f"Ти помічник фермера.\n\n{context}"


async def test_the_summary_made_before_the_request_lands_in_the_trace() -> None:
    summary = SummaryCall(prompt_version="v1", folded_turns=2, cost_usd=0.0003)

    trace = await make_agent(FakeModel(turn("ok"))).run("?", summary=summary)

    assert trace.summary == summary
    assert trace.cost_usd == pytest.approx(trace.usage.cost_usd + 0.0003)


async def test_a_request_without_memory_is_the_same_as_before() -> None:
    model = FakeModel(turn("ok"))

    trace = await make_agent(model).run("?")

    assert model.requests[0]["system"] == "Ти помічник фермера."
    assert trace.summary is None


async def test_a_tool_result_goes_back_to_the_model_and_lands_in_the_trace() -> None:
    model = FakeModel(turn("Шукаю.", ask(query="строк оплати")), turn("Через 5 днів [S1]."))

    trace = await make_agent(model).run("Коли мені заплатять?")

    assert trace.stop_reason == StopReason.ANSWERED
    assert tool_results(model, 1) == [
        {"type": "tool_result", "tool_use_id": "t1", "content": found("знайдено: строк оплати")}
    ]
    first = trace.steps[0]
    assert first.text == "Шукаю."
    assert [(c.name, c.arguments, c.result) for c in first.tool_calls] == [
        ("search_corpus", {"query": "строк оплати"}, found("знайдено: строк оплати"))
    ]
    assert trace.steps[1].tool_calls == ()


async def test_several_tool_calls_of_one_turn_all_run_and_go_back_in_one_message() -> None:
    model = FakeModel(
        turn("", ask(call_id="a", query="ціна"), ask(call_id="b", query="штраф")),
        turn("готово"),
    )

    await make_agent(model).run("Порівняй")

    assert [block["tool_use_id"] for block in tool_results(model, 1)] == ["a", "b"]


# --- limits


async def test_the_step_limit_stops_a_model_that_never_answers() -> None:
    model = FakeModel(turn("", ask(query="ще раз")))

    trace = await make_agent(model, limits=LIMITS.model_copy(update={"max_steps": 3})).run("?")

    assert trace.stop_reason == StopReason.MAX_STEPS
    assert trace.partial
    assert trace.usage.steps == 3
    assert len(model.requests) == 3  # no fourth call


async def test_check_all_documents_stops_on_the_token_budget_with_a_partial_answer() -> None:
    contracts = [f"own_{number:03d}" for number in range(1, 11)]
    model = FakeModel(
        *(turn("", ask(query=contract), tokens=(300, 50)) for contract in contracts)
    )
    limits = LIMITS.model_copy(update={"max_tokens": 1000, "max_steps": 20})

    trace = await make_agent(model, limits=limits).run("Перевір усі мої договори")

    assert trace.stop_reason == StopReason.BUDGET
    assert trace.usage.tokens == 1050  # 350 per call: stopped before the fourth call
    assert len(model.requests) == 3
    assert trace.answer is not None
    assert "бюджет" in trace.answer
    for checked in contracts[:3]:
        assert f"знайдено: {checked}" in trace.answer
    assert "own_004" not in trace.answer


async def test_the_dollar_budget_stops_the_run() -> None:
    model = FakeModel(turn("", ask(query="x"), tokens=(1000, 1000)))  # 0.006 USD per call
    limits = LIMITS.model_copy(update={"max_cost_usd": 0.01})

    trace = await make_agent(model, limits=limits).run("?")

    assert trace.stop_reason == StopReason.BUDGET
    assert trace.usage.steps == 2


async def test_the_request_timeout_stops_the_run_before_the_next_model_call() -> None:
    clock = Clock()

    def slow_search(args: QueryArgs) -> str:
        clock.now += 61  # the request has run past its 60 s
        return found("знайдено")

    model = FakeModel(turn("", ask(query="x")), turn("never"))
    agent = make_agent(model, tools=(tool("search_corpus", slow_search),), clock=clock)

    trace = await agent.run("?")

    assert trace.stop_reason == StopReason.TIMEOUT
    assert len(model.requests) == 1
    assert "задовго" in (trace.answer or "")


# --- tool failures go back to the model, the run goes on


async def test_a_tool_over_its_timeout_becomes_an_error_result_and_the_run_goes_on() -> None:
    release = threading.Event()

    def stuck(args: QueryArgs) -> str:
        release.wait(timeout=5)
        return "too late"

    model = FakeModel(turn("", ask(query="x")), turn("Не вдалося знайти."))
    limits = LIMITS.model_copy(update={"tool_timeout_s": 0.05})
    try:
        agent = make_agent(model, tools=(tool("search_corpus", stuck),), limits=limits)
        trace = await agent.run("?")
    finally:
        release.set()

    assert trace.stop_reason == StopReason.ANSWERED
    call = trace.steps[0].tool_calls[0]
    assert (call.result, call.error) == (None, "timeout after 0.05 s")
    assert call.tool_version == "v1"
    assert tool_results(model, 1)[0]["is_error"] is True


class LoopTool:
    """A search tool that runs on the event loop, as an MCP tool does; `body` is its work."""

    name = "search_corpus"
    version = "v1"
    side_effect = False

    def __init__(self, body: Callable[[], Awaitable[str]]) -> None:
        self.body = body

    @property
    def spec(self) -> ToolParam:
        return SEARCH.spec

    async def run(self, arguments: object) -> str:
        return await self.body()

    async def check_arguments(self, arguments: object) -> None:
        pass

    def check_output(self, text: str) -> None:
        pass


async def test_a_cancelled_request_cancels_the_tool_calls_it_waits_for() -> None:
    # the client went away: its calls must not run on for nothing
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def hang() -> str:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return found("never")

    model = FakeModel(turn("", ask(query="x")), turn("ok"))
    run = asyncio.create_task(make_agent(model, tools=(LoopTool(hang),)).run("?"))
    await started.wait()

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert cancelled.is_set()


async def test_a_call_cancelled_before_the_timeout_is_not_reported_as_a_timeout() -> None:
    async def cancelled() -> str:
        raise asyncio.CancelledError  # e.g. a task group inside the MCP client gave up

    model = FakeModel(turn("", ask(query="x")), turn("Не вдалося."))

    trace = await make_agent(model, tools=(LoopTool(cancelled),)).run("?")

    assert trace.steps[0].tool_calls[0].error == "CancelledError: the call was cancelled"
    assert trace.stop_reason == StopReason.ANSWERED


async def test_an_unknown_tool_becomes_an_error_result() -> None:
    model = FakeModel(turn("", ask(name="send_email", to="x")), turn("Не можу."))

    trace = await make_agent(model).run("?")

    assert trace.steps[0].tool_calls[0].error == "unknown tool: send_email"
    assert trace.stop_reason == StopReason.ANSWERED


async def test_a_tool_that_returns_no_text_becomes_an_error_result() -> None:
    model = FakeModel(turn("", ask(query="x")), turn("Не вийшло."))

    trace = await make_agent(model, tools=(tool("search_corpus", lambda args: None),)).run("?")

    assert trace.steps[0].tool_calls[0].error == "tool returned NoneType, not text"
    assert trace.stop_reason == StopReason.ANSWERED


async def test_two_calls_with_the_same_id_both_run() -> None:
    model = FakeModel(turn("", ask(query="ціна"), ask(query="штраф")), turn("готово"))

    trace = await make_agent(model).run("?")

    assert [call.result for call in trace.steps[0].tool_calls] == [
        found("знайдено: ціна"),
        found("знайдено: штраф"),
    ]


async def test_each_tool_call_reports_its_own_latency() -> None:
    def slow(args: NoArgs) -> str:
        time.sleep(0.1)
        return found("повільно")

    model = FakeModel(
        turn("", ask(call_id="a", query="x"), ask(name="slow", call_id="b")), turn("готово")
    )

    trace = await make_agent(model, tools=(SEARCH, tool("slow", slow, NoArgs))).run("?")

    fast_call, slow_call = trace.steps[0].tool_calls
    assert fast_call.latency_s < 0.05 <= 0.1 <= slow_call.latency_s


class SlowModel(FakeModel):
    """Takes delay_s to answer, as the API does, and leaves the loop free meanwhile."""

    def __init__(self, *script: ModelTurn | Exception, delay_s: float) -> None:
        super().__init__(*script)
        self.delay_s = delay_s

    async def call(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        tools: Sequence[ToolParam],
        on_text: TextSink | None = None,
    ) -> ModelTurn:
        await asyncio.sleep(self.delay_s)
        return await super().call(system=system, messages=messages, tools=tools, on_text=on_text)


async def test_two_runs_at_once_wait_side_by_side_not_one_after_the_other() -> None:
    # the service runs every request on one event loop: neither a model call nor a local tool
    # may hold the other requests while it waits
    pause_s = 0.3

    def slow_search(args: QueryArgs) -> str:
        time.sleep(pause_s)  # blocking, as the search models are: it runs in a worker thread
        return found("знайдено")

    agents = [
        make_agent(
            SlowModel(turn("", ask(query="x")), turn("ok"), delay_s=pause_s),
            tools=(tool("search_corpus", slow_search),),
        )
        for _ in range(2)
    ]
    started = time.perf_counter()

    traces = await asyncio.gather(*(agent.run("?") for agent in agents))

    assert [trace.stop_reason for trace in traces] == [StopReason.ANSWERED] * 2
    # each run waits 3 × 0.3 s (model, tool, model): side by side 0.9 s, one after the other 1.8 s
    assert time.perf_counter() - started < 1.4


async def test_a_tool_that_raises_becomes_an_error_result_with_the_exception() -> None:
    def broken(args: QueryArgs) -> str:
        raise ValueError("no such contract")

    model = FakeModel(turn("", ask(query="x")), turn("Не знайшов договір."))

    trace = await make_agent(model, tools=(tool("search_corpus", broken),)).run("?")

    assert trace.steps[0].tool_calls[0].error == "ValueError: no such contract"
    assert trace.stop_reason == StopReason.ANSWERED


async def test_invalid_arguments_go_back_to_the_model_which_fixes_the_call() -> None:
    model = FakeModel(
        turn("", ask(query="")),
        turn("", ask(call_id="t2", query="строк оплати")),
        turn("Через 5 днів [S1]."),
    )

    trace = await make_agent(model).run("Коли мені заплатять?")

    rejected = trace.steps[0].tool_calls[0]
    assert rejected.error is not None
    assert rejected.error.startswith("invalid arguments for search_corpus: query:")
    assert tool_results(model, 1)[0]["is_error"] is True
    assert tool_results(model, 1)[0]["content"] == rejected.error
    assert trace.steps[1].tool_calls[0].result == found("знайдено: строк оплати")
    assert trace.stop_reason == StopReason.ANSWERED


async def test_the_trace_keeps_the_version_of_each_tool_called() -> None:
    model = FakeModel(
        turn("", ask(call_id="a", query="ціна"), ask(name="send_email", call_id="b")),
        turn("готово"),
    )

    trace = await make_agent(model).run("?")

    found, unknown = trace.steps[0].tool_calls
    assert (found.name, found.tool_version) == ("search_corpus", "v1")
    assert (unknown.name, unknown.tool_version) == ("send_email", None)


def test_two_tools_with_one_name_are_refused_when_the_agent_is_built() -> None:
    with pytest.raises(ValueError, match="duplicate tool names: search_corpus"):
        make_agent(FakeModel(turn("ok")), tools=(SEARCH, tool("search_corpus", search)))


# --- model failures stop the run


@pytest.mark.parametrize(
    "error, says, reason",
    [
        (
            ModelCallError(CallKind.STATUS, "overloaded", 529),
            "ModelCallError (status 529): overloaded",
            StopReason.UNAVAILABLE,
        ),
        (
            ModelCallError(CallKind.TIMEOUT, "Request timed out."),
            "ModelCallError (timeout)",
            StopReason.UNAVAILABLE,
        ),
        (
            ModelCallError(CallKind.CONNECTION, "Connection error."),
            "ModelCallError (connection)",
            StopReason.UNAVAILABLE,
        ),
        (
            MalformedReply("tool input is not JSON"),
            "MalformedReply: tool input is not JSON",
            StopReason.ERROR,
        ),
    ],
)
async def test_a_model_failure_left_after_the_sdk_retries_stops_the_run(
    error: Exception, says: str, reason: StopReason
) -> None:
    model = FakeModel(turn("", ask(query="x")), error)

    trace = await make_agent(model).run("?")

    assert trace.stop_reason == reason
    assert trace.error is not None and says in trace.error
    assert trace.usage.steps == 1  # the failed call cost nothing
    assert "знайдено: x" in (trace.answer or "")


async def test_an_error_that_means_the_request_is_wrong_is_raised() -> None:
    model = FakeModel(ModelCallError(CallKind.STATUS, "bad key", 401))

    with pytest.raises(ModelCallError, match="bad key"):
        await make_agent(model).run("?")


def real_model_failing_with(error: anthropic.APIError) -> AnthropicChatModel:
    """The real model behind a client that only fails: the SDK's error meets our boundary."""

    def fail(**_: object) -> object:
        raise error

    client = SimpleNamespace(messages=SimpleNamespace(create=fail))
    return AnthropicChatModel(MODEL_CONFIG, client=client)  # type: ignore[arg-type]


async def test_a_timeout_of_the_real_model_reaches_the_trace_as_a_model_call_error() -> None:
    model = real_model_failing_with(anthropic.APITimeoutError(request=REQUEST))

    trace = await make_agent(model).run("?")

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert trace.error is not None
    assert trace.error.startswith("ModelCallError (timeout): Request timed out")


async def test_a_wrong_request_to_the_real_model_is_raised_as_a_model_call_error() -> None:
    bad_key = anthropic.AuthenticationError(
        "bad key", response=httpx2.Response(401, request=REQUEST), body=None
    )
    model = real_model_failing_with(bad_key)

    with pytest.raises(ModelCallError) as raised:
        await make_agent(model).run("?")

    assert raised.value.status_code == 401
    assert raised.value.__cause__ is bad_key


@pytest.mark.parametrize(
    "finish", ["refusal", "max_tokens", "model_context_window_exceeded", "pause_turn"]
)
async def test_a_reply_that_is_neither_an_answer_nor_tool_use_stops_the_run_as_error(
    finish: str,
) -> None:
    model = FakeModel(turn("", ask(query="x"), finish=finish))

    trace = await make_agent(model).run("?")

    assert trace.stop_reason == StopReason.ERROR
    assert trace.error == f"model stopped: {finish}"
    assert trace.steps[0].tool_calls == ()  # a cut reply's tool calls are not run


# --- the trace file


async def test_a_run_appends_its_trace_to_the_file(tmp_path: Path) -> None:
    path = tmp_path / "traces" / "run.jsonl"
    agent = make_agent(FakeModel(turn("ok")))

    first = await agent.run("перше", trace_file=path)
    second = await agent.run("друге", trace_file=path)

    assert read_jsonl(path, Trace) == (first, second)
    assert first.request_id != second.request_id


# --- what the run tells as it goes (#49)


def told(events: Sequence[AgentEvent]) -> list[tuple[str, int, str]]:
    """Each step's text joined, then its step event: the chunks' split is the model's own."""
    shown: list[tuple[str, int, str]] = []
    for event in events:
        if isinstance(event, TokenEvent) and shown and shown[-1][:2] == ("token", event.step):
            shown[-1] = ("token", event.step, shown[-1][2] + event.text)
        elif isinstance(event, TokenEvent):
            shown.append(("token", event.step, event.text))
        else:
            shown.append(("step", event.step, ",".join(event.tools)))
    return shown


async def test_a_run_tells_the_text_of_each_step_as_it_comes_then_the_step() -> None:
    model = FakeModel(turn("Шукаю.", ask(query="оплата")), turn("Через 5 днів."))
    events: list[AgentEvent] = []

    trace = await make_agent(model).run("Коли мені заплатять?", on_event=events.append)

    assert told(events) == [
        ("token", 1, "Шукаю."),
        ("step", 1, "search_corpus"),
        ("token", 2, "Через 5 днів."),
        ("step", 2, ""),
    ]
    assert len([e for e in events if isinstance(e, TokenEvent)]) == 4  # streamed, in chunks
    assert trace.answer == "Через 5 днів."


async def test_a_step_without_text_tells_only_the_step() -> None:
    model = FakeModel(turn("", ask(query="оплата")), turn("ok"))
    events: list[AgentEvent] = []

    await make_agent(model).run("Коли мені заплатять?", on_event=events.append)

    assert events[0] == StepEvent(step=1, tools=("search_corpus",))


async def test_a_run_without_a_sink_streams_nothing_and_answers_the_same() -> None:
    events: list[AgentEvent] = []
    streamed = await make_agent(FakeModel(turn("ok"))).run("питання", on_event=events.append)

    plain = await make_agent(FakeModel(turn("ok"))).run("питання")

    assert (plain.answer, plain.usage) == (streamed.answer, streamed.usage)


async def test_a_failed_model_call_tells_no_step() -> None:
    error = ModelCallError(CallKind.STATUS, "overloaded", 529)
    events: list[AgentEvent] = []

    trace = await make_agent(FakeModel(error)).run("питання", on_event=events.append)

    assert trace.stop_reason == StopReason.UNAVAILABLE
    assert events == []
