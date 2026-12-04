import json
from dataclasses import replace
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from anthropic.types import TextBlock, ThinkingBlock, ToolUseBlock

from src.agents.model import (
    AnthropicChatModel,
    MalformedReply,
    ModelTurn,
    ToolRequest,
    anthropic_client,
    failure_text,
    is_transient,
    tool_results_message,
)
from src.agents.trace import ToolCall
from src.extraction.anthropic_extractor import AnthropicConfig
from src.llm.calls import CallKind, ModelCallError

CONFIG = AnthropicConfig(
    model="claude-haiku-5-5", timeout_s=60, max_retries=3, max_tokens=8192, effort="medium"
)
SEARCH_TOOL = {
    "name": "search_corpus",
    "description": "Search the farmer's contract and the law.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
}
QUESTION = [{"role": "user", "content": "Коли мені заплатять?"}]
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

THINKING = ThinkingBlock(type="thinking", thinking="", signature="sig")
SAY = TextBlock(type="text", text="Шукаю строк оплати.")
SEARCH = ToolUseBlock(
    type="tool_use", id="toolu_1", name="search_corpus", input={"query": "строк оплати"}
)
type Block = ThinkingBlock | TextBlock | ToolUseBlock

pytestmark = pytest.mark.anyio


def reply(*content: Block, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=list(content),
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=900, output_tokens=70),
    )


class FakeClient:
    """Answers every call with one outcome and keeps the requests."""

    def __init__(self, outcome: object) -> None:
        self.calls: list[dict[str, object]] = []
        self.messages = SimpleNamespace(create=self._create)
        self._outcome = outcome

    async def _create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


async def call(
    outcome: object, config: AnthropicConfig = CONFIG, tools: tuple[object, ...] = (SEARCH_TOOL,)
) -> tuple[ModelTurn, FakeClient]:
    client = FakeClient(outcome)
    model = AnthropicChatModel(config, client=client)  # type: ignore[arg-type]
    turn = await model.call(
        system="Ти помічник фермера.",
        messages=QUESTION,  # type: ignore[arg-type]
        tools=list(tools),  # type: ignore[arg-type]
    )
    return turn, client


# --- the client


def test_the_client_is_async_with_the_timeout_and_retries_of_the_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # an async def of the service must never wait on a sync SDK call: it would stop the loop
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    client = anthropic_client(CONFIG)

    assert isinstance(client, anthropic.AsyncAnthropic)
    assert client.timeout == 60
    assert client.max_retries == 3


# --- the request


async def test_the_request_lets_the_model_choose_a_tool_and_sets_the_effort() -> None:
    _, client = await call(reply(SAY))
    request = client.calls[0]

    assert request["model"] == "claude-haiku-5-5"
    assert request["max_tokens"] == 8192
    assert request["system"] == "Ти помічник фермера."
    assert request["messages"] == QUESTION
    assert request["tools"] == [SEARCH_TOOL]
    assert request["tool_choice"] == {"type": "auto"}  # the agent decides, nothing is forced
    assert request["output_config"] == {"effort": "medium"}


async def test_without_an_effort_the_request_sends_no_output_config() -> None:
    _, client = await call(reply(SAY), config=replace(CONFIG, effort=None))

    assert "output_config" not in client.calls[0]


async def test_without_tools_the_request_sends_neither_tools_nor_a_tool_choice() -> None:
    # a call that only writes text (the dialogue's summary); the API refuses tool_choice alone
    turn, client = await call(reply(SAY), tools=())

    assert "tools" not in client.calls[0]
    assert "tool_choice" not in client.calls[0]
    assert turn.tool_requests == ()


# --- the turn


async def test_a_tool_use_reply_becomes_tool_requests_with_their_arguments() -> None:
    turn, _ = await call(reply(THINKING, SAY, SEARCH, stop_reason="tool_use"))

    assert turn.tool_requests == (
        ToolRequest(id="toolu_1", name="search_corpus", arguments={"query": "строк оплати"}),
    )
    assert turn.text == "Шукаю строк оплати."
    assert turn.finish == "tool_use"
    assert (turn.input_tokens, turn.output_tokens) == (900, 70)
    assert turn.latency_s >= 0


async def test_a_text_reply_is_a_final_answer_with_no_tool_requests() -> None:
    turn, _ = await call(reply(TextBlock(type="text", text="Через 5 днів [S1]."), THINKING))

    assert turn.tool_requests == ()
    assert turn.text == "Через 5 днів [S1]."
    assert turn.finish == "end_turn"


async def test_the_assistant_message_keeps_every_block_for_the_next_request() -> None:
    turn, _ = await call(reply(THINKING, SAY, SEARCH, stop_reason="tool_use"))

    # thinking blocks must go back unchanged, so the whole content is kept, not only the text
    assert turn.assistant_message == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Шукаю строк оплати."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "search_corpus",
                "input": {"query": "строк оплати"},
            },
        ],
    }


async def test_the_assistant_message_is_plain_json_a_checkpoint_keeps_as_it_is() -> None:
    turn, _ = await call(reply(THINKING, SAY, SEARCH, stop_reason="tool_use"))

    # graph.py checkpoints the messages; an SDK object there would be refused on load
    assert json.loads(json.dumps(turn.assistant_message)) == turn.assistant_message


async def test_tool_input_that_is_not_a_json_object_is_a_malformed_reply() -> None:
    # the SDK's own type would refuse it: built unchecked, as a reply off its schema would come
    broken = ToolUseBlock.model_construct(
        type="tool_use", id="toolu_1", name="search_corpus", input="oops"
    )

    with pytest.raises(MalformedReply, match="toolu_1"):
        await call(reply(broken, stop_reason="tool_use"))


async def test_a_missing_stop_reason_is_named_unknown_not_none() -> None:
    turn, _ = await call(SimpleNamespace(**{**vars(reply(SAY)), "stop_reason": None}))

    assert turn.finish == "unknown"


def status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    return cls("no", response=httpx2.Response(code, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "error, kind",
    [
        (anthropic.APITimeoutError(request=REQUEST), CallKind.TIMEOUT),
        (anthropic.APIConnectionError(request=REQUEST), CallKind.CONNECTION),
        (status_error(anthropic.RateLimitError, 429), CallKind.STATUS),
        (status_error(anthropic.InternalServerError, 529), CallKind.STATUS),
        (status_error(anthropic.AuthenticationError, 401), CallKind.STATUS),
        (status_error(anthropic.BadRequestError, 400), CallKind.STATUS),
        (
            anthropic.APIResponseValidationError(
                response=httpx2.Response(200, request=REQUEST), body=None
            ),
            CallKind.RESPONSE,
        ),
    ],
)
async def test_an_error_left_after_the_sdk_retries_reaches_the_caller_as_a_model_call_error(
    error: anthropic.APIError, kind: CallKind
) -> None:
    with pytest.raises(ModelCallError) as raised:
        await call(error)

    assert raised.value.kind is kind
    assert raised.value.__cause__ is error  # the SDK's error stays behind, as the cause


@pytest.mark.parametrize(
    "error",
    [
        ModelCallError(CallKind.TIMEOUT, "Request timed out."),
        ModelCallError(CallKind.CONNECTION, "Connection error."),
        ModelCallError(CallKind.STATUS, "slow down", 429),
        ModelCallError(CallKind.STATUS, "overloaded", 529),
        MalformedReply("tool input is not JSON"),
    ],
)
def test_a_busy_or_unreachable_model_is_a_transient_failure(error: Exception) -> None:
    assert is_transient(error) is True


@pytest.mark.parametrize(
    "error",
    [
        ModelCallError(CallKind.STATUS, "bad key", 401),
        ModelCallError(CallKind.STATUS, "bad request", 400),
        ModelCallError(CallKind.RESPONSE, "the reply does not read as the SDK expects"),
        anthropic.APITimeoutError(request=REQUEST),  # the SDK's own class never gets this far
        ValueError("a bug of ours"),
    ],
)
def test_a_wrong_request_or_a_bug_is_not_transient(error: Exception) -> None:
    assert is_transient(error) is False


@pytest.mark.parametrize(
    "error, text",
    [
        (
            ModelCallError(CallKind.TIMEOUT, "Request timed out."),
            "ModelCallError (timeout): Request timed out.",
        ),
        (
            ModelCallError(CallKind.STATUS, "overloaded", 529),
            "ModelCallError (status 529): overloaded",
        ),
        (MalformedReply("tool input is not JSON"), "MalformedReply: tool input is not JSON"),
    ],
)
def test_a_failure_is_named_by_its_class_and_kind_for_the_trace(
    error: Exception, text: str
) -> None:
    assert failure_text(error) == text


# --- tool results


def test_all_tool_results_go_back_in_one_user_message_in_order() -> None:
    found = ToolCall(id="toolu_1", name="search_corpus", arguments={}, result="S1", latency_s=1)
    failed = ToolCall(
        id="toolu_2", name="search_corpus", arguments={}, error="timeout after 20 s", latency_s=20
    )

    message = tool_results_message((found, failed))

    assert message == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "S1"},
            {
                "type": "tool_result",
                "tool_use_id": "toolu_2",
                "content": "timeout after 20 s",
                "is_error": True,
            },
        ],
    }
