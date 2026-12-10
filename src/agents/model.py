"""The model the agent thinks with: a narrow interface, and Claude behind it.

The graph sees only `ChatModel.call` and the `ModelTurn` it returns, so the tests drive the graph
with a scripted fake and never pay for a call. `AnthropicChatModel` is the real one.

Unlike the extractor of stage 1, the model is not forced to call a tool (`tool_choice: auto`):
deciding when to search, when to calculate and when to answer is the agent's job.

The call is async (AsyncAnthropic): the service runs many requests on one event loop, and a sync
call would stop all of them while it waits. The client keeps a pool of HTTP connections, so the
caller makes one for the whole process (anthropic_client), closes it at the end and passes it in.

Retries and timeouts of one call are the SDK's own (models.yaml: timeout_s, max_retries). An error
left after them leaves `call` as a ModelCallError (src/llm/calls.py), never as the SDK's own class,
which stays behind as its cause: the graph stops the run with `error` and keeps the trace (#42).

Given `on_text`, the call is streamed (messages.stream): the service shows the farmer the answer
as the model writes it, and a cancelled call closes the stream, so the model stops writing for a
farmer who has gone. Without it the call is one messages.create, as the CLI runs of stage 3 were
measured with. Both make the same ModelTurn from the same request.

A call with tools uses the prompt cache (#57), three marks of the four the API allows. The cache
is a prefix match in the order tools, system, messages, so each mark ends a part that changes
less often than what follows it:
- the last tool: the tools are the same for every request and farmer (most of the ≈ 16K tokens
  every call starts with);
- the system prompt with the farmer's profile and corrections: the same for the farmer's next
  request, while the profile does not change;
- the conversation's end (the top-level mark, which the API moves along): the next step of the
  run reads all the steps before it.
An entry lives 5 minutes after its last read. A read costs 0.1 of the input price, a write 1.25
(limits.py), and input_tokens counts only the uncached rest of the prompt.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NotRequired, Protocol, TypedDict, cast

import anthropic
import httpx2
from anthropic.types import (
    CacheControlEphemeralParam,
    ContentBlockParam,
    Message,
    MessageParam,
    OutputConfigParam,
    TextBlockParam,
    ToolChoiceAutoParam,
    ToolParam,
    ToolResultBlockParam,
)
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from src.agents.trace import ToolCall
from src.extraction.anthropic_extractor import AnthropicConfig, OutputArgs
from src.guardrails.injection import as_data
from src.llm.calls import CallKind, ModelCallError, translate


class MalformedReply(Exception):
    """The model's reply cannot be acted on, e.g. a tool input that is not a JSON object."""


def is_transient(error: BaseException) -> bool:
    """A model failure the farmer can be told about: the API busy or out of reach, a broken reply.

    Any other one means the request itself is wrong (a bad key, a bad request): a bug to raise,
    as in stages 1 and 2. The agent (graph.py) and the summary (memory.py) share this rule.
    """
    if isinstance(error, ModelCallError):
        return error.transient
    return isinstance(error, MalformedReply)


def failure_text(error: ModelCallError | MalformedReply) -> str:
    """A model failure as the trace keeps it: our class, and for a failed call its kind."""
    if isinstance(error, MalformedReply):
        return f"MalformedReply: {error}"
    kind = f"status {error.status_code}" if error.kind is CallKind.STATUS else error.kind
    return f"ModelCallError ({kind}): {error}"


class ToolRequest(BaseModel):
    """One tool call the model asked for, before it runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    arguments: dict[str, JsonValue]


@dataclass(frozen=True)
class ModelTurn:
    """One model call as the graph needs it."""

    text: str  # the text blocks joined; the final answer when there are no tool requests
    tool_requests: tuple[ToolRequest, ...]
    input_tokens: int
    output_tokens: int
    latency_s: float
    finish: str  # the API's stop_reason: end_turn, tool_use, max_tokens, refusal, ...
    # The reply as it goes back in the next request. Claude Haiku 5.5 always thinks, and its
    # thinking blocks must be sent back unchanged, so this is the whole content, not the text.
    assistant_message: MessageParam
    # the prompt cache (#57): input_tokens is only the uncached rest of the prompt
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


class RequestArgs(TypedDict):
    """One request, sent as it is by messages.create or messages.stream."""

    model: str
    max_tokens: int
    system: str | Sequence[TextBlockParam]
    messages: Sequence[MessageParam]
    tools: NotRequired[Sequence[ToolParam]]
    tool_choice: NotRequired[ToolChoiceAutoParam]
    output_config: NotRequired[OutputConfigParam]
    cache_control: NotRequired[CacheControlEphemeralParam]  # the conversation's moving mark


type TextSink = Callable[[str], None]  # takes the reply's text as it comes, chunk by chunk


class ChatModel(Protocol):
    async def call(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        tools: Sequence[ToolParam],
        on_text: TextSink | None = None,
    ) -> ModelTurn: ...


@dataclass(frozen=True)
class ModelChoice:
    """A model of the agent's chain (#52): its models.yaml section, the model, its prices."""

    name: str  # the models.yaml section: what the trace names
    model: ChatModel
    prices: tuple[float, float]  # USD per 1M input and output tokens
    # the request's cost and token limits while this model thinks; None: the agent's own
    max_cost_usd: float | None = None
    max_tokens: int | None = None


EPHEMERAL: CacheControlEphemeralParam = {"type": "ephemeral"}  # the 5-minute prompt cache


def cached_tools(tools: Sequence[ToolParam]) -> list[ToolParam]:
    """The tools with a cache mark on the last one: they come first in the prompt and are the
    same for every request, so this mark is a read point every request shares. A copy: the
    caller's specs stay unmarked."""
    *rest, last = tools
    return [*rest, {**last, "cache_control": EPHEMERAL}]


THINKING_BLOCKS = frozenset({"thinking", "redacted_thinking"})
NO_TEXT = "…"  # what is left of a reply that was all thinking: the API refuses an empty one


def without_thinking(messages: Sequence[MessageParam]) -> list[MessageParam]:
    """The dialogue for another model: the thinking blocks of the replies left out.

    A thinking block is signed by the model that wrote it and goes back to that model only; a
    model asked without thinking, as the fallback is, reads the rest of each reply.
    """
    return [_thoughtless(message) for message in messages]


def _thoughtless(message: MessageParam) -> MessageParam:
    content = message["content"]
    if isinstance(content, str):
        return message
    blocks = list(content)  # typed as any iterable: read once
    kept = [block for block in blocks if _block_type(block) not in THINKING_BLOCKS]
    if len(kept) == len(blocks):
        return message
    return {**message, "content": kept or [{"type": "text", "text": NO_TEXT}]}


def _block_type(block: object) -> object:
    """A block's type, whether a dict (as replies are kept) or an SDK object."""
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def anthropic_client(config: AnthropicConfig) -> anthropic.AsyncAnthropic:
    """The client with the timeout and retries of models.yaml: one for the whole process.

    It holds a pool of connections: open it with `async with`, so the pool is closed in time.
    """
    return anthropic.AsyncAnthropic(timeout=config.timeout_s, max_retries=config.max_retries)


class AnthropicChatModel:
    def __init__(self, config: AnthropicConfig, client: anthropic.AsyncAnthropic) -> None:
        self.config = config
        self.client = client  # required: a client made here would leave its pool unclosed

    async def call(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        tools: Sequence[ToolParam],
        on_text: TextSink | None = None,
    ) -> ModelTurn:
        effort: OutputArgs = (
            {"output_config": {"effort": self.config.effort}} if self.config.effort else {}
        )
        request: RequestArgs = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": system,
            "messages": messages,
            **effort,
        }
        # with no tools (the dialogue's summary) the call only writes text, and caches nothing:
        # it is made once, so a cache write would be paid and never read
        if tools:
            request = {
                **request,
                "tools": cached_tools(tools),
                "tool_choice": {"type": "auto"},
                "system": [{"type": "text", "text": system, "cache_control": EPHEMERAL}],
                "cache_control": EPHEMERAL,
            }
        started = time.perf_counter()
        try:
            if on_text is None:
                response = await self.client.messages.create(**request)
            else:
                response = await self._streamed(request, on_text)
        # a stream's body broken mid-read is the transport's error: the SDK does not wrap it
        except (anthropic.APIError, httpx2.TransportError) as error:
            raise translate(error) from error
        return _turn(response, latency_s=time.perf_counter() - started)

    async def _streamed(self, request: RequestArgs, on_text: TextSink) -> Message:
        """The same request, its text given to `on_text` as it comes. A cancelled call leaves
        the `async with`, which closes the HTTP stream: the model stops writing for no one."""
        async with self.client.messages.stream(**request) as stream:
            async for event in stream:
                if event.type == "text":
                    on_text(event.text)
            return await stream.get_final_message()


def _turn(response: Message, *, latency_s: float) -> ModelTurn:
    """The reply as the graph needs it, streamed or not."""
    return ModelTurn(
        text="".join(block.text for block in response.content if block.type == "text"),
        tool_requests=tuple(
            _tool_request(block) for block in response.content if block.type == "tool_use"
        ),
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        # None when the request cached nothing
        cache_write_tokens=response.usage.cache_creation_input_tokens or 0,
        cache_read_tokens=response.usage.cache_read_input_tokens or 0,
        latency_s=latency_s,
        finish=response.stop_reason or "unknown",
        # every block as plain JSON, unchanged: thinking must go back with its signature, and
        # the graph's checkpoint keeps JSON as it is but refuses an SDK object it does not know
        assistant_message={
            "role": "assistant",
            # the same fields as the SDK's *BlockParam: a response block dumped as a request one
            "content": cast(
                list[ContentBlockParam],
                [
                    block.model_dump(mode="json", exclude_none=True)
                    for block in response.content
                ],
            ),
        },
    )


def _tool_request(block: anthropic.types.ToolUseBlock) -> ToolRequest:
    """The SDK types a tool input as any object: it is validated as JSON here, at the boundary."""
    try:
        return ToolRequest.model_validate(
            {"id": block.id, "name": block.name, "arguments": block.input}
        )
    except ValidationError as error:
        raise MalformedReply(f"tool call {block.id}: input is not a JSON object") from error


def tool_results_message(calls: Sequence[ToolCall]) -> MessageParam:
    """Every result of one model turn in one user message, in the order the model asked.

    One message, not one per call: split results teach the model to stop calling tools in
    parallel. A failed call goes back as is_error, so the model sees what went wrong.
    """
    return {"role": "user", "content": [_tool_result(call) for call in calls]}


def _tool_result(call: ToolCall) -> ToolResultBlockParam:
    content = call.error if call.error is not None else call.result or ""
    if call.injection_signals:  # the model reads it as data, opened by a note of code (#53)
        content = as_data(content, call.injection_signals)
    if call.error is not None:
        return {"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": True}
    return {"type": "tool_result", "tool_use_id": call.id, "content": content}
