"""One model call, its check and one fix: the loop new model calls are written through (#4).

    replies = call_with_one_fix(create, messages, check, fix)

- create(messages) sends one request (the SDK retries and times out on its own, models.yaml);
- check(reply) gives the value, or the error to send back;
- fix(reply, error) gives the turns that ask for the fix, appended to the messages.

A reply that fails the check is sent back once. One cut off or refused is not: asking again
meets the same limit. Every reply paid for counts in the tokens, the fix's too.

Errors (review of 12.11, G-005 and G-011):
- the first request failing raises ModelCallError: nothing was paid, nothing is lost;
- the fix request failing for a passing reason (timeout, connection, 429, 5xx) keeps the first
  paid reply and its tokens: `error` stays the check's, `fix_error` says why no fix came; one the
  API refuses as wrong (400, 401) means the fix itself is wrong, and is raised, with the paid
  reply in its `paid`, so its tokens can still be counted;
- the SDK's exception classes never leave this module: the caller catches ModelCallError and asks
  it whether the farmer can be told (transient) or it is a bug to raise;
- an error event in the middle of a stream (the API overloaded after it took the request) comes
  from the SDK with the response's status, a 200: `translate` gives it the status its error type
  stands for (overloaded_error → 529), so it is transient as the same error before the stream (#52);
- a connection that breaks while a stream's body is read raises the transport's own error
  (httpx2), which the SDK's stream does not wrap: `translate` takes it too, as a lost
  connection or a timeout, so the agent falls back as it does before the stream (#77).

Four copies of this loop live on in stages 1 and 2 (anthropic_extractor.py,
openrouter_extractor.py, answerer.py, judge.py): the report numbers rest on them, so they move
here after the hand-in. The agent's own model call is not this loop: it decides itself when to
answer. Its errors are ModelCallError all the same, by `translate` in src/agents/model.py (#42).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import anthropic
import httpx2
from anthropic.types import MessageParam

from src.extraction.retry import is_retryable

NO_FIX_STOP_REASONS = frozenset({"refusal", "max_tokens"})  # asking again meets the same
HTTP_ERROR = 400  # a status below it came with a reply that started well
INTERNAL_ERROR = 500
# The error types of the API (an error event of a stream names only its type), as their statuses
STREAM_ERROR_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": INTERNAL_ERROR,
    "timeout_error": 504,
    "overloaded_error": 529,
}


class CallKind(StrEnum):
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    STATUS = "status"  # the API answered with an error status
    RESPONSE = "response"  # the API's reply does not read as the SDK expects


class Usage(Protocol):
    @property
    def input_tokens(self) -> int: ...
    @property
    def output_tokens(self) -> int: ...


class Reply(Protocol):
    """What the loop reads of a reply: an anthropic Message is one."""

    @property
    def stop_reason(self) -> str | None: ...
    @property
    def usage(self) -> Usage: ...


class ModelCallError(Exception):
    """A model request that failed after the SDK's own retries, in our terms, not the SDK's."""

    def __init__(
        self,
        kind: CallKind,
        message: str,
        status_code: int | None = None,
        paid: tuple[Reply, ...] = (),
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.paid = paid  # replies paid for before it failed: their tokens still count

    @property
    def transient(self) -> bool:
        """Busy or out of reach: the farmer can be told. Otherwise the request is wrong: a bug."""
        if self.kind is CallKind.STATUS:
            return self.status_code is not None and is_retryable(self.status_code)
        return self.kind is not CallKind.RESPONSE


def translate(error: anthropic.APIError | httpx2.TransportError) -> ModelCallError:
    """The SDK's or the transport's error in our terms; its own class stays behind, as the cause."""
    if isinstance(error, anthropic.APITimeoutError | httpx2.TimeoutException):
        return ModelCallError(CallKind.TIMEOUT, str(error))
    if isinstance(error, anthropic.APIConnectionError | httpx2.TransportError):
        return ModelCallError(CallKind.CONNECTION, str(error))
    if isinstance(error, anthropic.APIStatusError):
        status_code = error.status_code
        if status_code < HTTP_ERROR:  # an error event mid-stream: the response itself was a 200
            status_code = _status_of_stream_error(error.body)
        return ModelCallError(CallKind.STATUS, error.message, status_code)
    return ModelCallError(CallKind.RESPONSE, error.message)


def _status_of_stream_error(body: object) -> int:
    """The status an error event of a stream stands for, by its error type. A stream that broke
    after the API took the request broke on the API's side: an unknown type is a 500."""
    error = body.get("error") if isinstance(body, dict) else None
    error_type = error.get("type") if isinstance(error, dict) else None
    return STREAM_ERROR_STATUS.get(str(error_type), INTERNAL_ERROR)


@dataclass(frozen=True)
class Replies[R: Reply, T]:
    first: R
    fixed: R | None = None  # the reply to the fix, when one was asked for and came
    value: T | None = None
    error: str | None = None  # why there is no value: what the check said of the last reply
    fix_error: ModelCallError | None = None  # why no reply to the fix came, if it did not

    @property
    def paid(self) -> tuple[R, ...]:
        return (self.first,) if self.fixed is None else (self.first, self.fixed)

    @property
    def attempts(self) -> int:
        return len(self.paid)

    @property
    def input_tokens(self) -> int:
        return sum(reply.usage.input_tokens for reply in self.paid)

    @property
    def output_tokens(self) -> int:
        return sum(reply.usage.output_tokens for reply in self.paid)


def call_with_one_fix[R: Reply, T](
    create: Callable[[Sequence[MessageParam]], R],
    messages: Sequence[MessageParam],
    check: Callable[[R], tuple[T | None, str | None]],
    fix: Callable[[R, str], Sequence[MessageParam]],
) -> Replies[R, T]:
    first = _send(create, messages)
    value, error = check(first)
    if error is None:
        return Replies(first, value=value)
    if first.stop_reason in NO_FIX_STOP_REASONS:
        return Replies(first, error=error)
    try:
        fixed = _send(create, [*messages, *fix(first, error)])
    except ModelCallError as failed:
        if not failed.transient:
            paid = ModelCallError(failed.kind, str(failed), failed.status_code, paid=(first,))
            raise paid from failed.__cause__
        return Replies(first, error=error, fix_error=failed)
    value, error = check(fixed)
    return Replies(first, fixed, value, error)


def _send[R](create: Callable[[Sequence[MessageParam]], R], messages: Sequence[MessageParam]) -> R:
    try:
        return create(messages)
    except anthropic.APIError as error:
        raise translate(error) from error
