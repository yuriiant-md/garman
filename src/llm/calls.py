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
  it whether the farmer can be told (transient) or it is a bug to raise.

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
from anthropic.types import MessageParam

from src.extraction.retry import is_retryable

NO_FIX_STOP_REASONS = frozenset({"refusal", "max_tokens"})  # asking again meets the same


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


def translate(error: anthropic.APIError) -> ModelCallError:
    """The SDK's error in our terms; the SDK's own class stays behind, as the cause."""
    if isinstance(error, anthropic.APITimeoutError):  # before its parent, APIConnectionError
        return ModelCallError(CallKind.TIMEOUT, str(error))
    if isinstance(error, anthropic.APIConnectionError):
        return ModelCallError(CallKind.CONNECTION, str(error))
    if isinstance(error, anthropic.APIStatusError):
        return ModelCallError(CallKind.STATUS, error.message, error.status_code)
    return ModelCallError(CallKind.RESPONSE, error.message)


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
