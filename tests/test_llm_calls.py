from collections.abc import Sequence
from dataclasses import dataclass, field

import anthropic
import httpx2
import pytest
from anthropic.types import MessageParam

from src.llm.calls import (
    CallKind,
    ModelCallError,
    Replies,
    call_with_one_fix,
    translate,
)
from tests.test_anthropic_extractor import REQUEST, status_error

QUESTION: list[MessageParam] = [{"role": "user", "content": "Перепиши сторінку."}]
LOST = "the clause numbers are lost"


@dataclass(frozen=True)
class FakeUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class FakeReply:
    text: str
    stop_reason: str = "end_turn"
    usage: FakeUsage = field(default_factory=lambda: FakeUsage(1000, 200))


@dataclass
class FakeCreate:
    """Serves its outcomes in order: a reply, or an error to raise."""

    outcomes: list[FakeReply | Exception]
    sent: list[list[MessageParam]] = field(default_factory=list)

    def __call__(self, messages: Sequence[MessageParam]) -> FakeReply:
        self.sent.append(list(messages))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def check(reply: FakeReply) -> tuple[str | None, str | None]:
    """A page must keep its clause numbers: the value, or the error to send back."""
    if "1.1" in reply.text:
        return reply.text, None
    return None, LOST


def fix(reply: FakeReply, error: str) -> list[MessageParam]:
    return [
        {"role": "assistant", "content": reply.text},
        {"role": "user", "content": f"Виправ: {error}"},
    ]


def run(*outcomes: FakeReply | Exception) -> tuple[Replies[FakeReply, str], FakeCreate]:
    create = FakeCreate(list(outcomes))
    return call_with_one_fix(create, QUESTION, check, fix), create


def test_a_valid_first_reply_is_the_value_with_no_fix() -> None:
    replies, create = run(FakeReply("1.1. Ціна 9 400 грн."))

    assert (replies.value, replies.error, replies.attempts) == ("1.1. Ціна 9 400 грн.", None, 1)
    assert (replies.input_tokens, replies.output_tokens) == (1000, 200)
    assert len(create.sent) == 1


def test_an_invalid_reply_is_sent_back_once_with_the_error() -> None:
    replies, create = run(FakeReply("Ціна 9 400 грн."), FakeReply("1.1. Ціна 9 400 грн."))

    assert (replies.value, replies.error, replies.attempts) == ("1.1. Ціна 9 400 грн.", None, 2)
    assert (replies.input_tokens, replies.output_tokens) == (2000, 400)  # both are paid
    assert create.sent[1] == [*QUESTION, *fix(FakeReply("Ціна 9 400 грн."), LOST)]


def test_a_reply_still_invalid_after_the_fix_has_no_value_and_says_why() -> None:
    replies, create = run(FakeReply("Ціна."), FakeReply("Знову ціна."))

    assert (replies.value, replies.error, replies.attempts) == (None, LOST, 2)
    assert len(create.sent) == 2  # one fix, never a third call


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_a_cut_off_or_refused_reply_is_not_sent_back(stop_reason: str) -> None:
    replies, create = run(FakeReply("Ціна.", stop_reason=stop_reason))

    assert (replies.value, replies.error, replies.attempts) == (None, LOST, 1)
    assert len(create.sent) == 1  # asking again meets the same limit


def test_a_failed_first_call_raises_our_error_with_the_sdks_as_its_cause() -> None:
    timeout = anthropic.APITimeoutError(request=REQUEST)

    with pytest.raises(ModelCallError) as failed:
        run(timeout)

    assert (failed.value.kind, failed.value.transient, failed.value.paid) == (
        CallKind.TIMEOUT,
        True,
        (),
    )
    assert failed.value.__cause__ is timeout  # for the log; callers catch ModelCallError only


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (anthropic.APITimeoutError(request=REQUEST), CallKind.TIMEOUT),
        (anthropic.APIConnectionError(request=REQUEST), CallKind.CONNECTION),
        (status_error(anthropic.RateLimitError, 429), CallKind.STATUS),
        (status_error(anthropic.InternalServerError, 529), CallKind.STATUS),
    ],
)
def test_a_failed_fix_keeps_the_first_paid_reply_and_its_tokens(
    error: Exception, kind: CallKind
) -> None:
    """G-005: the fix request failing used to lose the first answer and report 0 tokens."""
    replies, _ = run(FakeReply("Ціна."), error)

    assert replies.first == FakeReply("Ціна.")
    assert (replies.fixed, replies.value, replies.attempts) == (None, None, 1)
    assert (replies.input_tokens, replies.output_tokens) == (1000, 200)
    assert replies.error == LOST  # what the check said stays
    assert replies.fix_error is not None
    assert (replies.fix_error.kind, replies.fix_error.transient) == (kind, True)


def test_a_fix_request_the_api_refuses_as_wrong_is_raised_with_the_paid_reply() -> None:
    """A 400 on the fix means the fix turns are wrong: a bug to see, yet the first reply was
    paid for, so it travels with the error and its tokens can be counted."""
    refused = status_error(anthropic.BadRequestError, 400)

    with pytest.raises(ModelCallError) as failed:
        run(FakeReply("Ціна."), refused)

    assert (failed.value.kind, failed.value.status_code) == (CallKind.STATUS, 400)
    assert not failed.value.transient
    assert failed.value.paid == (FakeReply("Ціна."),)
    assert failed.value.__cause__ is refused


def test_a_fix_reply_cut_off_is_the_last_one() -> None:
    replies, create = run(FakeReply("Ціна."), FakeReply("Ціна…", stop_reason="max_tokens"))

    assert (replies.value, replies.error, replies.attempts) == (None, LOST, 2)
    assert len(create.sent) == 2


def test_an_error_not_of_the_sdk_passes_through_as_it_is() -> None:
    with pytest.raises(ValueError, match="a bug in create"):
        run(ValueError("a bug in create"))


@pytest.mark.parametrize(
    ("error", "kind", "transient"),
    [
        (anthropic.APITimeoutError(request=REQUEST), CallKind.TIMEOUT, True),
        (anthropic.APIConnectionError(request=REQUEST), CallKind.CONNECTION, True),
        (status_error(anthropic.RateLimitError, 429), CallKind.STATUS, True),
        (status_error(anthropic.InternalServerError, 529), CallKind.STATUS, True),
        (status_error(anthropic.AuthenticationError, 401), CallKind.STATUS, False),
        (status_error(anthropic.BadRequestError, 400), CallKind.STATUS, False),
        (
            anthropic.APIResponseValidationError(
                response=httpx2.Response(200, request=REQUEST), body=None
            ),
            CallKind.RESPONSE,
            False,
        ),
        # a stream's body broken mid-read: the transport's error, which the SDK does not wrap (#77)
        (httpx2.ReadTimeout("read timed out", request=REQUEST), CallKind.TIMEOUT, True),
        (httpx2.RemoteProtocolError("peer closed", request=REQUEST), CallKind.CONNECTION, True),
    ],
)
def test_an_sdk_error_becomes_ours_with_its_kind_and_whether_to_tell_the_farmer(
    error: anthropic.APIError | httpx2.TransportError, kind: CallKind, transient: bool
) -> None:
    ours = translate(error)

    assert (ours.kind, ours.transient) == (kind, transient)
    assert type(ours) is ModelCallError


def mid_stream_error(body: object) -> anthropic.APIStatusError:
    """An error event of a stream: the SDK builds it on the response, whose status is 200."""
    return anthropic.APIStatusError(
        f"{body}", response=httpx2.Response(200, request=REQUEST), body=body
    )


@pytest.mark.parametrize(
    ("error_type", "status_code", "transient"),
    [
        ("overloaded_error", 529, True),
        ("api_error", 500, True),
        ("rate_limit_error", 429, True),
        ("timeout_error", 504, True),
        ("invalid_request_error", 400, False),
        ("some_new_error", 500, True),  # the request was taken: what breaks after is the API's
    ],
)
def test_an_error_mid_stream_gets_the_status_its_type_names(
    error_type: str, status_code: int, transient: bool
) -> None:
    body = {"type": "error", "error": {"type": error_type, "message": "…"}}

    ours = translate(mid_stream_error(body))

    assert (ours.kind, ours.status_code, ours.transient) == (CallKind.STATUS, status_code, transient)


@pytest.mark.parametrize(
    "body",
    ["not json", None, {"type": "error"}, {"error": "overloaded"}, {"error": {"message": "…"}}],
    ids=["text", "none", "no error", "error not an object", "error without a type"],
)
def test_an_error_mid_stream_of_any_other_shape_is_the_apis(body: object) -> None:
    ours = translate(mid_stream_error(body))

    assert (ours.status_code, ours.transient) == (500, True)
