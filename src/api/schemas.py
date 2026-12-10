"""What the service takes and gives: Pydantic models, so a bad request is a 422, never a 500.

The farmer is never named in a request: the API key names them (keys.py, #50), so no one can
ask as another farmer. A question has a length cap: the model is paid by the token, and a page of
text is not a question.

The answers carry the farmer's text (the farmer's own details back in place of their tags,
conversation.farmer_text) and what the run cost; the trace with every step stays on the server.
"""

from datetime import datetime
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from src.agents.limits import StopReason
from src.agents.trace import PendingAction, Trace
from src.api.jobs import Job, JobStage, JobStatus

MAX_QUESTION_CHARS = 2000
THREAD_ID_PATTERN = r"[0-9a-f]{32}"  # graph.Agent.run: uuid4().hex

Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]


class AskRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    question: Question


class ConfirmRequest(BaseModel):
    """The farmer's yes or no to the actions an answer awaits; only a true bool is an answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    thread_id: Annotated[str, StringConstraints(pattern=rf"^{THREAD_ID_PATTERN}$")]
    approved: StrictBool


class AskResponse(BaseModel):
    """One request's end: an answer, a partial answer, or the actions awaiting the farmer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    thread_id: str  # for /confirm when `awaiting` is not empty
    stop_reason: StopReason
    answer: str | None  # None while the request awaits the farmer
    awaiting: tuple[PendingAction, ...]
    steps: int = Field(ge=0)
    # the thread's model calls so far: after /confirm it holds the question's part too, so the
    # costs of /ask and /confirm are not added up (the key is charged each part once)
    cost_usd: float = Field(ge=0)
    latency_s: float = Field(ge=0)
    cached: bool = False  # from the answer cache (cache.py): no model call, nothing paid
    # the model's answer failed the check of code (guardrails/output.py) and `answer` is the
    # notice in its place: a stream's client replaces the tokens it has shown (#53)
    withdrawn: bool = False
    # the request's id in X-Trace-Id, the trace line and the log (#54): what to quote in a
    # complaint; None only outside the service's middleware
    trace_id: str | None = None

    @classmethod
    def of(
        cls,
        trace: Trace,
        answer: str | None,
        *,
        withdrawn: bool = False,
        trace_id: str | None = None,
    ) -> Self:
        return cls(
            trace_id=trace_id,
            request_id=trace.request_id,
            thread_id=trace.thread_id,
            stop_reason=trace.stop_reason,
            answer=answer,
            awaiting=trace.awaiting,
            steps=trace.usage.steps,
            cost_usd=trace.usage.cost_usd,
            latency_s=trace.latency_s,
            withdrawn=withdrawn,
        )


class JobOut(BaseModel):
    """A contract upload's job as the farmer polls it (#55): the 202 of POST /contracts and
    GET /jobs/{id}. Whose job it is stays on the server: the key names the farmer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str
    contract_id: str
    status: JobStatus
    stage: JobStage  # the progress: received → reading → filed
    pages: int | None  # with text, once the PDF is read
    clauses: int | None  # numbered, that an answer can cite
    message: str | None  # why it failed or was lost, for the farmer
    updated_at: datetime

    @classmethod
    def of(cls, job: Job) -> Self:
        return cls.model_validate(job.model_dump(exclude={"farmer", "created_at"}))


class ContractOut(BaseModel):
    """One contract on the farmer's shelf (#67): what the page lists beside the chat."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    clauses: int  # numbered, that an answer can cite
    note: str | None  # why a contract has no clauses: a scan, a broken file


class ContractsOut(BaseModel):
    """GET /contracts: the key's farmer's own contracts, by id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    farmer: str  # the key's own farmer: the page names whose shelf it shows
    contracts: tuple[ContractOut, ...]


class TokenOut(BaseModel):
    """A `token` event: the text as the farmer reads it, of the model call `step`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int = Field(ge=1)
    text: str


class ErrorOut(BaseModel):
    """An `error` event, or the body of a 500: what the farmer may read. The details go to the
    log only: an exception's text may quote a key, a path or a contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message: str = "Сервіс не зміг відповісти. Спробуйте ще раз за хвилину."
    # in a stream, whose 200 is already sent: what a 503's Retry-After would say (#52)
    retry_after_s: int | None = None
