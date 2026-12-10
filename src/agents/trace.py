"""The trace of one agent request: every model call, every tool call, what it cost, why it ended.

A launch writes one JSONL file, results/stage3/traces/<start>.jsonl, with one Trace per request,
so a run of the task set is one file and each line can be read on its own. The file is appended
to after each request: if a later request crashes, the traces before it are already on disk.

A request that waits for the farmer's confirmation (a tool with a side effect, graph.py) is one
thread of several lines: one line awaiting_confirmation per question to the farmer, then the line
of its end. Each line holds the whole thread up to its moment, so the last one is the request:
count the steps and the cost of that line only, never the sum of the thread's lines.
"""

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from src.agents.faults import FaultKind
from src.agents.limits import StopReason, Usage
from src.extraction.run import RUN_STAMP_FORMAT

TRACES_DIR = Path("results/stage3/traces")


class ToolCall(BaseModel):
    """One tool call the model asked for, and what came back."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str  # the model's id of the call: ties the result to the request in the messages
    name: str
    tool_version: str | None = None  # of tools/<name>.yaml; None for a tool the agent lacks
    arguments: dict[str, JsonValue]
    result: str | None = None
    error: str | None = None  # timeout, unknown tool, invalid arguments or the tool's exception
    # attempts the call took (faults.py retries a safe tool); 0 when none finished: an unknown
    # tool, or a call abandoned at the turn's timeout
    attempts: int = Field(default=0, ge=0)
    latency_s: float = Field(ge=0)
    # the injection rules the result fired (#53): the model got it opened by a note that it is
    # data (guardrails/injection.py); `result` is what the tool gave, without the note
    injection_signals: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _result_or_error(self) -> "ToolCall":
        if (self.result is None) == (self.error is None):
            raise ValueError("a tool call has exactly one of result and error")
        return self


class TraceStep(BaseModel):
    """One model call and the tool calls it asked for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int = Field(ge=1)
    # the prompt's uncached part since #57 (the whole prompt before): add the cache_* fields
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    latency_s: float = Field(ge=0)  # the model call only; each tool call has its own
    text: str = ""  # what the model wrote in this step, if anything
    tool_calls: tuple[ToolCall, ...] = ()
    # the models.yaml section that made the call: the run's own model or its fallback (#52);
    # None in the traces written before #52, all made by the run's own model
    model: str | None = None
    # why this step went to the fallback: the failure of the model before it (#52); None when
    # the step's model made it at the first try. The failed call's tokens are not in usage.
    fallback_from: str | None = None
    # the prompt cache (#57): input_tokens is only the uncached rest; 0 in older traces
    cache_write_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)


class PendingAction(BaseModel):
    """A call with a side effect the farmer is asked about; it runs only after a yes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str  # the model's id of the call
    tool: str
    tool_version: str
    arguments: dict[str, JsonValue]  # checked: the call would go through as it is


class SummaryCall(BaseModel):
    """The model call that folded the oldest turns of the dialogue into a summary (memory.py).

    Made before the request, outside its limits; the request costs usage plus this.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_version: str  # of prompts/summary_v*.md
    folded_turns: int = Field(ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    latency_s: float = Field(default=0.0, ge=0)
    error: str | None = None  # the summary was not used: the dialogue stayed as it was


class StageTimings(BaseModel):
    """Where one request's time went (#54), in seconds; written by the service, not the CLI.

    The stages overlap: a search runs inside a tool call, so tools_s holds search_s and
    rerank_s, and search_s leaves out the rerank inside it. Parallel tool calls are summed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    search_s: float = Field(ge=0)  # the corpus search, its rerank left out
    rerank_s: float = Field(ge=0)
    model_s: float = Field(ge=0)  # the model calls of this request, the summary's too
    tools_s: float = Field(ge=0)
    guardrails_s: float = Field(ge=0)  # the question's, the tool results', the answer's check


class Trace(BaseModel):
    """One request from the question to the stop, or to a question to the farmer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str  # of this line
    thread_id: str  # of the request: the same on every line of a confirmed request
    started_at: datetime
    model: str  # a section of configs/models.yaml
    prompt_version: str  # of prompts/agent_v*.md, from its header
    question: str
    steps: tuple[TraceStep, ...]
    usage: Usage
    stop_reason: StopReason
    answer: str | None  # on a stop by a limit: what the agent had so far, or None
    error: str | None = None  # what went wrong when stop_reason is error
    faults: tuple[FaultKind, ...] = ()  # injected by FAULTS for this run (faults.py)
    model_faults: tuple[FaultKind, ...] = ()  # by MODEL_FAULTS, one per model of the chain
    awaiting: tuple[PendingAction, ...] = ()  # when stopped for a confirmation: what is asked
    paused_s: float = Field(default=0, ge=0)  # the farmer deciding; not in latency_s nor limits
    latency_s: float = Field(ge=0)  # the whole request so far, the pauses left out
    summary: SummaryCall | None = None  # the dialogue's summary made before this request
    # what the thread had spent when this request took it up again (a yes or a no to
    # `awaiting`); None for a new question, and in the traces written before it was kept
    usage_before: Usage | None = None
    # the id the service gave the HTTP request (#54): its X-Trace-Id and its log lines;
    # None in the CLI's traces and in those written before
    trace_id: str | None = None
    stages: StageTimings | None = None  # the service's timings of the request (#54)

    @property
    def own_steps(self) -> tuple[TraceStep, ...]:
        """The steps this line's request made: a continuation leaves out the thread's before."""
        return self.steps if self.usage_before is None else self.steps[self.usage_before.steps :]

    @property
    def cost_usd(self) -> float:
        """What the thread cost so far: its model calls, and the summary made before it."""
        return self.usage.cost_usd + (self.summary.cost_usd if self.summary else 0.0)

    @property
    def request_cost_usd(self) -> float:
        """What this line's request alone cost: a continuation leaves out what the thread
        spent before it, the summary too, as the request before it has paid that."""
        if self.usage_before is None:
            return self.cost_usd
        return self.usage.cost_usd - self.usage_before.cost_usd

    @model_validator(mode="after")
    def _awaiting_only_when_stopped_for_it(self) -> "Trace":
        if bool(self.awaiting) != (self.stop_reason == StopReason.AWAITING_CONFIRMATION):
            raise ValueError("awaiting is set exactly when the run stopped for a confirmation")
        return self

    @property
    def partial(self) -> bool:
        """True when a limit or an error ended the run before the model's final answer."""
        return self.stop_reason not in (StopReason.ANSWERED, StopReason.AWAITING_CONFIRMATION)


def trace_path(started: datetime, traces_dir: Path = TRACES_DIR) -> Path:
    """The file of one launch, named after its start like the runs of stages 1 and 2."""
    return traces_dir / f"{started.strftime(RUN_STAMP_FORMAT)}.jsonl"


def append_trace(trace: Trace, path: Path) -> None:
    """Add one line to the launch's file, creating the file and its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{trace.model_dump_json()}\n")
