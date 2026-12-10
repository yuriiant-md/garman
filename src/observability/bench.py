"""The benchmark of the service (#56): what the farmer waits for and what a request costs.

scripts/bench.py asks the live service the questions of configs/bench_questions.yaml over
/ask/stream, as the farmer would, and times each event as it comes (a Mark). This module turns
those marks and the service's trace lines into numbers:
- TTFT: the first token of the answer, that is of the model call that asked for no tool. The
  steps before it ("Шукаю в договорі…") are timed apart as the first text the farmer sees;
- end to end: from sending the question to the `done` event;
- the stages (#54): the trace line the service wrote for the request, found by its trace id;
  `other` is what they leave of end to end: the service, the graph, the HTTP and the stream;
- cost: the trace's request_cost_usd, scaled to 1000 requests. Embeddings (bge-m3) and the
  rerank run locally: $0. The stage 2 judge is an offline eval, never part of a request;
- the prompt cache (#57): the share of the prompt tokens read from it and written to it.

The first request to a fresh service is cold (run 0): it loads what the warm ones find loaded,
so it is shown apart and kept out of the percentiles. Only answered warm requests are in them; a
failed one is listed by its outcome.
"""

import json
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.agents.limits import CACHE_READ_PRICE_FACTOR, CACHE_WRITE_PRICE_FACTOR, StopReason
from src.agents.tasks import TASKS_PATH, TaskSet, load_tasks
from src.agents.trace import StageTimings, Trace
from src.extraction.metrics import percentile

logger = logging.getLogger(__name__)

BENCH_PATH = Path("configs/bench_questions.yaml")
MIN_QUESTIONS = 20  # of the course: at least 20 different requests
PERCENTILES = (50, 95, 99)
COST_BATCH = 1000  # requests the cost is given for
COLD_RUN = 0  # the run number of the first request to a fresh service

# the rows of the table, in its order, with their names; the stages split end to end
ROWS = {
    "first_text": "first text (any step)",
    "ttft": "TTFT (the answer)",
    "e2e": "e2e",
    "model": "model calls",
    "tools": "tools (search and rerank in them)",
    "search": "search",
    "rerank": "rerank",
    "guardrails": "guardrails",
    "other": "other (service, graph, HTTP)",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- the question set


class BenchQuestion(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    question: str = Field(min_length=1)


class _BenchFile(_Frozen):
    farmer: str
    cold: str  # the id of the question asked first, to the fresh service
    from_tasks: tuple[str, ...] = ()  # questions of configs/agent_tasks.yaml, by task id
    questions: tuple[BenchQuestion, ...] = ()


class BenchSet(_Frozen):
    farmer: str
    cold: BenchQuestion
    questions: tuple[BenchQuestion, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> BenchSet:
        ids = [question.id for question in self.questions]
        repeated = sorted({question_id for question_id in ids if ids.count(question_id) > 1})
        if repeated:
            raise ValueError(f"repeated question ids: {', '.join(repeated)}")
        return self


def load_bench_set(
    path: Path = BENCH_PATH, tasks: TaskSet | None = None, min_questions: int = MIN_QUESTIONS
) -> BenchSet:
    """The questions of the bench: the tasks' it names first, then its own. A task of another
    farmer, an unknown id or a set under `min_questions` is a ValueError."""
    task_set = tasks if tasks is not None else load_tasks(TASKS_PATH)
    try:
        spec = _BenchFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError as error:
        raise ValueError(f"{path}: {error}") from None
    by_id = {task.id: task for task in task_set.tasks}
    unknown = [task_id for task_id in spec.from_tasks if task_id not in by_id]
    if unknown:
        raise ValueError(f"{path}: no such task: {', '.join(unknown)}")
    foreign = [task_id for task_id in spec.from_tasks if by_id[task_id].farmer != spec.farmer]
    if foreign:
        raise ValueError(f"{path}: not tasks of {spec.farmer}: {', '.join(foreign)}")
    taken = tuple(BenchQuestion(id=i, question=by_id[i].question) for i in spec.from_tasks)
    questions = taken + spec.questions
    if len(questions) < min_questions:
        raise ValueError(f"{path}: {len(questions)} questions, at least {min_questions} needed")
    cold = next((question for question in questions if question.id == spec.cold), None)
    if cold is None:
        raise ValueError(f"{path}: the cold question {spec.cold} is not in the set")
    try:
        return BenchSet(farmer=spec.farmer, cold=cold, questions=questions)
    except ValidationError as error:
        raise ValueError(f"{path}: {error}") from None


# --- the stream, as the client saw it


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: str


def parse_sse(lines: Iterable[str]) -> Iterator[SseEvent]:
    """Server-Sent Events from the lines of a stream, each yielded at its blank line, so the
    caller times it as it comes. Comments (": ping") and other fields are skipped."""
    event, data = "message", list[str]()
    for line in lines:
        if not line:
            if data:
                yield SseEvent(event, "\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data = [*data, line.removeprefix("data:").removeprefix(" ")]


@dataclass(frozen=True)
class Mark:
    """One event of a stream, `at_s` seconds after the question was sent."""

    at_s: float
    event: str
    data: Mapping[str, Any]


type Outcome = Literal["done", "error", "cut"]


@dataclass(frozen=True)
class StreamTiming:
    first_text_s: float | None  # the first token of any step
    ttft_s: float | None  # the first token of the answer; None when no step answered
    e2e_s: float  # to `done` or `error`; to the last byte for a stream cut short
    outcome: Outcome
    trace_id: str | None
    cached: bool


def stream_timing(marks: Sequence[Mark], end_s: float) -> StreamTiming:
    """The times of one streamed request. A `fallback` drops the first token its step had: the
    fallback model writes the step again, and the answer starts with its text. The first text
    stays: the farmer saw it, even if it was dropped after."""
    first_text: float | None = None
    first_token: dict[int, float] = {}
    answer_step: int | None = None
    for mark in marks:
        step = int(mark.data.get("step", 0))
        if mark.event == "token":
            first_text = mark.at_s if first_text is None else first_text
            first_token.setdefault(step, mark.at_s)
        elif mark.event == "fallback":
            first_token.pop(step, None)
        elif mark.event == "step" and not mark.data.get("tools"):
            answer_step = step
        elif mark.event in ("done", "error"):
            return StreamTiming(
                first_text_s=first_text,
                ttft_s=first_token.get(answer_step) if answer_step is not None else None,
                e2e_s=mark.at_s,
                outcome="done" if mark.event == "done" else "error",
                trace_id=mark.data.get("trace_id"),
                cached=bool(mark.data.get("cached", False)),
            )
    ttft = first_token.get(answer_step) if answer_step is not None else None
    return StreamTiming(first_text, ttft, end_s, "cut", None, False)


# --- the request, joined with its trace


class BenchRecord(_Frozen):
    """One request of the bench: its stream's times and its trace line's stages and cost.
    No question or answer text: the question is named by its id."""

    run: int = Field(ge=0)  # 0: the cold request
    question_id: str
    outcome: str  # done, error, cut, or http_<status> when no stream began
    first_text_s: float | None = None
    ttft_s: float | None = None
    e2e_s: float = Field(ge=0)
    trace_id: str | None = None
    stop_reason: StopReason | None = None
    model_steps: int | None = None
    fallback_steps: int | None = None  # steps the fallback model made (#52)
    cost_usd: float | None = None
    stages: StageTimings | None = None
    cached: bool = False  # from the answer cache: no model call, no trace line
    # the prompt tokens of the request's own steps (#57): the uncached rest, written, read
    input_tokens: int | None = None
    cache_write_tokens: int | None = None
    cache_read_tokens: int | None = None

    @property
    def other_s(self) -> float | None:
        """End to end less the model, the tools and the guardrails; never below zero, as
        parallel tool calls are summed."""
        if self.stages is None:
            return None
        spent = self.stages.model_s + self.stages.tools_s + self.stages.guardrails_s
        return max(0.0, self.e2e_s - spent)

    @property
    def answered_warm(self) -> bool:
        """A warm sample: the model answered, fresh, and its trace line was found. A run a limit
        stopped also ends with `done`, but its partial answer is no answer."""
        fresh = self.run != COLD_RUN and not self.cached
        return fresh and self.outcome == "done" and self.stop_reason is StopReason.ANSWERED


def traces_by_id(folder: Path, trace_ids: set[str], since: float = 0.0) -> dict[str, Trace]:
    """The service's trace lines (data/traces/*.jsonl) of the given trace ids, in the files
    written to from `since` (a timestamp) on. A line that is no trace (cut short by a crash,
    of an older schema) is skipped with a warning: the bench's own lines are still found."""
    found: dict[str, Trace] = {}
    for path in sorted(folder.glob("*.jsonl")):
        if path.stat().st_mtime < since:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                trace_id = json.loads(line).get("trace_id")
                if trace_id in trace_ids:
                    found = {**found, trace_id: Trace.model_validate_json(line)}
            except ValueError, AttributeError:  # JSON, pydantic's ValidationError, no object
                logger.warning("%s:%d is not a trace line, skipped", path, number)
    return found


def record_of(run: int, question_id: str, timing: StreamTiming, trace: Trace | None) -> BenchRecord:
    record = BenchRecord(
        run=run,
        question_id=question_id,
        outcome=timing.outcome,
        first_text_s=timing.first_text_s,
        ttft_s=timing.ttft_s,
        e2e_s=timing.e2e_s,
        trace_id=timing.trace_id,
        cached=timing.cached,
    )
    if trace is None:
        return record
    steps = trace.own_steps
    return record.model_copy(
        update={
            "stop_reason": trace.stop_reason,
            "model_steps": len(steps),
            "fallback_steps": sum(step.fallback_from is not None for step in steps),
            "cost_usd": trace.request_cost_usd,
            "stages": trace.stages,
            "input_tokens": sum(step.input_tokens for step in steps),
            "cache_write_tokens": sum(step.cache_write_tokens for step in steps),
            "cache_read_tokens": sum(step.cache_read_tokens for step in steps),
        }
    )


# --- the numbers


@dataclass(frozen=True)
class Spread:
    n: int
    p50: float
    p95: float
    p99: float


def spread(values: Iterable[float]) -> Spread | None:
    ordered = sorted(values)
    if not ordered:
        return None
    p50, p95, p99 = (percentile(ordered, pct) for pct in PERCENTILES)
    return Spread(len(ordered), p50, p95, p99)


def _row_value(record: BenchRecord, row: str) -> float | None:
    match row:
        case "first_text":
            return record.first_text_s
        case "ttft":
            return record.ttft_s
        case "e2e":
            return record.e2e_s
        case "other":
            return record.other_s
        case _:
            stages = record.stages
            return float(getattr(stages, f"{row}_s")) if stages is not None else None


def stage_spreads(records: Sequence[BenchRecord]) -> dict[str, Spread | None]:
    """p50/p95/p99 of each row over the answered warm requests."""
    warm = [record for record in records if record.answered_warm]
    spreads: dict[str, Spread | None] = {}
    for row in ROWS:
        values = (_row_value(record, row) for record in warm)
        spreads = {**spreads, row: spread(v for v in values if v is not None)}
    return spreads


@dataclass(frozen=True)
class CostSummary:
    requests: int  # answered warm requests with a trace
    mean_usd: float
    p95_usd: float
    per_1000_usd: float
    total_usd: float  # what the whole bench spent, the cold request and failures too


def cost_summary(records: Sequence[BenchRecord]) -> CostSummary | None:
    costs = [r.cost_usd for r in records if r.answered_warm and r.cost_usd is not None]
    if not costs:
        return None
    mean = sum(costs) / len(costs)
    total = sum(record.cost_usd or 0.0 for record in records)
    return CostSummary(len(costs), mean, percentile(costs, 95), mean * COST_BATCH, total)


@dataclass(frozen=True)
class CacheShares:
    """Of all prompt tokens of the answered warm requests: the shares read and written (#57)."""

    read: float
    written: float


def cache_shares(records: Sequence[BenchRecord]) -> CacheShares | None:
    """None when no answered warm request counted its prompt tokens."""
    warm = [record for record in records if record.answered_warm]
    read = sum(record.cache_read_tokens or 0 for record in warm)
    written = sum(record.cache_write_tokens or 0 for record in warm)
    prompt = read + written + sum(record.input_tokens or 0 for record in warm)
    if prompt == 0:
        return None
    return CacheShares(read=read / prompt, written=written / prompt)


# --- the table


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def bench_markdown(records: Sequence[BenchRecord], runs: int, prices: tuple[float, float]) -> str:
    """The bench's table: the warm spreads, the cold request, the cost, what failed."""
    warm = [record for record in records if record.run != COLD_RUN]
    cold = [record for record in records if record.run == COLD_RUN]
    answered = sum(record.answered_warm for record in warm)
    lines = [
        f"Warm requests: {answered} answered of {len(warm)}, runs: {runs}.",
        "",
        *_spread_lines(stage_spreads(records)),
        "",
        *_cold_lines(cold),
        "",
        *_cost_lines(cost_summary(records), prices),
        _cache_line(cache_shares(records)),
        "",
        _fallback_line(warm),
        _not_answered_line(warm),
    ]
    return "\n".join(lines) + "\n"


def _spread_lines(spreads: Mapping[str, Spread | None]) -> list[str]:
    lines = ["| Stage, s | n | p50 | p95 | p99 |", "| --- | --- | --- | --- | --- |"]
    for row, found in spreads.items():
        if found is None:
            cells = ["0", "—", "—", "—"]
        else:
            cells = [str(found.n), *(_seconds(p) for p in (found.p50, found.p95, found.p99))]
        lines = [*lines, f"| {ROWS[row]} | {' | '.join(cells)} |"]
    return lines


def _cold_lines(cold: Sequence[BenchRecord]) -> list[str]:
    lines = [
        "Cold request (the first to a fresh service, not in the percentiles):",
        "",
        "| Question | Outcome | TTFT, s | e2e, s | model, s | tools, s | rerank, s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in cold:
        stages = record.stages
        cells = [
            record.question_id,
            record.outcome,
            _seconds(record.ttft_s),
            f"{record.e2e_s:.1f}",
            _seconds(stages.model_s if stages else None),
            _seconds(stages.tools_s if stages else None),
            _seconds(stages.rerank_s if stages else None),
        ]
        lines = [*lines, f"| {' | '.join(cells)} |"]
    return lines


def _cost_lines(cost: CostSummary | None, prices: tuple[float, float]) -> list[str]:
    price_in, price_out = prices
    head = (
        f"Cost (main model ${price_in:g} / ${price_out:g} per 1M input / output tokens; "
        "embeddings and rerank local, $0; no judge call in a request):"
    )
    if cost is None:
        return [head, "", "- no answered request with a trace"]
    return [
        head,
        "",
        f"- per request: mean ${cost.mean_usd:.4f}, p95 ${cost.p95_usd:.4f} (n={cost.requests})",
        f"- 1000 requests: ${cost.per_1000_usd:.2f}",
        f"- the bench spent ${cost.total_usd:.4f}",
    ]


def _cache_line(shares: CacheShares | None) -> str:
    """How much of the prompt the cache served: the lever of #57."""
    if shares is None:
        return "- prompt cache: no prompt tokens counted"
    return (
        f"- prompt tokens read from the prompt cache: {shares.read:.0%}, "
        f"written to it: {shares.written:.0%} (a read costs {CACHE_READ_PRICE_FACTOR:g} of "
        f"the input price, a write {CACHE_WRITE_PRICE_FACTOR:g})"
    )


def _fallback_line(warm: Sequence[BenchRecord]) -> str:
    """Requests a step of which the fallback model made (#52): priced at its own rates."""
    count = sum(bool(record.fallback_steps) for record in warm)
    return f"Fallback model used: {count} request{'' if count == 1 else 's'}."


def _why_not(record: BenchRecord) -> str:
    if record.cached:
        return "cached"
    if record.outcome != "done":
        return record.outcome
    return str(record.stop_reason) if record.stop_reason else "no trace line"


def _not_answered_line(warm: Sequence[BenchRecord]) -> str:
    missed = [record for record in warm if not record.answered_warm]
    if not missed:
        return "Not answered: none."
    listed = ", ".join(f"{r.question_id} (run {r.run}: {_why_not(r)})" for r in missed)
    return f"Not answered (out of the percentiles): {listed}."
