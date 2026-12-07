"""Where one request's time goes (#54): search, rerank, model, tools, guardrails.

The model and the tools are timed by the agent already: each step and each tool call of the
trace has its latency_s. The rest is timed here, on a clock of the request: the search and the
rerank inside the corpus tool, the guardrails in the graph and in the API. No argument carries the
clock down there: a ContextVar does, set by the service for each HTTP request (request_scope).

asyncio copies the context into each task and asyncio.to_thread into its worker thread, so code
deep in a tool sees the scope of its request. A copy of the context holds the same scope object:
the clock is that one object, added to under a lock, as tools may run in threads at once. A
ContextVar.set inside a thread would be lost on its return; adding to the shared clock is not.

Outside a request (the CLI, the evals) there is no scope and `timed` measures nothing.
"""

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from src.agents.trace import StageTimings, Trace
from src.rag.context import Search
from src.rag.search import DEFAULT_K, Hit, Reranker, SearchFilter, SearchMode

# the stages timed here; the model and the tools are read from the trace
ClockedStage = Literal["search", "rerank", "guardrails"]


class StageClock:
    """The seconds each stage of one request took, summed over its runs; safe across threads.

    Mutable on purpose: it is the one object every task and thread of the request adds to.
    """

    def __init__(self, now: Callable[[], float] = time.perf_counter) -> None:
        self.now = now
        self._lock = threading.Lock()
        self._seconds: dict[ClockedStage, float] = {}

    def add(self, stage: ClockedStage, seconds: float) -> None:
        with self._lock:
            self._seconds[stage] = self._seconds.get(stage, 0.0) + seconds

    def seconds(self, stage: ClockedStage) -> float:
        with self._lock:
            return self._seconds.get(stage, 0.0)


@dataclass(frozen=True)
class RequestScope:
    """What the code of one HTTP request shares: its id in the trace and the logs, its clock."""

    trace_id: str
    clock: StageClock = field(default_factory=StageClock)


_scope: ContextVar[RequestScope | None] = ContextVar("garman_request_scope", default=None)


def current_scope() -> RequestScope | None:
    """The scope of the request this code runs for; None outside one."""
    return _scope.get()


@contextmanager
def request_scope(trace_id: str, clock: StageClock | None = None) -> Iterator[RequestScope]:
    """The scope of one request for the code inside, and for the tasks and threads it starts."""
    scope = RequestScope(trace_id, clock if clock is not None else StageClock())
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


@contextmanager
def timed(stage: ClockedStage) -> Iterator[None]:
    """Add the time of the block to `stage` of the current request; outside one, nothing."""
    scope = _scope.get()
    if scope is None:
        yield
        return
    clock = scope.clock
    started = clock.now()
    try:
        yield
    finally:
        clock.add(stage, clock.now() - started)


@dataclass(frozen=True)
class TimedSearch:
    """A Search whose calls are timed as `search`; a TimedReranker inside it times its part."""

    inner: Search

    def search(
        self,
        query: str,
        mode: SearchMode = SearchMode.HYBRID,
        k: int = DEFAULT_K,
        search_filter: SearchFilter | None = None,
    ) -> tuple[Hit, ...]:
        with timed("search"):
            return self.inner.search(query, mode, k, search_filter)


@dataclass(frozen=True)
class TimedReranker:
    """A Reranker whose calls are timed as `rerank`."""

    inner: Reranker

    def rerank(self, query: str, texts: Sequence[str]) -> tuple[float, ...]:
        with timed("rerank"):
            return self.inner.rerank(query, texts)


def stage_timings(trace: Trace, clock: StageClock) -> StageTimings:
    """The request's stages: the model and the tools from its own steps, the rest from `clock`.

    A continuation (/confirm) counts only the steps it made, and not the summary: the request
    that asked made those."""
    steps = trace.own_steps
    summary_s = trace.summary.latency_s if trace.summary and trace.usage_before is None else 0.0
    search_s, rerank_s = clock.seconds("search"), clock.seconds("rerank")
    return StageTimings(
        search_s=max(0.0, search_s - rerank_s),  # the rerank runs inside the search
        rerank_s=rerank_s,
        model_s=sum(step.latency_s for step in steps) + summary_s,
        tools_s=sum(call.latency_s for step in steps for call in step.tool_calls),
        guardrails_s=clock.seconds("guardrails"),
    )
