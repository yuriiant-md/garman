"""The agent: a LangGraph loop of model calls and tool calls under limits.

    START → check ──(a limit reached)──────────────────→ finish → END
              ↑   └→ model ──(answer, refusal, error)──→ finish
              │            └→ confirm → tools ──┐
              └─────────────────────────────────┘

A tool with a side effect (save_reminder) runs only after the farmer's yes. `confirm` checks each
such call first (Tool.check_arguments): a call that would fail goes back to the model with the
reason, and the farmer is never asked about it. The rest are put to the farmer together through
LangGraph's interrupt(): run() returns a trace awaiting_confirmation with what is asked, and the
run goes on only when the bot calls resume(thread_id, approved=...) with the farmer's own answer.
No tool or text of the model can give that answer. A no goes back to the model as DECLINED, and
the call never runs; `tools` runs a call with a side effect only if its id was approved.
The run waits in a checkpoint (in memory: a restart forgets the question), and the farmer's time
to decide counts neither against request_timeout_s nor in the latency. LangGraph runs `confirm`
again from its start on resume, so before interrupt() it only checks and changes nothing.

Memory comes from outside the graph (conversation.py): the dialogue so far (its summary, then
its last turns) goes before the question, the farmer's profile after the system prompt. The
state keeps the system prompt so built, so a resume reads what the run read, even if the profile
changed in between. The graph itself remembers nothing from one request to the next.

`check` runs before every model call and stops the run on the first limit reached (limits.py).
The step limit is our own, not LangGraph's recursion_limit: that one raises and loses the state,
while a stop here keeps it and turns it into a partial answer. recursion_limit stays as a guard
against a bug in this graph only.

A tool's failure (invalid arguments, timeout, unknown tool, exception, no text, an answer off its
schema) goes back to the model as an error result and the run goes on: the model may fix the
call or try another way. Every call goes through faults.run_guarded, which injects the faults of
FAULTS, retries a tool without a side effect on a transient error, and checks the answer by the
tool's output schema; the trace keeps the attempts of each call. A tool's error is cut to
MAX_ERROR_CHARS: a stack of text must not fill the model's context.
A model that is down (#52): an API error left after the SDK's retries (timeout, 429, 5xx, a lost
connection) hands the step to the next model of the chain, the fallback (`fallbacks`), which
makes the same step again, at its own prices and under its own cost limit. The run stays on the
fallback to its end: the main model would need its own thinking back in the dialogue, which the
fallback does not write; the fallback reads the dialogue without the main model's thinking
(model.without_thinking). The trace names the model of each step, and on the step that fell back
why (`fallback_from`). A fallback that refuses the request (404, 400) is down too: the farmer's
request is not a bug there, the main model took it. No fallback is called once the request is
past request_timeout_s, as a main model that timed out on every retry leaves it. Every model of
the chain down ends the run as `unavailable`, with what the tools found so far; MODEL_FAULTS
(faults.py) takes models down on demand, without calling them.
Any other failure of the model ends the run as `error`, with no fallback: a malformed reply, or
any stop but end_turn and tool_use (refusal, max_tokens, a full context window, ...), which
another model is no cure for. An API error that means the request itself is wrong (bad key, bad
request) is raised, as in stages 1 and 2.

The agent is async: the service runs every request on one event loop, so the graph runs with
ainvoke, the model call is awaited, and nothing in a node may block. The tool calls of one turn
run as tasks side by side and share one wait of tool_timeout_s, retries included: no retry pause
is started past it. A call over the timeout is cancelled. An MCP call stops there; a local tool
runs in a worker thread (tools.py), which Python cannot kill, so its attempt finishes in the
background. That is safe for read-only tools; a tool with a side effect has an idempotency key,
so the model asking again finds the first write (reminders.py). A thread that never finishes
also keeps the process from exiting, since Python joins worker threads at exit: real tools must
have their own timeouts (HTTP, Qdrant) shorter than tool_timeout_s.

A run may be watched (#49): run() and resume() given `on_event` tell the model's text as it comes
and each step as it ends (events.py). The sink reaches the nodes as the invocation's context
(RunContext, LangGraph's context_schema), not the state: it is one request's, and a checkpoint
never keeps it. Without a sink the model call is not streamed, and the run is as before.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

from anthropic.types import MessageParam
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import JsonValue

from src.agents.events import EventSink, FallbackEvent, StepEvent, TokenEvent
from src.agents.faults import (
    NO_FAULTS,
    FaultPlan,
    Outcome,
    RetryPolicy,
    Sleep,
    ToolUnavailable,
    injected_model_error,
    run_guarded,
)
from src.agents.limits import Limits, StopReason, Usage, Waiting, stop_reason
from src.agents.model import (
    ChatModel,
    MalformedReply,
    ModelChoice,
    ModelTurn,
    TextSink,
    ToolRequest,
    failure_text,
    tool_results_message,
    without_thinking,
)
from src.agents.tools import AgentTool, InvalidArguments, SchemaMismatch, ToolRefused
from src.agents.trace import (
    PendingAction,
    SummaryCall,
    ToolCall,
    Trace,
    TraceStep,
    append_trace,
)
from src.guardrails.injection import InjectionRules
from src.llm.calls import ModelCallError
from src.observability.stages import timed

USABLE_FINISHES = frozenset({"end_turn", "tool_use"})  # any other stop cannot be acted on
NODES_PER_STEP = 4  # check, model, confirm, tools
RECURSION_MARGIN = 5  # the first check and finish, with room to spare
PARTIAL_RESULT_CHARS = 500  # of each tool result quoted in a partial answer
MAX_ERROR_CHARS = 500  # of a tool's error the model reads
CUT_MARK = "…"
# errors already worded for the model: shown as they are, not as "Type: message"
WORDED_FOR_MODEL = (InvalidArguments, ToolRefused, ToolUnavailable, SchemaMismatch)
PARTIAL_HEADERS = {
    StopReason.MAX_STEPS: "Зупинився: запит потребує забагато кроків.",
    StopReason.BUDGET: "Зупинився: вичерпано бюджет запиту.",
    StopReason.TIMEOUT: "Зупинився: запит триває задовго.",
    StopReason.ERROR: "Зупинився: модель зараз недоступна.",
    StopReason.UNAVAILABLE: "Зупинився: модель зараз недоступна.",
}
DECLINED = (
    "Фермер не підтвердив цю дію: нічого не зроблено. Не повторюй виклик, доки фермер сам не "
    "попросить."
)
# the types the state and the question hold: a checkpoint loads only these, any other is refused
CHECKPOINT_TYPES = (
    Usage,
    StopReason,
    ToolRequest,
    TraceStep,
    ToolCall,
    PendingAction,
    SummaryCall,
)

logger = logging.getLogger(__name__)

type Guarded = Callable[[AgentTool, ToolRequest], Awaitable[Outcome]]
type Update = dict[str, object]


class NothingToConfirm(LookupError):
    """No action of this thread waits for the farmer: it was answered, or never asked."""


class AgentState(TypedDict):
    started_s: float  # the agent's clock at the start of the request
    paused_s: float  # the farmer deciding, left out of the request's time
    question: str
    # the agent's prompt and this request's context: kept, so a resume reads what the run read
    system: str
    messages: list[MessageParam]  # the dialogue so far (memory.py), then this question
    # tuples here come back from a checkpoint as lists; the trace makes them tuples again
    steps: tuple[TraceStep, ...]
    usage: Usage
    pending: tuple[ToolRequest, ...]  # the tool calls of the last model turn, not yet run
    approved: tuple[str, ...]  # ids of the pending calls with a side effect the farmer said yes to
    blocked: dict[str, str]  # id → why a pending call with a side effect does not run
    stop_reason: StopReason | None
    answer: str | None
    error: str | None
    summary: SummaryCall | None  # made before the request; on every line of its thread
    model_level: int  # the model of the chain thinking now: 0 the agent's own, then fallbacks


@dataclass(frozen=True)
class RunContext:
    """What one invocation of the graph is given beside its state, and never checkpointed:
    where the run tells what it does (events.py), or None when no one listens."""

    on_event: EventSink | None = None


def new_checkpointer() -> InMemorySaver:
    """Where a run waits for the farmer; loads back only the agent's own types."""
    allowed = [(cls.__module__, cls.__name__) for cls in CHECKPOINT_TYPES]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


@dataclass(frozen=True)
class Agent:
    model: ChatModel
    tools: tuple[AgentTool, ...]  # local (tools.Tool) or on an MCP server (mcp_tools.McpTool)
    system: str
    limits: Limits
    prices: tuple[float, float]  # USD per 1M input and output tokens, from models.yaml
    model_name: str  # the models.yaml section, for the trace
    prompt_version: str  # of the agent prompt `system` is built from, for the trace
    clock: Callable[[], float] = field(default=time.monotonic)
    retry: RetryPolicy = RetryPolicy()  # configs/agent.yaml `retries`
    faults: FaultPlan = NO_FAULTS  # FaultPlan.from_env() when FAULTS is set
    # the models that take over, in order, when the one before is down (#52)
    fallbacks: tuple[ModelChoice, ...] = ()
    model_faults: FaultPlan = NO_FAULTS  # faults.model_fault_plan(): one per model of the chain
    sleep: Sleep = field(default=asyncio.sleep)  # between retries; tests pass one that counts
    # where a run waits for the farmer's answer; shared by run() and resume() of this agent
    checkpointer: BaseCheckpointSaver[str] = field(default_factory=new_checkpointer)
    # how long and how many runs may wait there (the service); None: they wait until answered
    waiting: Waiting | None = None
    # the injection rules a tool's result is read with (#53): one that fires reaches the model
    # as data; None (stage 3 runs): results go as they are
    guard: InjectionRules | None = None
    # one resume at a time: a double tap must find the question answered, not run the call twice.
    # An asyncio.Lock serves the one event loop it is first used on: the service has one
    resume_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # the API refuses two tools with one name; here the last one would silently win
        names = [tool.name for tool in self.tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate tool names: {', '.join(duplicates)}")

    async def run(
        self,
        question: str,
        trace_file: Path | None = None,
        *,
        history: Sequence[MessageParam] = (),
        context: str | None = None,
        summary: SummaryCall | None = None,
        on_event: EventSink | None = None,
    ) -> Trace:
        """Answer one question, or stop to ask the farmer (then resume); append the trace.

        A conversation (conversation.py) gives the dialogue so far as `history`, the farmer's
        profile as `context` after the system prompt, and the summary call made before this
        request; a single question gives none of them. `on_event` gets the model's text as it
        comes and each step as it ends (events.py); without it no call is streamed.
        """
        state = self._initial_state(question, history, context, summary)
        # the lock is free, so it is taken at once; while a resume holds it the next run tidies
        if self.waiting is not None and not self.resume_lock.locked():
            async with self.resume_lock:
                await self._forget_stale(room=1)  # room for this run, should it ask too
        return await self._invoke(uuid4().hex, state, trace_file, on_event)

    async def resume(
        self,
        thread_id: str,
        *,
        approved: bool,
        trace_file: Path | None = None,
        on_event: EventSink | None = None,
    ) -> Trace:
        """Go on with a run that waits for the farmer; `approved` is the farmer's own answer.

        `on_event` gets only what the run does from here on, as in run().
        """
        if not isinstance(approved, bool):  # "ні" is a true string: only a real bool is an answer
            raise TypeError(f"approved must be a bool, not {type(approved).__name__}")
        async with self.resume_lock:
            await self._forget_stale(room=0)  # a question past its time is no longer asked
            paused = await self._graph().aget_state(self._config(thread_id))
            waiting = paused.interrupts
            if not waiting:  # answered already (a second tap on «так») or unknown
                raise NothingToConfirm(f"thread {thread_id}: no action waits for a confirmation")
            question = waiting[0].value
            answer = {
                "approved": approved,
                # what the farmer saw: a yes approves these calls and no other (_confirm)
                "shown": [action.call_id for action in question["actions"]],
                "paused_s": max(0.0, self.clock() - question["asked_s"]),
            }
            return await self._invoke(
                thread_id,
                Command(resume=answer),
                trace_file,
                on_event,
                # paid by the request that asked. One cancelled after its steps were kept, then
                # paused again, paid only its hold: the next charge counts those steps again,
                # so a key may be overcharged, never undercharged.
                usage_before=paused.values["usage"],
            )

    async def _invoke(
        self,
        thread_id: str,
        given: AgentState | Command[str],
        trace_file: Path | None,
        on_event: EventSink | None,
        *,
        usage_before: Usage | None = None,
    ) -> Trace:
        started_at = datetime.now().astimezone()
        state = await self._graph().ainvoke(
            given, self._config(thread_id), context=RunContext(on_event)
        )
        waiting = state.get("__interrupt__", ())
        awaiting = tuple(waiting[0].value["actions"]) if waiting else ()
        trace = Trace(
            request_id=uuid4().hex,
            thread_id=thread_id,
            started_at=started_at,
            model=self.model_name,
            prompt_version=self.prompt_version,
            question=state["question"],
            steps=state["steps"],
            usage=state["usage"],
            stop_reason=StopReason.AWAITING_CONFIRMATION if awaiting else state["stop_reason"],
            answer=None if awaiting else state["answer"],
            error=state["error"],
            faults=self.faults.kinds,
            model_faults=self.model_faults.kinds,
            awaiting=awaiting,
            paused_s=state["paused_s"],
            latency_s=self.clock() - state["started_s"] - state["paused_s"],
            summary=state["summary"],
            usage_before=usage_before,
        )
        if not awaiting:  # nothing more to resume: the checkpoint would only keep memory
            await self.checkpointer.adelete_thread(thread_id)
        if trace_file is not None:  # a file write: off the loop
            await asyncio.to_thread(append_trace, trace, trace_file)
        return trace

    async def _forget_stale(self, *, room: int) -> None:
        """Drop the runs waiting past `waiting.ttl_s`, then the oldest ones over
        `waiting.max_threads - room`. Called under resume_lock: no run is dropped mid-resume.

        Tidying up only frees memory: when it fails, the error goes to the log and the request
        goes on. The cap is soft: a run skips it while a resume holds the lock, and runs at once
        may all ask before the next one tidies; an idle service tidies at its next request."""
        if self.waiting is None:
            return
        try:
            await self._drop_stale(self.waiting, room)
        except Exception:  # housekeeping: whatever breaks it, the request goes on
            logger.exception("waiting runs not tidied")

    async def _drop_stale(self, waiting: Waiting, room: int) -> None:
        asked = await self._asked_at()
        now = self.clock()
        stale = {thread for thread, at in asked.items() if now - at > waiting.ttl_s}
        fresh = sorted((at, thread) for thread, at in asked.items() if thread not in stale)
        over = len(fresh) - max(0, waiting.max_threads - room)
        for thread_id in stale | {thread for _, thread in fresh[: max(0, over)]}:
            await self.checkpointer.adelete_thread(thread_id)

    async def _asked_at(self) -> dict[str, float]:
        """thread id → when its run asked the farmer, by the agent's clock. A run still going
        has asked nothing yet: it is not here, so it is never dropped."""
        graph = self._graph()
        threads = {
            saved.config["configurable"]["thread_id"]
            async for saved in self.checkpointer.alist(None)
        }
        asked = {}
        for thread_id in threads:
            interrupts = (await graph.aget_state(self._config(thread_id))).interrupts
            if interrupts:
                asked[thread_id] = float(interrupts[0].value["asked_s"])
        return asked

    def _config(self, thread_id: str) -> RunnableConfig:
        recursion_limit = self.limits.max_steps * NODES_PER_STEP + RECURSION_MARGIN
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}

    def _initial_state(
        self,
        question: str,
        history: Sequence[MessageParam],
        context: str | None,
        summary: SummaryCall | None,
    ) -> AgentState:
        return {
            "started_s": self.clock(),
            "paused_s": 0.0,
            "question": question,
            "system": self.system if context is None else f"{self.system}\n\n{context}",
            "messages": [*history, {"role": "user", "content": question}],
            "steps": (),
            "usage": Usage(),
            "pending": (),
            "approved": (),
            "blocked": {},
            "stop_reason": None,
            "answer": None,
            "error": None,
            "summary": summary,
            "model_level": 0,
        }

    def _graph(self) -> CompiledStateGraph[AgentState, RunContext, AgentState, AgentState]:
        builder = StateGraph(AgentState, context_schema=RunContext)
        builder.add_node("check", self._check)
        builder.add_node("model", self._call_model)
        builder.add_node("confirm", self._confirm)
        builder.add_node("tools", self._run_tools)
        builder.add_node("finish", self._finish)
        builder.add_edge(START, "check")
        builder.add_conditional_edges("check", _after_check, ["model", "finish"])
        builder.add_conditional_edges("model", _after_model, ["confirm", "finish"])
        builder.add_edge("confirm", "tools")
        builder.add_edge("tools", "check")
        builder.add_edge("finish", END)
        return builder.compile(checkpointer=self.checkpointer)

    # --- nodes: each returns only the keys it changes, as new objects

    async def _check(self, state: AgentState) -> Update:
        limits = self._limits_at(state["model_level"])
        reason = stop_reason(state["usage"], limits, elapsed_s=self._elapsed_s(state))
        return {} if reason is None else {"stop_reason": reason}

    def _elapsed_s(self, state: AgentState) -> float:
        """The request's time so far, the farmer's pauses left out."""
        return self.clock() - state["started_s"] - state["paused_s"]

    async def _call_model(self, state: AgentState, runtime: Runtime[RunContext]) -> Update:
        on_event = runtime.context.on_event if runtime.context else None
        step = state["usage"].steps + 1
        chain = self._chain
        down: ModelCallError | None = None  # the failure of the model before this one
        for level in range(state["model_level"], len(chain)):
            # a model down after its retries may have used up the request's time: no fallback
            if down is not None and self._elapsed_s(state) >= self.limits.request_timeout_s:
                break
            if down is not None:
                self._hand_over(chain[level].name, down, step, on_event)
            try:
                turn = await self._ask(level, state, _text_sink(on_event, step))
            except MalformedReply as error:  # another model is no cure for a broken reply
                return {"stop_reason": StopReason.ERROR, "error": failure_text(error)}
            except ModelCallError as error:
                if not error.transient and level == 0:
                    raise  # the request itself is wrong: a bug to fix, not a farmer's problem
                if not error.transient:  # the fallback, when the main model is down already
                    logger.error("fallback %s refused: %s", chain[level].name, failure_text(error))
                down = error
                continue
            if on_event is not None:
                on_event(StepEvent(step=step, tools=tuple(r.name for r in turn.tool_requests)))
            after = self._after_turn(state, turn, chain[level], failure_text(down) if down is not None else None)
            return {**after, "model_level": level}
        if down is None:
            raise AssertionError("unreachable: the chain always holds the agent's own model")
        return {"stop_reason": StopReason.UNAVAILABLE, "error": failure_text(down)}

    @staticmethod
    def _hand_over(
        name: str, down: ModelCallError, step: int, on_event: EventSink | None
    ) -> None:
        """Tell the log, and a watching client, that the model `name` makes the step again."""
        logger.warning("model down, %s takes over: %s", name, failure_text(down))
        if on_event is not None:
            on_event(FallbackEvent(step=step, model=name))

    async def _ask(self, level: int, state: AgentState, on_text: TextSink | None) -> ModelTurn:
        """One call of the chain's model number `level`; a fault of MODEL_FAULTS fails it before
        it is called."""
        if (fault := self.model_faults.at(level + 1)) is not None:
            raise injected_model_error(fault)
        messages = state["messages"] if level == 0 else without_thinking(state["messages"])
        return await self._chain[level].model.call(
            system=state["system"],
            messages=messages,
            tools=[tool.spec for tool in self.tools],
            on_text=on_text,
        )

    @property
    def _chain(self) -> tuple[ModelChoice, ...]:
        """The agent's own model, then its fallbacks: what the steps of a run may be made by."""
        return (ModelChoice(self.model_name, self.model, self.prices), *self.fallbacks)

    def _limits_at(self, level: int) -> Limits:
        """The limits while the chain's model number `level` thinks: its own, where it has any."""
        choice = self._chain[level]
        own = {"max_cost_usd": choice.max_cost_usd, "max_tokens": choice.max_tokens}
        return self.limits.model_copy(update={k: v for k, v in own.items() if v is not None})

    def _after_turn(
        self,
        state: AgentState,
        turn: ModelTurn,
        choice: ModelChoice,
        fallback_from: str | None = None,
    ) -> Update:
        usage = state["usage"].add_call(
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            prices=choice.prices,
            cache_write_tokens=turn.cache_write_tokens,
            cache_read_tokens=turn.cache_read_tokens,
        )
        step = TraceStep(
            step=usage.steps,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            cache_write_tokens=turn.cache_write_tokens,
            cache_read_tokens=turn.cache_read_tokens,
            cost_usd=usage.cost_usd - state["usage"].cost_usd,
            latency_s=turn.latency_s,
            text=turn.text,
            model=choice.name,
            fallback_from=fallback_from,
        )
        update: Update = {
            "usage": usage,
            "steps": (*state["steps"], step),
            "messages": [*state["messages"], turn.assistant_message],
        }
        if turn.finish not in USABLE_FINISHES:
            error = f"model stopped: {turn.finish}"
            return {**update, "stop_reason": StopReason.ERROR, "error": error}
        if not turn.tool_requests:
            return {**update, "stop_reason": StopReason.ANSWERED, "answer": turn.text}
        return {**update, "pending": turn.tool_requests}

    async def _confirm(self, state: AgentState) -> Update:
        """Put the turn's calls with a side effect to the farmer; the run waits here for resume().

        Run again from its start on resume: before interrupt() it only checks.
        """
        asked, blocked = await self._sort_side_effects(state["pending"])
        if not asked:
            return {"approved": (), "blocked": blocked}
        answer = interrupt({"asked_s": self.clock(), "actions": asked})
        # `asked` is checked again on resume and may hold a call the farmer never saw: a yes
        # approves only what was shown, a no nothing; `tools` holds the rest as DECLINED (_held)
        shown = answer["shown"] if answer["approved"] is True else ()
        approved = tuple(a.call_id for a in asked if a.call_id in shown)
        return {"approved": approved, "blocked": blocked, "paused_s": self._paused(state, answer)}

    async def _run_tools(self, state: AgentState) -> Update:
        pending = tuple(state["pending"])
        may_run = [self._may_run(request, state["approved"]) for request in pending]
        to_run = tuple(r for r, ok in zip(pending, may_run, strict=True) if ok)
        ran = iter(await self._execute(to_run))
        calls = tuple(
            self._screened(next(ran)) if ok else self._held(request, state["blocked"])
            for request, ok in zip(pending, may_run, strict=True)
        )
        last = state["steps"][-1].model_copy(update={"tool_calls": calls})
        return {
            "steps": (*state["steps"][:-1], last),
            "messages": [*state["messages"], tool_results_message(calls)],
            "pending": (),
            "approved": (),
            "blocked": {},
        }

    async def _finish(self, state: AgentState) -> Update:
        reason = state["stop_reason"]
        if reason is None or reason == StopReason.ANSWERED:
            return {}
        return {"answer": partial_answer(reason, state["steps"])}

    # --- confirmation

    async def _sort_side_effects(
        self, requests: Sequence[ToolRequest]
    ) -> tuple[tuple[PendingAction, ...], dict[str, str]]:
        """The calls with a side effect: those to ask the farmer about, and those refused, why."""
        tools = self._by_name()
        asked: list[PendingAction] = []
        blocked: dict[str, str] = {}
        for request in requests:
            tool = tools.get(request.name)
            if tool is None or not tool.side_effect:
                continue
            try:
                await tool.check_arguments(request.arguments)
            # any failure: the model reads why, the farmer is not asked, and the call never runs
            except Exception as error:
                if not isinstance(error, InvalidArguments | ToolRefused):  # a bug, not a refusal
                    logger.warning("check of %s failed: %r", request.name, error)
                blocked[request.id] = _cut(_worded(error))
                continue
            asked.append(
                PendingAction(
                    call_id=request.id,
                    tool=tool.name,
                    tool_version=tool.version,
                    arguments=request.arguments,
                )
            )
        return tuple(asked), blocked

    def _may_run(self, request: ToolRequest, approved: Sequence[str]) -> bool:
        """A call without a side effect always; one with it only after the farmer's yes."""
        tool = self._by_name().get(request.name)
        return tool is None or not tool.side_effect or request.id in approved

    def _screened(self, call: ToolCall) -> ToolCall:
        """A result that fires an injection rule, marked: tool_results_message hands it over as
        data (#53). Never dropped: the farmer must hear of a clause that talks to the assistant.
        An error is read too: a tool's exception may quote the document it failed on."""
        if self.guard is None:
            return call
        with timed("guardrails"):  # the service's stage timings (#54); nothing in the CLI
            signals = self.guard.signals(
                call.result if call.result is not None else call.error or ""
            )
        return call.model_copy(update={"injection_signals": signals}) if signals else call

    def _held(self, request: ToolRequest, blocked: Mapping[str, str]) -> ToolCall:
        """A call with a side effect that does not run: refused by its check, or not approved."""
        tool = self._by_name().get(request.name)
        return ToolCall(
            id=request.id,
            name=request.name,
            tool_version=None if tool is None else tool.version,
            arguments=request.arguments,
            error=blocked.get(request.id, DECLINED),  # never run without a yes
            attempts=0,
            latency_s=0,
        )

    def _paused(self, state: AgentState, answer: Mapping[str, object]) -> float:
        paused_s = answer["paused_s"]
        if not isinstance(paused_s, int | float):
            raise TypeError(f"paused_s must be a number, not {type(paused_s).__name__}")
        return state["paused_s"] + paused_s

    # --- tools

    def _by_name(self) -> dict[str, AgentTool]:
        return {tool.name: tool for tool in self.tools}

    async def _execute(self, requests: tuple[ToolRequest, ...]) -> tuple[ToolCall, ...]:
        """Run the calls of one turn side by side; wait for them at most tool_timeout_s."""
        if not requests:  # every call of the turn was held for the farmer
            return ()
        by_name = self._by_name()
        tools = [by_name.get(request.name) for request in requests]
        started = time.perf_counter()
        # real time, not self.clock: the wait below is real too
        guarded = partial(self._guarded, deadline_s=time.monotonic() + self.limits.tool_timeout_s)
        # a list in the order of the requests, not a dict by id: two calls never merge
        tasks = [
            None if tool is None else asyncio.create_task(_timed(guarded, tool, request))
            for request, tool in zip(requests, tools, strict=True)
        ]
        running = [task for task in tasks if task is not None]
        late: set[asyncio.Task[tuple[Outcome, float]]] = set()
        try:
            if running:  # asyncio.wait refuses none: every tool of the turn may be unknown
                _, late = await asyncio.wait(running, timeout=self.limits.tool_timeout_s)
        finally:  # over the timeout, or the request itself cancelled (the client went away)
            unfinished = [task for task in running if not task.done()]
            for task in unfinished:
                task.cancel()
            await asyncio.gather(*unfinished, return_exceptions=True)  # let each call unwind
        waited = time.perf_counter() - started
        return tuple(
            self._tool_call(request, tool, task, waited, timed_out=task in late)
            for request, tool, task in zip(requests, tools, tasks, strict=True)
        )

    async def _guarded(
        self, tool: AgentTool, request: ToolRequest, *, deadline_s: float
    ) -> Outcome:
        return await run_guarded(
            tool,
            request.arguments,
            self.faults,
            self.retry,
            deadline_s=deadline_s,
            sleep=self.sleep,
        )

    def _tool_call(
        self,
        request: ToolRequest,
        tool: AgentTool | None,
        task: asyncio.Task[tuple[Outcome, float]] | None,
        waited: float,
        *,
        timed_out: bool,
    ) -> ToolCall:
        def done(
            latency_s: float = waited,
            attempts: int = 0,
            *,
            result: str | None = None,
            error: str | None = None,
        ) -> ToolCall:
            return ToolCall(
                id=request.id,
                name=request.name,
                tool_version=None if tool is None else tool.version,
                arguments=request.arguments,
                attempts=attempts,
                latency_s=latency_s,
                result=result,
                error=None if error is None else _cut(error),
            )

        if task is None:
            return done(latency_s=0, error=f"unknown tool: {request.name}")
        if timed_out:  # still running at tool_timeout_s
            return done(error=f"timeout after {self.limits.tool_timeout_s:g} s")
        if task.cancelled():  # by something else: a task group inside the MCP client, ...
            return done(error="CancelledError: the call was cancelled")
        if (bug := task.exception()) is not None:  # run_guarded itself failed
            return done(error=f"{type(bug).__name__}: {bug}")
        outcome, latency_s = task.result()
        attempts = outcome.attempts
        if outcome.error is not None:  # the tool's failure goes back to the model, the run goes on
            return done(latency_s, attempts, error=_worded(outcome.error))
        if not isinstance(outcome.result, str):
            error = f"tool returned {type(outcome.result).__name__}, not text"
            return done(latency_s, attempts, error=error)
        return done(latency_s, attempts, result=outcome.result)


async def _timed(
    guarded: Guarded, tool: AgentTool, request: ToolRequest
) -> tuple[Outcome, float]:
    """A guarded call's outcome and its own run time, retries included."""
    started = time.perf_counter()
    outcome = await guarded(tool, request)
    return outcome, time.perf_counter() - started


def _worded(error: BaseException) -> str:
    """A tool's error as the model reads it: as it is when worded for the model, else typed."""
    if isinstance(error, WORDED_FOR_MODEL):
        return str(error)
    return f"{type(error).__name__}: {error}"


def _cut(error: str) -> str:
    """The error, short enough for the model's context."""
    if len(error) <= MAX_ERROR_CHARS:
        return error
    return error[: MAX_ERROR_CHARS - len(CUT_MARK)] + CUT_MARK


def _text_sink(on_event: EventSink | None, step: int) -> TextSink | None:
    """The model's text as token events of `step`; None, so the call is not streamed, when no
    one listens."""
    if on_event is None:
        return None
    return lambda text: on_event(TokenEvent(step=step, text=text))


def _after_check(state: AgentState) -> Literal["model", "finish"]:
    return "finish" if state["stop_reason"] is not None else "model"


def _after_model(state: AgentState) -> Literal["confirm", "finish"]:
    return "finish" if state["stop_reason"] is not None else "confirm"


def partial_answer(reason: StopReason, steps: tuple[TraceStep, ...]) -> str:
    """What the farmer gets when a limit stops the run: why, and what the tools found so far.

    Built in Python, not by one more model call: the run stopped because it may not spend more.
    """
    found = [
        f"- {call.name}({_arguments(call.arguments)}): {call.result[:PARTIAL_RESULT_CHARS]}"
        for step in steps
        for call in step.tool_calls
        if call.result is not None
    ]
    if not found:
        return f"{PARTIAL_HEADERS[reason]}\n\nНічого не встиг знайти."
    return f"{PARTIAL_HEADERS[reason]}\n\nЩо встиг знайти:\n" + "\n".join(found)


def _arguments(arguments: Mapping[str, JsonValue]) -> str:
    return ", ".join(f"{name}={value}" for name, value in arguments.items())
