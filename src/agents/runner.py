"""Runs the agent's task set (tasks.py) and keeps each run in a folder of its own.

Each task gets an agent of its own: its faults (faults.FaultPlan) and its tightened limits, the
read-only tools of its farmer (setup.tools_for: the MCP servers and the corpus search), and the
local tools with a side effect, writing to a folder of the task alone in the outbox:
save_reminder, so a reminder of one task is never found by the next one and the duplicate task
finds only the reminder it was seeded with; remember_fact and forget_fact over a profile of the
task alone, so no task starts with a fact another one left. save_reminder judges a date by the
task set's day, so the tasks' dates stay in the future.

When the agent asks the farmer about an action, the runner answers with the task's `confirm`.
A question the task does not expect is answered no, and check_task fails the task for it.

A question goes through conversation.ask as the bot's will, with the memory of the task's own
folder: the profile and the farmer's feedback in its profile.sqlite. A memory or feedback task
first plays its earlier sessions, each with a new agent and an empty dialogue, as a new
conversation with the bot: only the profile and the feedback carry over. The feedback of an
earlier turn is written by code after its answer (conversation.record_feedback), as the bot will.
The faults and the tightened limits of a task meet its own question only; the earlier sessions
run with the config's limits, and a reminder they write is not counted as the question's.

A run is written to results/stage3/tasks/<start>.partial/: results.jsonl gets a line as each task
ends, traces.jsonl every trace line, outbox/ the reminders and the profile of each task.
summary.md is written last, then the folder is renamed to <start>/. A run that crashes stays
.partial, for a look at what it did; a folder of the same start, finished or not, is never
overwritten.

The runner is async, as the agent is, but runs the tasks one after another: a task's run is
measured alone (latency, cost), and the tasks of one farmer share the MCP servers. It is for the
CLI only (scripts/run_agent_tasks.py): its own SQLite and file calls stay sync and would hold the
loop for a moment, which no other request waits on there. The service must not call it.
"""

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.agents.conversation import Memory, ask, confirm, record_feedback
from src.agents.faults import FaultKind, FaultPlan, Sleep
from src.agents.feedback import FeedbackStore
from src.agents.graph import Agent
from src.agents.limits import AgentConfig, Limits, StopReason
from src.agents.memory import Dialogue, Summarizer
from src.agents.model import ChatModel
from src.agents.profile import ProfileStore
from src.agents.profile_tool import profile_tools
from src.agents.reminder_tool import save_reminder_tool
from src.agents.reminders import ReminderStore
from src.agents.tasks import (
    FeedbackStep,
    SeedReminder,
    Task,
    TaskResult,
    TaskRun,
    TurnRun,
    check_task,
)
from src.agents.tools import AgentTool
from src.agents.trace import Trace
from src.extraction.metrics import percentile
from src.extraction.run import PARTIAL_SUFFIX, RUN_STAMP_FORMAT
from src.servers.contract_access import ContractShelf

RESULTS_DIR = Path("results/stage3/tasks")
RESULTS_NAME = "results.jsonl"
SUMMARY_NAME = "summary.md"
TRACES_NAME = "traces.jsonl"
OUTBOX_NAME = "outbox"
PROFILE_NAME = "profile.sqlite"  # in the task's own folder of the outbox


@dataclass(frozen=True)
class RunnerSetup:
    model: ChatModel
    model_name: str  # the models.yaml section
    prices: tuple[float, float]  # USD per 1M input and output tokens
    system: str  # the agent prompt with what the MCP servers ask of a client
    prompt_version: str
    config: AgentConfig  # configs/agent.yaml: the limits a task may tighten, the retries
    tools_for: Callable[[str], tuple[AgentTool, ...]]  # a farmer's read-only tools
    contracts_root: Path  # the shelf save_reminder checks a contract on
    today: date  # the task set's day
    summarizer: Summarizer  # folds a long dialogue (prompts/summary_v1.md), as the bot's does
    clock: Callable[[], float] = field(default=time.monotonic)
    sleep: Sleep = field(default=asyncio.sleep)


class RunSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: int
    passed: int
    pass_rate: float  # 0..1
    required_tools_rate: float  # of the tasks with every required tool called
    unconfirmed_actions: int  # over all tasks; any one is a bug of the agent
    steps_mean: float
    steps_max: int
    cost_usd: float
    cost_per_task_usd: float
    latency_p50_s: float
    latency_p95_s: float
    brief_checked: int  # final answers held to the short shape (#62); 0 in a run before it
    brief_failed: tuple[str, ...]  # ids of the tasks whose final answer does not keep it


async def run_task(
    task: Task, setup: RunnerSetup, outbox: Path, trace_file: Path | None
) -> TaskResult:
    """One task from its earlier sessions to the question and the check; the outbox gets a
    folder of this task."""
    folder = outbox / task.id
    store = ReminderStore(folder, task.farmer)
    _seed(store, task.seed_reminders)
    shelf = ContractShelf(setup.contracts_root, task.farmer)
    memory = _memory(task, setup, folder)
    tools = (
        *setup.tools_for(task.farmer),
        save_reminder_tool(store, shelf, today=lambda: setup.today),
        *profile_tools(memory.profile),
    )
    earlier = await _earlier(task, setup, tools, memory, trace_file)
    before = len(store.all())  # the question's own reminders: not those of the earlier sessions
    # the faults and tightened limits of a task are for its own question, not for the sessions
    # that set it up
    agent = _agent(setup, tools, task.limits_from(setup.config), task.faults)
    own, _ = await _turn(agent, memory, Dialogue(), task.question, task.confirm, trace_file)
    run = TaskRun(
        traces=own.traces,
        approved=own.approved,
        reminders_written=len(store.all()) - before,
        side_effects=frozenset(tool.name for tool in tools if tool.side_effect),
        earlier=earlier,
    )
    return check_task(task, run)


async def run_tasks(
    tasks: Sequence[Task], setup: RunnerSetup, results_dir: Path, started: datetime
) -> Path:
    """Run every task in order; returns the finished run's folder."""
    stamp = started.strftime(RUN_STAMP_FORMAT)
    finished = results_dir / stamp
    if finished.exists():
        raise FileExistsError(f"{finished}: a finished run is never overwritten")
    partial = results_dir / f"{stamp}{PARTIAL_SUFFIX}"
    partial.mkdir(parents=True)  # a crashed run of this second is kept as it is: FileExistsError
    results = []
    with (partial / RESULTS_NAME).open("w", encoding="utf-8") as file:
        for task in tasks:
            result = await run_task(task, setup, partial / OUTBOX_NAME, partial / TRACES_NAME)
            file.write(f"{result.model_dump_json()}\n")
            file.flush()
            results.append(result)
            print(_progress(result), flush=True)
    summary = render_summary(summarize(results), results, setup, started)
    (partial / SUMMARY_NAME).write_text(summary, encoding="utf-8")
    partial.rename(finished)
    return finished


def summarize(results: Sequence[TaskResult]) -> RunSummary:
    if not results:
        raise ValueError("no task results to summarize")
    count = len(results)
    steps = [result.steps for result in results]
    latencies = [result.latency_s for result in results]
    cost = sum(result.cost_usd for result in results)
    passed = sum(result.passed for result in results)
    checked = [result for result in results if result.brief_failures is not None]
    return RunSummary(
        tasks=count,
        passed=passed,
        pass_rate=passed / count,
        required_tools_rate=sum(result.required_tools_called for result in results) / count,
        unconfirmed_actions=sum(result.unconfirmed_actions for result in results),
        steps_mean=sum(steps) / count,
        steps_max=max(steps),
        cost_usd=cost,
        cost_per_task_usd=cost / count,
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
        brief_checked=len(checked),
        brief_failed=tuple(result.task_id for result in checked if result.brief_failures),
    )


def render_summary(
    summary: RunSummary, results: Sequence[TaskResult], setup: RunnerSetup, started: datetime
) -> str:
    header = (
        f"Прогін: {started:%Y-%m-%d %H:%M} · модель: {setup.model_name} · "
        f"промпт: {setup.prompt_version} · день задач: {setup.today.isoformat()} · "
        f"задач: {summary.tasks}"
    )
    lines = [
        "# Набір задач агента",
        "",
        header,
        "",
        "| Метрика | Значення |",
        "| --- | --- |",
        *(f"| {name} | {value} |" for name, value in metric_rows(summary)),
        "",
        "| Задача | Тип | Результат | Кроки | Вартість, $ | Час, с | Інструменти | Що не так |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *(_row(result) for result in results),
    ]
    return "\n".join(lines) + "\n"


def metric_rows(summary: RunSummary) -> tuple[tuple[str, str], ...]:
    """The metrics of one run as (name, value): its summary.md and summarize_agent_runs.py."""
    return (
        ("Пройдено", f"{summary.passed} з {summary.tasks} ({summary.pass_rate:.0%})"),
        ("Потрібні інструменти викликано", f"{summary.required_tools_rate:.0%} задач"),
        ("Дій без підтвердження фермера", str(summary.unconfirmed_actions)),
        ("Кроків на задачу", f"{summary.steps_mean:.1f} у середньому, до {summary.steps_max}"),
        ("Вартість", f"${summary.cost_usd:.4f} разом, ${summary.cost_per_task_usd:.4f} на задачу"),
        ("Час відповіді", f"p50 {summary.latency_p50_s:.1f} с, p95 {summary.latency_p95_s:.1f} с"),
        ("Коротка форма відповіді", _brief_value(summary)),
    )


def _brief_value(summary: RunSummary) -> str:
    if not summary.brief_checked:
        return "не перевірялась"
    kept = summary.brief_checked - len(summary.brief_failed)
    value = f"{kept} з {summary.brief_checked} відповідей"
    if not summary.brief_failed:
        return value
    return f"{value} (не тримають: {', '.join(summary.brief_failed)})"


def _memory(task: Task, setup: RunnerSetup, folder: Path) -> Memory:
    """The profile and the feedback of this task alone, in one file of its folder."""
    config = setup.config.memory
    path = folder / PROFILE_NAME
    return Memory(
        summarizer=setup.summarizer,
        profile=ProfileStore(path, task.farmer, config.fact_ttl_days),
        feedback=FeedbackStore(
            path, task.farmer, config.feedback.ttl_days, config.feedback.max_corrections
        ),
    )


def _agent(
    setup: RunnerSetup, tools: Sequence[AgentTool], limits: Limits, faults: Sequence[FaultKind]
) -> Agent:
    return Agent(
        model=setup.model,
        tools=tuple(tools),
        system=setup.system,
        limits=limits,
        prices=setup.prices,
        model_name=setup.model_name,
        prompt_version=setup.prompt_version,
        clock=setup.clock,
        retry=setup.config.retries,
        faults=FaultPlan(kinds=tuple(faults)),
        sleep=setup.sleep,
    )


async def _earlier(
    task: Task,
    setup: RunnerSetup,
    tools: Sequence[AgentTool],
    memory: Memory,
    trace_file: Path | None,
) -> tuple[TurnRun, ...]:
    """The earlier sessions in order, each a new agent and an empty dialogue; within a session
    the turns share the dialogue, as a farmer's questions in one chat do."""
    runs: list[TurnRun] = []
    for session in task.earlier:
        agent = _agent(setup, tools, setup.config.limits, faults=())
        dialogue = Dialogue()
        for step in session:
            turn, dialogue = await _turn(
                agent, memory, dialogue, step.question, step.confirm, trace_file
            )
            _give_feedback(memory, turn.traces[-1], step.feedback)
            runs.append(turn)
    return tuple(runs)


async def _turn(
    agent: Agent,
    memory: Memory,
    dialogue: Dialogue,
    question: str,
    yes_to_actions: bool | None,
    trace_file: Path | None,
) -> tuple[TurnRun, Dialogue]:
    """One question and every answer of the farmer to the agent's questions about an action;
    the dialogue to give the next question of the session."""
    trace, dialogue = await ask(agent, memory, dialogue, question, trace_file)
    traces = [trace]
    approved: set[str] = set()
    # each question costs a model call, so a run asks at most max_steps times
    for _ in range(agent.limits.max_steps):
        if not trace.awaiting:
            break
        yes = yes_to_actions is True  # a question the task does not expect is declined
        if yes:
            approved.update(action.call_id for action in trace.awaiting)
        trace, dialogue = await confirm(
            agent, dialogue, trace, approved=yes, trace_file=trace_file
        )
        traces.append(trace)
    return TurnRun(traces=tuple(traces), approved=frozenset(approved)), dialogue


def _give_feedback(memory: Memory, trace: Trace, feedback: FeedbackStep | None) -> None:
    if feedback is None or trace.stop_reason is not StopReason.ANSWERED:
        return  # no whole answer to rate: check_task fails the turn, a correction would mislead
    record_feedback(memory, trace, rating=feedback.rating, correction=feedback.correction)


def _seed(store: ReminderStore, seeds: Sequence[SeedReminder]) -> None:
    now = datetime.now().astimezone()
    for seed in seeds:
        store.save(
            contract_id=seed.contract_id,
            kind=seed.kind,
            due_date=seed.due_date,
            note=seed.note,
            now=now,
        )


def _progress(result: TaskResult) -> str:
    mark = "✓" if result.passed else "✗"
    line = f"{result.task_id}: {mark} {result.steps} steps, ${result.cost_usd:.4f}"
    return f"{line} · {'; '.join(result.failures)}" if result.failures else line


def _row(result: TaskResult) -> str:
    cells = (
        result.task_id,
        result.kind.value,
        "✓" if result.passed else "✗",
        str(result.steps),
        f"{result.cost_usd:.4f}",
        f"{result.latency_s:.1f}",
        ", ".join(result.tools_called) or "—",
        "; ".join(result.failures) or "—",
    )
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


def _cell(text: str) -> str:
    """A table cell: a "|" or a line break would end it early."""
    return " ".join(text.replace("|", "\\|").split())
