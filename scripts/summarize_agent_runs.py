"""Stage 3, free: several runs of the agent's task set side by side (#33).

    uv run python -m scripts.summarize_agent_runs results/stage3/tasks/<run1> <run2> <run3> \
        --out results/stage3/tasks/summary_<day>.md

One run is a sample: the same task may pass once and fail the next time. This puts the runs
together: the metrics of each (runner.summarize, the same numbers as its summary.md), every task
against every run, and pass^k, the share of tasks that passed in all k runs: what a farmer can
count on. The runs must hold the same tasks, or the comparison means nothing.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.agents.runner import RESULTS_NAME, SUMMARY_NAME, metric_rows, summarize
from src.agents.tasks import TaskResult

RUN_HEADER = "Прогін:"  # the line of summary.md that names the model, the prompt and the day


@dataclass(frozen=True)
class Run:
    name: str  # the run's folder: its start time
    header: str  # from its summary.md: model, prompt, day of the tasks
    results: tuple[TaskResult, ...]


def load_run(folder: Path) -> Run:
    path = folder / RESULTS_NAME
    if not path.is_file():
        raise ValueError(f"{folder}: no {RESULTS_NAME}, not a finished run")
    lines = path.read_text(encoding="utf-8").splitlines()
    results = tuple(TaskResult.model_validate_json(line) for line in lines if line.strip())
    if not results:
        raise ValueError(f"{folder}: {RESULTS_NAME} is empty")
    ids = [result.task_id for result in results]
    if doubled := sorted({task_id for task_id in ids if ids.count(task_id) > 1}):
        raise ValueError(f"{folder}: a task twice in one run: {', '.join(doubled)}")
    return Run(name=folder.name, header=_header(folder / SUMMARY_NAME), results=results)


def _header(path: Path) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    return next((line for line in lines if line.startswith(RUN_HEADER)), "")


def task_ids(runs: Sequence[Run]) -> tuple[str, ...]:
    """The tasks of the first run, in its order; every other run must hold the same ones."""
    if not runs:
        raise ValueError("no runs to compare")
    names = [run.name for run in runs]
    if doubled := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"a run given twice: {', '.join(doubled)}; pass^k needs k runs")
    first = tuple(result.task_id for result in runs[0].results)
    for run in runs[1:]:
        ids = tuple(result.task_id for result in run.results)
        if sorted(ids) != sorted(first):
            raise ValueError(f"{run.name} holds other tasks than {runs[0].name}")
    return first


def passed_in_all(runs: Sequence[Run]) -> tuple[str, ...]:
    """pass^k: the tasks that passed in every run."""
    return tuple(
        task_id for task_id in task_ids(runs) if all(_result(run, task_id).passed for run in runs)
    )


def _result(run: Run, task_id: str) -> TaskResult:
    return next(result for result in run.results if result.task_id == task_id)


def render(runs: Sequence[Run]) -> str:
    ids = task_ids(runs)
    stable = passed_in_all(runs)
    ever = [task_id for task_id in ids if any(_result(run, task_id).passed for run in runs)]
    k = len(runs)
    lines = [
        "# Кілька прогонів набору задач",
        "",
        *(f"- прогін {number}, `{run.name}`: {run.header}" for number, run in _numbered(runs)),
        "",
        "## Метрики кожного прогону",
        "",
        *_metrics_table(runs),
        "",
        f"## pass^{k}",
        "",
        f"- Пройшли в усіх {k} прогонах: {_share(len(stable), len(ids))}",
        f"- Пройшли хоча б раз: {_share(len(ever), len(ids))}",
        f"- Не пройшли жодного разу: {_share(len(ids) - len(ever), len(ids))}",
        "",
        "## Задачі",
        "",
        *_tasks_table(runs, ids),
        "",
        "## Що не пройшло",
        "",
        *(_failures(runs, ids) or ["Усі задачі пройшли в усіх прогонах."]),
    ]
    return "\n".join(lines) + "\n"


def _numbered(runs: Sequence[Run]) -> list[tuple[int, Run]]:
    return list(enumerate(runs, start=1))


def _metrics_table(runs: Sequence[Run]) -> list[str]:
    columns = [dict(metric_rows(summarize(run.results))) for run in runs]
    head = " | ".join(f"Прогін {number}" for number, _ in _numbered(runs))
    return [
        f"| Метрика | {head} |",
        "| --- |" + " --- |" * len(runs),
        *(
            f"| {name} | " + " | ".join(column[name] for column in columns) + " |"
            for name in columns[0]
        ),
    ]


def _tasks_table(runs: Sequence[Run], ids: Sequence[str]) -> list[str]:
    head = " | ".join(str(number) for number, _ in _numbered(runs))
    return [
        f"| Задача | Тип | {head} | Кроки, сер. | Вартість, $ сер. |",
        "| --- | --- |" + " --- |" * len(runs) + " --- | --- |",
        *(_task_row([_result(run, task_id) for run in runs]) for task_id in ids),
    ]


def _task_row(results: Sequence[TaskResult]) -> str:
    marks = " | ".join("✓" if result.passed else "✗" for result in results)
    steps = sum(result.steps for result in results) / len(results)
    cost = sum(result.cost_usd for result in results) / len(results)
    first = results[0]
    return f"| {first.task_id} | {first.kind.value} | {marks} | {steps:.1f} | {cost:.4f} |"


def _failures(runs: Sequence[Run], ids: Sequence[str]) -> list[str]:
    return [
        f"- {task_id}, прогін {number} ({result.stop_reason.value}): "
        + ("; ".join(result.failures) or "—").replace("\n", " ")
        for task_id in ids
        for number, run in _numbered(runs)
        if not (result := _result(run, task_id)).passed
    ]


def _share(count: int, total: int) -> str:
    return f"{count} з {total} ({count / total:.0%})"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Several runs of the agent's task set")
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, in order")
    parser.add_argument("--out", type=Path, help="write the markdown here as well")
    args = parser.parse_args(argv)
    try:
        markdown = render([load_run(folder) for folder in args.runs])
        if args.out:
            args.out.write_text(markdown, encoding="utf-8")
    except (ValueError, OSError) as error:
        sys.exit(f"summarize_agent_runs: {error}")
    print(markdown, end="")


if __name__ == "__main__":
    main()
