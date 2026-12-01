from pathlib import Path

import pytest

from scripts.summarize_agent_runs import load_run, main, passed_in_all, render, task_ids
from src.agents.limits import StopReason
from src.agents.runner import RESULTS_NAME, SUMMARY_NAME
from src.agents.tasks import TaskKind, TaskResult

HEADER = "Прогін: 2026-12-01 10:00 · модель: haiku-5.5 · промпт: v4 · день задач: 2026-11-25"


def result(task_id: str, *, passed: bool = True, steps: int = 2, cost: float = 0.01) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        kind=TaskKind.ANSWER,
        passed=passed,
        failures=() if passed else ("the answer has none of: 6.1",),
        required_tools_called=True,
        unconfirmed_actions=0,
        questions=0,
        tools_called=("get_clause",),
        stop_reason=StopReason.ANSWERED,
        steps=steps,
        cost_usd=cost,
        latency_s=3.0,
        answer="…",
        thread_id="th1",
    )


def write_run(root: Path, name: str, *results: TaskResult, header: str = HEADER) -> Path:
    folder = root / name
    folder.mkdir()
    lines = (item.model_dump_json() for item in results)
    (folder / RESULTS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / SUMMARY_NAME).write_text(f"# Набір задач агента\n\n{header}\n", encoding="utf-8")
    return folder


def test_pass_k_counts_only_the_tasks_that_passed_in_every_run(tmp_path: Path) -> None:
    runs = [
        load_run(write_run(tmp_path, "r1", result("t01"), result("t02"), result("t03"))),
        load_run(
            write_run(tmp_path, "r2", result("t01"), result("t02", passed=False), result("t03"))
        ),
        load_run(
            write_run(tmp_path, "r3", result("t01"), result("t02"), result("t03", passed=False))
        ),
    ]

    assert passed_in_all(runs) == ("t01",)


def test_the_report_has_each_run_pass_k_and_the_failures(tmp_path: Path) -> None:
    runs = [
        load_run(write_run(tmp_path, "r1", result("t01", steps=2, cost=0.01), result("t02"))),
        load_run(
            write_run(
                tmp_path, "r2", result("t01", steps=4, cost=0.03), result("t02", passed=False)
            )
        ),
    ]

    markdown = render(runs)

    assert f"- прогін 1, `r1`: {HEADER}" in markdown
    assert "| Пройдено | 2 з 2 (100%) | 1 з 2 (50%) |" in markdown
    assert "## pass^2" in markdown
    assert "- Пройшли в усіх 2 прогонах: 1 з 2 (50%)" in markdown
    assert "- Пройшли хоча б раз: 2 з 2 (100%)" in markdown
    assert "| t01 | answer | ✓ | ✓ | 3.0 | 0.0200 |" in markdown
    assert "| t02 | answer | ✓ | ✗ | 2.0 | 0.0100 |" in markdown
    assert "- t02, прогін 2 (answered): the answer has none of: 6.1" in markdown


def test_runs_with_no_failure_say_so(tmp_path: Path) -> None:
    runs = [load_run(write_run(tmp_path, "r1", result("t01")))]

    assert "Усі задачі пройшли в усіх прогонах." in render(runs)


def test_the_tasks_keep_the_order_of_the_first_run(tmp_path: Path) -> None:
    runs = [
        load_run(write_run(tmp_path, "r1", result("t02"), result("t01"))),
        load_run(write_run(tmp_path, "r2", result("t01"), result("t02"))),
    ]

    assert task_ids(runs) == ("t02", "t01")


def test_runs_of_other_tasks_are_refused(tmp_path: Path) -> None:
    runs = [
        load_run(write_run(tmp_path, "r1", result("t01"), result("t02"))),
        load_run(write_run(tmp_path, "r2", result("t01"))),
    ]

    with pytest.raises(ValueError, match="r2 holds other tasks than r1"):
        task_ids(runs)


def test_a_run_given_twice_is_refused(tmp_path: Path) -> None:
    run = load_run(write_run(tmp_path, "r1", result("t01")))

    with pytest.raises(ValueError, match="a run given twice: r1"):
        task_ids([run, run])


def test_a_task_twice_in_one_run_is_refused(tmp_path: Path) -> None:
    folder = write_run(tmp_path, "r1", result("t01"), result("t01"))

    with pytest.raises(ValueError, match="a task twice in one run: t01"):
        load_run(folder)


def test_main_exits_with_the_reason_when_the_output_cannot_be_written(tmp_path: Path) -> None:
    first = write_run(tmp_path, "r1", result("t01"))

    with pytest.raises(SystemExit, match="summarize_agent_runs: "):
        main([str(first), "--out", str(tmp_path / "no_such_folder" / "summary.md")])


def test_a_folder_with_no_results_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no results.jsonl"):
        load_run(tmp_path)


def test_a_run_without_its_summary_has_an_empty_header(tmp_path: Path) -> None:
    folder = write_run(tmp_path, "r1", result("t01"))
    (folder / SUMMARY_NAME).unlink()

    assert load_run(folder).header == ""


def test_main_writes_the_markdown_and_prints_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = write_run(tmp_path, "r1", result("t01"))
    out = tmp_path / "summary.md"

    main([str(first), "--out", str(out)])

    assert out.read_text(encoding="utf-8") == capsys.readouterr().out
    assert "## pass^1" in out.read_text(encoding="utf-8")


def test_main_exits_with_the_reason_on_a_bad_folder(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="summarize_agent_runs: .*no results.jsonl"):
        main([str(tmp_path)])
