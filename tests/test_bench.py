"""The benchmark's arithmetic (#56): SSE timings, the question set, traces, spreads and cost.

Pure functions only: the run against a live service is scripts/bench.py, paid.
"""

import os
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from src.agents.limits import StopReason, Usage
from src.agents.tasks import Task, TaskKind, TaskSet
from src.agents.trace import StageTimings, ToolCall, Trace, TraceStep
from src.observability.bench import (
    BenchRecord,
    Mark,
    SseEvent,
    bench_markdown,
    cache_shares,
    cost_summary,
    load_bench_set,
    parse_sse,
    record_of,
    spread,
    stage_spreads,
    stream_timing,
    traces_by_id,
)

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
STAGES = StageTimings(search_s=0.4, rerank_s=0.6, model_s=3.0, tools_s=1.5, guardrails_s=0.1)


def a_trace(
    trace_id: str = "abc",
    cost_usd: float = 0.005,
    stages: StageTimings | None = STAGES,
    fallback_from: str | None = None,
) -> Trace:
    call = ToolCall(id="c1", name="get_clause", arguments={}, result="ok", latency_s=1.5)
    steps = (
        TraceStep(
            step=1, input_tokens=1, output_tokens=1, cost_usd=0, latency_s=1.0, tool_calls=(call,)
        ),
        TraceStep(
            step=2,
            input_tokens=1,
            output_tokens=1,
            cost_usd=0,
            latency_s=2.0,
            fallback_from=fallback_from,
        ),
    )
    return Trace(
        request_id="r1",
        thread_id="t1",
        started_at=NOW,
        model="haiku-5.5",
        prompt_version="v5",
        question="Які в мене договори?",
        steps=steps,
        usage=Usage(steps=2, input_tokens=2, output_tokens=2, cost_usd=cost_usd),
        stop_reason=StopReason.ANSWERED,
        answer="own_001",
        latency_s=3.5,
        trace_id=trace_id,
        stages=stages,
    )


def a_record(
    run: int = 1,
    e2e_s: float = 5.0,
    ttft_s: float | None = 3.0,
    cost_usd: float | None = 0.005,
    outcome: str = "done",
    stages: StageTimings | None = STAGES,
    question_id: str = "t01",
) -> BenchRecord:
    return BenchRecord(
        run=run,
        question_id=question_id,
        outcome=outcome,
        first_text_s=1.0,
        ttft_s=ttft_s,
        e2e_s=e2e_s,
        trace_id="abc",
        stop_reason=StopReason.ANSWERED,
        model_steps=2,
        fallback_steps=0,
        cost_usd=cost_usd,
        stages=stages,
    )


# --- parse_sse


def test_parse_sse_yields_each_event_at_its_blank_line() -> None:
    lines = ["event: token", 'data: {"step": 1, "text": "Ш"}', "", "event: done", "data: {}", ""]

    events = list(parse_sse(lines))

    assert events == [SseEvent("token", '{"step": 1, "text": "Ш"}'), SseEvent("done", "{}")]


def test_parse_sse_skips_comments_and_joins_data_lines() -> None:
    lines = [": ping", "event: token", "data: a", "data: b", "", ""]

    assert list(parse_sse(lines)) == [SseEvent("token", "a\nb")]


def test_parse_sse_names_an_event_without_a_name_message() -> None:
    assert list(parse_sse(["data: x", ""])) == [SseEvent("message", "x")]


# --- stream_timing


def test_ttft_is_the_first_token_of_the_step_that_asked_for_no_tool() -> None:
    marks = [
        Mark(0.8, "token", {"step": 1, "text": "Шукаю"}),
        Mark(1.5, "step", {"step": 1, "tools": ["get_clause"]}),
        Mark(3.2, "token", {"step": 2, "text": "За"}),
        Mark(3.9, "token", {"step": 2, "text": " пунктом"}),
        Mark(4.0, "step", {"step": 2, "tools": []}),
        Mark(4.1, "done", {"trace_id": "abc", "cached": False}),
    ]

    timing = stream_timing(marks, end_s=4.2)

    assert timing.first_text_s == 0.8
    assert timing.ttft_s == 3.2
    assert timing.e2e_s == 4.1
    assert timing.outcome == "done"
    assert timing.trace_id == "abc"
    assert timing.cached is False


def test_a_fallback_drops_the_first_token_its_step_had() -> None:
    marks = [
        Mark(1.0, "token", {"step": 1, "text": "Від"}),
        Mark(2.0, "fallback", {"step": 1, "model": "haiku-4.5"}),
        Mark(2.5, "token", {"step": 1, "text": "Відповідь"}),
        Mark(3.0, "step", {"step": 1, "tools": []}),
        Mark(3.1, "done", {"trace_id": "abc"}),
    ]

    timing = stream_timing(marks, end_s=3.2)

    assert timing.first_text_s == 1.0  # the farmer saw it, then saw it dropped
    assert timing.ttft_s == 2.5


def test_no_answer_step_leaves_ttft_empty() -> None:
    marks = [
        Mark(0.5, "token", {"step": 1, "text": "Шукаю"}),
        Mark(1.0, "step", {"step": 1, "tools": ["search_corpus"]}),
        Mark(9.0, "done", {"trace_id": "abc"}),
    ]

    assert stream_timing(marks, end_s=9.1).ttft_s is None


def test_an_error_event_ends_the_stream_as_an_error() -> None:
    marks = [Mark(0.5, "error", {"message": "…"})]

    timing = stream_timing(marks, end_s=0.6)

    assert timing.outcome == "error"
    assert timing.e2e_s == 0.5
    assert timing.trace_id is None


def test_a_stream_without_an_end_is_cut_at_its_last_byte() -> None:
    timing = stream_timing([Mark(0.5, "token", {"step": 1, "text": "x"})], end_s=7.0)

    assert timing.outcome == "cut"
    assert timing.e2e_s == 7.0


# --- load_bench_set


def write_bench(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "bench.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def a_task_set(*ids: str, farmer: str = "farmer_a") -> TaskSet:
    tasks = tuple(
        Task(id=task_id, kind=TaskKind.ANSWER, question=f"Питання {task_id}?", farmer=farmer)
        for task_id in ids
    )
    return TaskSet(today=date(2026, 11, 25), tasks=tasks)


def test_load_bench_set_takes_task_questions_then_its_own(tmp_path: Path) -> None:
    path = write_bench(
        tmp_path,
        "farmer: farmer_a\ncold: b01\nfrom_tasks: [t01, t02]\n"
        'questions:\n  - {id: b01, question: "Що каже закон?"}\n',
    )

    bench = load_bench_set(path, a_task_set("t01", "t02"), min_questions=3)

    assert [q.id for q in bench.questions] == ["t01", "t02", "b01"]
    assert bench.questions[0].question == "Питання t01?"
    assert bench.cold.id == "b01"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("farmer: farmer_a\ncold: b01\nfrom_tasks: [t09]\nquestions: []\n", "t09"),
        ("farmer: farmer_a\ncold: zz\nfrom_tasks: [t01]\nquestions: []\n", "zz"),
        ("farmer: farmer_a\ncold: t01\nfrom_tasks: [t01, t01]\nquestions: []\n", "t01"),
        (
            "farmer: farmer_b\ncold: t01\nfrom_tasks: [t01]\nquestions: []\n",
            "not tasks of farmer_b",
        ),
    ],
    ids=["unknown task", "unknown cold", "repeated id", "another farmer's task"],
)
def test_load_bench_set_refuses_a_broken_set(tmp_path: Path, body: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        load_bench_set(write_bench(tmp_path, body), a_task_set("t01"), min_questions=1)


def test_load_bench_set_needs_enough_questions(tmp_path: Path) -> None:
    path = write_bench(tmp_path, "farmer: farmer_a\ncold: t01\nfrom_tasks: [t01]\nquestions: []\n")

    with pytest.raises(ValueError, match="1 questions, at least 20"):
        load_bench_set(path, a_task_set("t01"), min_questions=20)


def test_the_repo_bench_set_loads() -> None:
    bench = load_bench_set()

    assert bench.farmer == "farmer_a"
    assert len(bench.questions) >= 20


# --- traces_by_id


def test_traces_by_id_reads_only_the_wanted_lines(tmp_path: Path) -> None:
    folder = tmp_path / "traces"
    folder.mkdir()
    lines = [a_trace("old").model_dump_json(), a_trace("abc").model_dump_json()]
    (folder / "2026-12-07T12-00-00.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "bench.log").write_text("not a trace\n", encoding="utf-8")

    found = traces_by_id(folder, {"abc", "missing"})

    assert set(found) == {"abc"}
    assert found["abc"].trace_id == "abc"


# --- record_of


def test_record_of_joins_the_stream_and_its_trace() -> None:
    marks = [Mark(3.0, "token", {"step": 2, "text": "x"}), Mark(3.1, "step", {"step": 2})]
    timing = stream_timing([*marks, Mark(4.0, "done", {"trace_id": "abc"})], end_s=4.1)

    record = record_of(1, "t01", timing, a_trace(fallback_from="overloaded"))

    assert record.ttft_s == 3.0
    assert record.cost_usd == 0.005
    assert record.stages == STAGES
    assert record.model_steps == 2
    assert record.fallback_steps == 1
    assert record.stop_reason is StopReason.ANSWERED


def cached_trace() -> Trace:
    """a_trace with step 1 writing the prompt to the cache and step 2 reading it (#57)."""
    base = a_trace()
    first, second = base.steps
    steps = (
        first.model_copy(update={"input_tokens": 100, "cache_write_tokens": 900}),
        second.model_copy(update={"input_tokens": 200, "cache_read_tokens": 800}),
    )
    return base.model_copy(update={"steps": steps})


def test_record_of_sums_the_prompt_tokens_of_its_steps_cached_or_not() -> None:
    timing = stream_timing([Mark(4.0, "done", {"trace_id": "abc"})], end_s=4.1)

    record = record_of(1, "t01", timing, cached_trace())

    assert (record.input_tokens, record.cache_write_tokens, record.cache_read_tokens) == (
        300,
        900,
        800,
    )


def test_the_cache_shares_are_of_all_prompt_tokens_of_answered_warm_requests() -> None:
    timing = stream_timing([Mark(4.0, "done", {"trace_id": "abc"})], end_s=4.1)
    warm = record_of(1, "t01", timing, cached_trace())
    cold = record_of(0, "b01", timing, cached_trace()).model_copy(update={"cache_read_tokens": 0})

    shares = cache_shares([warm, cold])

    assert shares is not None
    assert shares.read == pytest.approx(800 / 2000)
    assert shares.written == pytest.approx(900 / 2000)


def test_no_prompt_tokens_leave_no_cache_shares() -> None:
    assert cache_shares([a_record()]) is None  # a record built without its trace's tokens


def test_record_of_without_a_trace_keeps_the_timing_only() -> None:
    timing = stream_timing([Mark(0.5, "error", {})], end_s=0.6)

    record = record_of(2, "t01", timing, None)

    assert record.outcome == "error"
    assert record.cost_usd is None
    assert record.stages is None


def test_other_seconds_are_what_the_stages_leave_of_end_to_end() -> None:
    assert a_record(e2e_s=5.0).other_s == pytest.approx(5.0 - 3.0 - 1.5 - 0.1)
    assert a_record(e2e_s=1.0).other_s == 0.0  # parallel tools are summed: never below zero
    assert a_record(stages=None).other_s is None


# --- spreads and cost


def test_spread_has_the_three_percentiles() -> None:
    result = spread([1.0, 2.0, 3.0, 4.0, 5.0])

    assert result is not None
    assert (result.n, result.p50, result.p95, result.p99) == (5, 3.0, 4.8, pytest.approx(4.96))


def test_spread_of_nothing_is_none() -> None:
    assert spread([]) is None


def test_stage_spreads_count_answered_warm_requests_only() -> None:
    records = [
        a_record(run=0, e2e_s=30.0),  # the cold one
        a_record(e2e_s=4.0),
        a_record(e2e_s=6.0, ttft_s=None),
        a_record(e2e_s=99.0, outcome="error", stages=None),
    ]

    spreads = stage_spreads(records)

    assert spreads["e2e"] is not None and spreads["e2e"].n == 2
    assert spreads["e2e"].p50 == 5.0
    assert spreads["ttft"] is not None and spreads["ttft"].n == 1
    assert spreads["rerank"] is not None and spreads["rerank"].p50 == 0.6


def test_cost_summary_scales_the_mean_to_a_thousand_requests() -> None:
    records = [a_record(cost_usd=0.004), a_record(cost_usd=0.006), a_record(run=0, cost_usd=0.1)]

    cost = cost_summary(records)

    assert cost is not None
    assert cost.requests == 2
    assert cost.per_1000_usd == pytest.approx(5.0)
    assert cost.total_usd == pytest.approx(0.11)  # what the bench spent, the cold one too


def test_bench_markdown_shows_cold_warm_cost_and_failures() -> None:
    records = [
        a_record(run=0, e2e_s=30.0, question_id="b01"),
        a_record(e2e_s=4.0),
        a_record(e2e_s=6.0),
        a_record(outcome="http_500", stages=None, cost_usd=None, question_id="t09"),
    ]

    text = bench_markdown(records, runs=1, prices=(0.1, 0.5))

    assert "| e2e |" in text
    assert "b01" in text and "30.0" in text  # the cold request, apart
    assert "$5.00" in text  # 1000 requests at $0.005
    assert "$0.1 / $0.5" in text
    assert "t09" in text and "http_500" in text


def test_bench_markdown_shows_how_much_of_the_prompt_came_from_the_cache() -> None:
    timing = stream_timing([Mark(4.0, "done", {"trace_id": "abc"})], end_s=4.1)
    records = [record_of(1, "t01", timing, cached_trace())]

    text = bench_markdown(records, runs=1, prices=(0.1, 0.5))

    assert "read from the prompt cache: 40%" in text
    assert "written to it: 45%" in text


# --- what counts as answered (review of #56)


def test_only_an_answered_fresh_run_is_a_warm_sample() -> None:
    assert a_record().answered_warm
    assert not a_record(run=0).answered_warm
    assert not a_record().model_copy(update={"stop_reason": StopReason.MAX_STEPS}).answered_warm
    assert not a_record().model_copy(update={"cached": True}).answered_warm
    assert not a_record().model_copy(update={"stop_reason": None}).answered_warm  # no trace


def test_record_of_keeps_a_cache_hit_as_such() -> None:
    timing = stream_timing([Mark(0.2, "done", {"trace_id": "abc", "cached": True})], end_s=0.3)

    assert record_of(1, "t01", timing, None).cached


def test_bench_markdown_lists_runs_a_limit_stopped_and_counts_fallbacks() -> None:
    stopped = a_record(question_id="t20").model_copy(update={"stop_reason": StopReason.MAX_STEPS})
    fell_back = a_record(question_id="t05").model_copy(update={"fallback_steps": 1})

    text = bench_markdown([a_record(), stopped, fell_back], runs=1, prices=(0.1, 0.5))

    assert "t20 (run 1: max_steps)" in text
    assert "Fallback model used: 1 request" in text


def test_traces_by_id_skips_a_broken_line_and_files_before_the_bench(tmp_path: Path) -> None:
    folder = tmp_path / "traces"
    folder.mkdir()
    old = folder / "2026-12-01T10-00-00.jsonl"
    old.write_text(a_trace("abc").model_dump_json() + "\n", encoding="utf-8")
    os.utime(old, (1_000.0, 1_000.0))
    new = folder / "2026-12-07T12-00-00.jsonl"
    broken = '{"trace_id": "abc", "cut'
    new.write_text(f"{broken}\n{a_trace('def').model_dump_json()}\n", encoding="utf-8")

    found = traces_by_id(folder, {"abc", "def"}, since=2_000.0)

    assert set(found) == {"def"}
