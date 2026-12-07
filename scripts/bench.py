"""Stage 4, paid: the service's benchmark (#56), the questions of configs/bench_questions.yaml.

    make bench                                   # 1 cold + 3 runs of 22 questions, ≈ $0.35
    make bench RUNS=1 IDS=t01_contracts,t08_greeting     # a cheap check, a few questions

It starts the service itself (uvicorn, as make serve does), so the first request is the cold
one of a fresh process, and asks each question over /ask/stream as the farmer would, timing
each event as it comes. The service gets its own key, made here and given only to the process
it starts (GARMAN_API_KEYS of .env is not used), and its own Redis database, BENCH_REDIS_URL,
flushed before the cold question and each run: with the answer cache (#50) kept, a run would
time the cache, not the model.
A 429 of the rate limit is waited out (Retry-After) and asked again; it is not a sample.

Then it reads the service's trace lines (data/traces/) by the trace ids of the answers and
writes results/stage4/bench/<start>/: requests.jsonl (one BenchRecord a request: ids, times,
stages, cost; no question or answer text) and table.md (src/observability/bench.py). The
service's own log goes to data/traces/bench-<start>.log, out of git: it holds the questions.
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
import redis

from src.agents.limits import AGENT_CONFIG_PATH, load_agent_config
from src.agents.trace import Trace
from src.api.keys import API_KEYS_ENV, key_hash, new_key
from src.api.service import TRACES_DIR
from src.extraction.run import RUN_STAMP_FORMAT, load_prices
from src.observability.bench import (
    COLD_RUN,
    BenchQuestion,
    BenchRecord,
    Mark,
    StreamTiming,
    bench_markdown,
    load_bench_set,
    parse_sse,
    record_of,
    stream_timing,
    traces_by_id,
)

RESULTS_DIR = Path("results/stage4/bench")
# the bench's own database of the Redis of make redis: flushed before each run, so it must
# never be the service's (/0, src/api/service.py REDIS_URL)
BENCH_REDIS_URL = "redis://127.0.0.1:6379/14"
HOST = "127.0.0.1"
DEFAULT_RUNS = 3
READY_TIMEOUT_S = 300  # the MCP servers of every farmer and the models start first
READY_POLL_S = 1.0
GRACE_S = 30  # uvicorn finishes the open requests, as make serve's GRACE_S
STOP_TIMEOUT_S = GRACE_S + 15  # then the farmers' MCP servers close
READ_TIMEOUT_S = 180  # one answer: the agent's own limits stop it well before
MAX_RATE_WAITS = 5  # 429s waited out for one question before it counts as failed
RATE_WAIT_MARGIN_S = 0.5
# the rate limit's window is 60 s (configs/service.yaml); a longer Retry-After is the day's
# budget spent, a wait till UTC midnight: such a 429 is a failure, never waited out
MAX_RATE_WAIT_S = 120
CONNECT_TIMEOUT_S = 10.0
# drills of stages 3 and 4: a bench under them would time the drill, not the service
DRILL_ENV = ("FAULTS", "MODEL_FAULTS")


@dataclass(frozen=True)
class Asked:
    """One question's reply: the stream's times, or the status of a reply that was no stream."""

    timing: StreamTiming | None
    status: int  # 200 for a stream; 0 when the client itself failed
    retry_after_s: float | None
    elapsed_s: float


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return int(probe.getsockname()[1])


def service_env(farmer: str, key: str, environ: Mapping[str, str]) -> dict[str, str]:
    """The environment of the bench's service: its own key and Redis, no fault drill."""
    kept = {name: value for name, value in environ.items() if name not in DRILL_ENV}
    return {**kept, API_KEYS_ENV: f"{farmer}:{key_hash(key)}", "REDIS_URL": BENCH_REDIS_URL}


@contextmanager
def running_service(env: Mapping[str, str], port: int, log_path: Path) -> Iterator[str]:
    """uvicorn with the service on `port`, ready for requests; stopped as make serve's is."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "uvicorn", "src.api.app:app", "--host", HOST]
    command += ["--port", str(port), "--timeout-graceful-shutdown", str(GRACE_S)]
    with log_path.open("w", encoding="utf-8") as log:
        # a session of its own: a Ctrl+C of the terminal reaches the bench only, which stops
        # the service once and gracefully; a kill then takes its MCP servers along (killpg)
        process = subprocess.Popen(
            command, env=dict(env), stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        base = f"http://{HOST}:{port}"
        try:
            wait_ready(base, process, log_path)
            yield base
        finally:
            stop(process)


def wait_ready(base: str, process: subprocess.Popen[bytes], log_path: Path) -> None:
    """Until the service answers; uvicorn opens its port only after the lifespan's start."""
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the service stopped at its start, see {log_path}")
        try:
            if httpx.get(f"{base}/metrics", timeout=READY_POLL_S).status_code == 200:
                return
        except httpx.TransportError:
            pass  # not listening yet
        time.sleep(READY_POLL_S)
    raise RuntimeError(f"the service was not ready in {READY_TIMEOUT_S} s, see {log_path}")


def stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)  # the group: uvicorn and its MCP servers
        process.wait()


def _retry_after(value: str | None) -> float | None:
    """Retry-After in seconds; None when absent or not a number of seconds."""
    try:
        seconds = float(value) if value else None
    except ValueError:
        return None
    return seconds if seconds is not None and seconds >= 0 else None


def _data(text: str) -> Mapping[str, Any]:
    found = json.loads(text)
    return found if isinstance(found, dict) else {}


def ask(client: httpx.Client, base: str, key: str, question: str) -> Asked:
    """One question over /ask/stream, each event timed from the moment it was sent."""
    started = time.perf_counter()
    try:
        with client.stream(
            "POST", f"{base}/ask/stream", json={"question": question}, headers={"X-API-Key": key}
        ) as reply:
            if reply.status_code != 200:
                reply.read()
                waited = _retry_after(reply.headers.get("Retry-After"))
                return Asked(None, reply.status_code, waited, time.perf_counter() - started)
            marks = [
                Mark(time.perf_counter() - started, event.event, _data(event.data))
                for event in parse_sse(reply.iter_lines())
            ]
            end_s = time.perf_counter() - started
    except (httpx.HTTPError, ValueError) as error:
        print(f"  client error: {type(error).__name__}: {error}", file=sys.stderr)
        return Asked(None, 0, None, time.perf_counter() - started)
    return Asked(stream_timing(marks, end_s), 200, None, end_s)


def ask_within_limit(client: httpx.Client, base: str, key: str, question: str) -> Asked:
    """`ask`, a 429 of the rate limit waited out and asked again, up to MAX_RATE_WAITS times;
    a 429 of the budget (a wait over MAX_RATE_WAIT_S) is returned as it is."""
    asked = ask(client, base, key, question)
    for _ in range(MAX_RATE_WAITS):
        wait = asked.retry_after_s
        if asked.status != 429 or wait is None or wait > MAX_RATE_WAIT_S:
            return asked
        print(f"  rate limit: waiting {wait:.0f} s")
        time.sleep(wait + RATE_WAIT_MARGIN_S)
        asked = ask(client, base, key, question)
    return asked


@dataclass(frozen=True)
class Sample:
    run: int
    question_id: str
    asked: Asked


def _shown(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def sample(client: httpx.Client, base: str, key: str, run: int, question: BenchQuestion) -> Sample:
    asked = ask_within_limit(client, base, key, question.question)
    timing = asked.timing
    outcome = timing.outcome if timing else f"http_{asked.status}"
    shown = f"ttft {_shown(timing.ttft_s)} s" if timing else ""
    print(f"run {run} {question.id}: {outcome}, e2e {asked.elapsed_s:.1f} s {shown}")
    return Sample(run, question.id, asked)


class Flushable(Protocol):
    def flushdb(self) -> object: ...


def ask_all(
    client: httpx.Client,
    store: Flushable,
    base: str,
    key: str,
    cold: BenchQuestion,
    questions: Sequence[BenchQuestion],
    runs: int,
) -> tuple[list[Sample], str | None]:
    """The cold question, then `runs` runs of `questions`, each after a flush of the bench's
    Redis (the run before's limits, budget and answer cache). The cold one comes after a flush
    too: an earlier bench of the same day left its answer cached. A Redis failure or a Ctrl+C
    ends it early: the samples so far are returned, paid for, with the reason."""
    samples: list[Sample] = []
    try:
        store.flushdb()
        samples = [sample(client, base, key, COLD_RUN, cold)]
        for run in range(1, runs + 1):
            store.flushdb()
            for question in questions:
                samples = [*samples, sample(client, base, key, run, question)]
    except (redis.RedisError, KeyboardInterrupt) as error:
        return samples, f"{type(error).__name__}: {error}"
    return samples, None


def to_record(found: Sample, traces: Mapping[str, Trace]) -> BenchRecord:
    asked = found.asked
    if asked.timing is None:
        outcome = f"http_{asked.status}" if asked.status else "client_error"
        return BenchRecord(
            run=found.run, question_id=found.question_id, outcome=outcome, e2e_s=asked.elapsed_s
        )
    trace = traces.get(asked.timing.trace_id) if asked.timing.trace_id else None
    return record_of(found.run, found.question_id, asked.timing, trace)


def write_results(folder: Path, records: Sequence[BenchRecord], table: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = "".join(f"{record.model_dump_json()}\n" for record in records)
    (folder / "requests.jsonl").write_text(lines, encoding="utf-8")
    (folder / "table.md").write_text(table, encoding="utf-8")


def chosen(questions: tuple[BenchQuestion, ...], ids: str | None) -> tuple[BenchQuestion, ...]:
    """The questions of --ids, in the set's order; all of them without it."""
    if not ids:
        return questions
    wanted = {i.strip() for i in ids.split(",") if i.strip()}
    unknown = sorted(wanted - {question.id for question in questions})
    if unknown:
        raise ValueError(f"no such question: {', '.join(unknown)}")
    return tuple(question for question in questions if question.id in wanted)


def report(
    samples: Sequence[Sample], since: float, head: str, runs: int, broken: str | None
) -> tuple[list[BenchRecord], str]:
    """The records, joined with the service's trace lines, and the table."""
    ids = {s.asked.timing.trace_id for s in samples if s.asked.timing and s.asked.timing.trace_id}
    traces = traces_by_id(TRACES_DIR, ids, since=since)
    records = [to_record(found, traces) for found in samples]
    main_model = load_agent_config(AGENT_CONFIG_PATH).model  # its prices head the cost
    note = f"**Broken off** ({broken}): the samples up to it.\n\n" if broken else ""
    head = head + f"Main model {main_model}.\n\n"
    table = head + note + bench_markdown(records, runs, load_prices(section=main_model))
    return records, table


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the service (paid).")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="warm runs of the set")
    parser.add_argument("--ids", help="only these question ids, comma-separated")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    bench = load_bench_set()
    try:
        questions = chosen(bench.questions, args.ids)
    except ValueError as error:
        parser.error(str(error))
    since, started = time.time(), datetime.now().strftime(RUN_STAMP_FORMAT)
    key = new_key()
    log_path = TRACES_DIR / f"bench-{started}.log"
    store = redis.Redis.from_url(BENCH_REDIS_URL)
    try:
        with (
            running_service(
                service_env(bench.farmer, key, os.environ), free_port(), log_path
            ) as base,
            httpx.Client(
                timeout=httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S)
            ) as client,
        ):
            samples, broken = ask_all(client, store, base, key, bench.cold, questions, args.runs)
    finally:
        store.close()
    head = (
        f"# Bench {started}\n\nFarmer {bench.farmer}, {len(questions)} questions and the cold "
        f"one ({bench.cold.id}).\n\n"
    )
    records, table = report(samples, since, head, args.runs, broken)
    folder = RESULTS_DIR / started
    write_results(folder, records, table)
    print(f"\n{table}\nSaved to {folder}/")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
