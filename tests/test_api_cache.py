"""The answer cache (#50): what makes two questions one, and what is never kept."""

import os
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from pathlib import Path

import fakeredis
import pytest

from src.agents.limits import StopReason, Usage
from src.agents.trace import PendingAction, ToolCall, Trace, TraceStep
from src.api.cache import (
    NOT_CACHED_TOOLS,
    CachedAnswer,
    answer_key,
    cacheable,
    grounds_fingerprint,
    keep,
    normalized,
    read_cached,
)

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
MASKED = "Договори [ГОСПОДАРСТВО]: k_001."
SCOPE: dict[str, str | None] = {
    "model": "haiku-5.5",
    "prompt_version": "v5",
    "farmer": "farmer_a",
    "grounds": "c0ffee",
    "memory": None,
}
DAY = date(2026, 12, 5)
TTL_S = 600

pytestmark = pytest.mark.anyio


def a_trace(
    stop_reason: StopReason = StopReason.ANSWERED,
    answer: str | None = MASKED,
    tools: tuple[str, ...] = (),
    error: str | None = None,
    awaiting: tuple[PendingAction, ...] = (),
) -> Trace:
    calls = tuple(
        ToolCall(id=f"t{n}", name=name, arguments={}, result="ok", latency_s=0.1)
        for n, name in enumerate(tools)
    )
    step = TraceStep(
        step=1, input_tokens=100, output_tokens=20, cost_usd=0.001, latency_s=0.1, tool_calls=calls
    )
    return Trace(
        request_id="r1",
        thread_id="t1",
        started_at=NOW,
        model="haiku-5.5",
        prompt_version="v5",
        question="Які в мене договори?",
        steps=(step,),
        usage=Usage(steps=1, input_tokens=100, output_tokens=20, cost_usd=0.001),
        stop_reason=stop_reason,
        answer=answer,
        error=error,
        awaiting=awaiting,
        latency_s=0.5,
    )


def key(
    question: str = "Які в мене договори?", day: date = DAY, **changes: str | None
) -> str:
    scope = {**SCOPE, **changes}
    return answer_key(
        model=str(scope["model"]),
        prompt_version=str(scope["prompt_version"]),
        farmer=str(scope["farmer"]),
        grounds=str(scope["grounds"]),
        memory=scope["memory"],
        day=day,
        question=question,
    )


@pytest.fixture
async def redis() -> AsyncIterator[fakeredis.FakeAsyncRedis]:
    async with fakeredis.FakeAsyncRedis() as client:
        yield client


# --- the key


def test_case_spaces_and_the_end_mark_do_not_make_another_question() -> None:
    assert normalized("  Які в мене   ДОГОВОРИ?? ") == "які в мене договори"
    assert key("які в мене договори") == key("  Які в мене\tДОГОВОРИ?")


@pytest.mark.parametrize(
    "change",
    [
        {"model": "haiku-4.5"},
        {"prompt_version": "v6"},
        {"farmer": "farmer_c"},
        {"grounds": "beef"},  # a contract, the playbook or the rates changed
        {"memory": "# Farmer profile\n- crop: пшениця"},  # the profile the run would read
    ],
)
def test_anything_the_answer_rests_on_makes_another_key(change: dict[str, str]) -> None:
    assert key(**change) != key()


def test_another_day_makes_another_key() -> None:
    # the calculators read today's date and rates: an answer is good for its day only
    assert key(day=date(2026, 12, 6)) != key()


def test_another_question_makes_another_key() -> None:
    assert key("Які штрафи в договорі?") != key()


def test_the_key_names_the_farmer_and_hides_the_question() -> None:
    made = key()

    assert made.startswith("answer:farmer_a:")
    assert "договори" not in made


def test_parts_cannot_slide_into_each_other() -> None:
    assert key(model="a", prompt_version="bc") != key(model="ab", prompt_version="c")


# --- the fingerprint of the files an answer rests on


def test_a_new_or_changed_contract_changes_the_fingerprint(tmp_path: Path) -> None:
    folder = tmp_path / "farmer_a"
    folder.mkdir()
    (folder / "k_001.pdf").write_bytes(b"%PDF-1.7 one")
    before = grounds_fingerprint([folder])
    assert grounds_fingerprint([folder]) == before

    (folder / "k_002.pdf").write_bytes(b"%PDF-1.7 two")
    added = grounds_fingerprint([folder])
    assert added != before

    path = folder / "k_001.pdf"
    path.write_bytes(b"%PDF-1.7 one, amended")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert grounds_fingerprint([folder]) != added


def test_a_changed_playbook_or_rates_file_changes_the_fingerprint(tmp_path: Path) -> None:
    folder, rates = tmp_path / "farmer_a", tmp_path / "rates.yaml"
    folder.mkdir()
    rates.write_text("usd: 41.2\n", encoding="utf-8")
    before = grounds_fingerprint([folder, rates])

    rates.write_text("usd: 41.95\n", encoding="utf-8")

    assert grounds_fingerprint([folder, rates]) != before


def test_the_same_file_in_two_places_is_two_grounds(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "k.pdf").write_bytes(b"x")

    assert grounds_fingerprint([tmp_path / "a", tmp_path / "b"]) != grounds_fingerprint(
        [tmp_path / "b", tmp_path / "a"]
    )


def test_no_folder_has_a_fingerprint_too(tmp_path: Path) -> None:
    gone = tmp_path / "none"

    assert grounds_fingerprint([gone]) == grounds_fingerprint([gone])


def test_a_file_gone_mid_scan_is_left_out_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "k_001.pdf").write_bytes(b"one")
    (tmp_path / "gone.pdf").write_bytes(b"two")
    real_stat = Path.stat

    def stat(path: Path, *args: object, **kwargs: object) -> os.stat_result:
        if path.name == "gone.pdf":  # deleted between the folder listing and its stat
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", stat)
    scanned = grounds_fingerprint([tmp_path])
    monkeypatch.undo()
    (tmp_path / "gone.pdf").unlink()

    assert scanned == grounds_fingerprint([tmp_path])


# --- what is kept


def test_a_plain_answer_is_kept() -> None:
    assert cacheable(a_trace())
    assert cacheable(a_trace(tools=("list_contracts", "get_clause")))


@pytest.mark.parametrize(
    "trace",
    [
        a_trace(StopReason.ERROR, answer=None, error="APIConnectionError"),
        a_trace(StopReason.MAX_STEPS, answer="Встиг знайти лише частину."),
        a_trace(
            StopReason.AWAITING_CONFIRMATION,
            answer=None,
            awaiting=(
                PendingAction(call_id="r1", tool="save_reminder", tool_version="v1", arguments={}),
            ),
        ),
        *(a_trace(tools=("list_contracts", name)) for name in sorted(NOT_CACHED_TOOLS)),
    ],
    ids=["error", "partial", "awaiting", *sorted(NOT_CACHED_TOOLS)],
)
def test_errors_partial_answers_questions_and_memory_writes_are_never_kept(trace: Trace) -> None:
    assert not cacheable(trace)


async def test_a_kept_answer_is_read_back_masked_until_its_time(
    redis: fakeredis.FakeAsyncRedis,
) -> None:
    await keep(redis, key(), a_trace(), TTL_S, NOW)

    assert await read_cached(redis, key()) == CachedAnswer(
        answer=MASKED, request_id="r1", cached_at=NOW
    )
    assert 0 < await redis.ttl(key()) <= TTL_S


async def test_an_answer_that_may_not_be_kept_is_not(redis: fakeredis.FakeAsyncRedis) -> None:
    await keep(redis, key(), a_trace(StopReason.ERROR, answer=None, error="boom"), TTL_S, NOW)

    assert await redis.keys("*") == []


async def test_nothing_kept_is_a_miss(redis: fakeredis.FakeAsyncRedis) -> None:
    assert await read_cached(redis, key()) is None


async def test_a_broken_entry_is_a_miss(
    redis: fakeredis.FakeAsyncRedis, caplog: pytest.LogCaptureFixture
) -> None:
    await redis.set(key(), b"{not json")

    assert await read_cached(redis, key()) is None
    assert "broken" in caplog.text


async def test_a_redis_gone_is_a_miss_and_keeps_nothing(caplog: pytest.LogCaptureFixture) -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    async with fakeredis.FakeAsyncRedis(server=server) as gone:
        assert await read_cached(gone, key()) is None
        await keep(gone, key(), a_trace(), TTL_S, NOW)  # no exception: the farmer has the answer

    assert "cache" in caplog.text
