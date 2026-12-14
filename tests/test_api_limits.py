"""What one API key may ask (#50): requests per window and dollars per day, counted in Redis."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import fakeredis
import pytest

from src.agents.limits import Waiting
from src.api.config import RateLimit, ServiceConfig, load_service_config
from src.api.limits import charge, hold, over_budget, over_rate, spent_today, until_midnight

LIMIT = RateLimit(requests=10, window_s=60)
BUDGET_USD = 1.0
# 15 s into a minute window and 23:00 of a UTC day: the waits below are known
NOW = datetime(2026, 12, 5, 23, 0, 15, tzinfo=UTC)

pytestmark = pytest.mark.anyio


@pytest.fixture
async def redis() -> AsyncIterator[fakeredis.FakeAsyncRedis]:
    async with fakeredis.FakeAsyncRedis() as client:
        yield client


# --- requests per window


async def test_ten_requests_pass_and_the_eleventh_waits_for_the_next_window(
    redis: fakeredis.FakeAsyncRedis,
) -> None:
    passed = [await over_rate(redis, "key", LIMIT, NOW) for _ in range(10)]

    assert passed == [None] * 10
    assert await over_rate(redis, "key", LIMIT, NOW) == 45  # 60 - 15 s


async def test_the_next_window_starts_the_count_anew(redis: fakeredis.FakeAsyncRedis) -> None:
    for _ in range(11):
        await over_rate(redis, "key", LIMIT, NOW)

    assert await over_rate(redis, "key", LIMIT, NOW + timedelta(seconds=45)) is None


async def test_each_key_has_its_own_count(redis: fakeredis.FakeAsyncRedis) -> None:
    for _ in range(11):
        await over_rate(redis, "one", LIMIT, NOW)

    assert await over_rate(redis, "two", LIMIT, NOW) is None


async def test_a_count_expires_with_its_window(redis: fakeredis.FakeAsyncRedis) -> None:
    await over_rate(redis, "key", LIMIT, NOW)

    [name] = await redis.keys("rate:*")
    assert 0 < await redis.ttl(name) <= LIMIT.window_s


async def test_the_wait_is_at_least_a_second(redis: fakeredis.FakeAsyncRedis) -> None:
    almost_over = NOW.replace(second=59, microsecond=900_000)
    for _ in range(10):
        await over_rate(redis, "key", LIMIT, almost_over)

    assert await over_rate(redis, "key", LIMIT, almost_over) == 1


# --- dollars per day


async def test_a_key_within_its_budget_is_let_through(redis: fakeredis.FakeAsyncRedis) -> None:
    await charge(redis, "key", 0.4, NOW)

    assert await over_budget(redis, "key", BUDGET_USD, NOW) is None


async def test_a_spent_budget_waits_until_midnight(redis: fakeredis.FakeAsyncRedis) -> None:
    await charge(redis, "key", 0.6, NOW)
    await charge(redis, "key", 0.5, NOW)

    assert await over_budget(redis, "key", BUDGET_USD, NOW) == 3585  # 59 min 45 s
    assert await over_budget(redis, "other", BUDGET_USD, NOW) is None


async def test_the_next_day_has_a_new_budget(redis: fakeredis.FakeAsyncRedis) -> None:
    await charge(redis, "key", 2.0, NOW)

    assert await over_budget(redis, "key", BUDGET_USD, NOW + timedelta(hours=1)) is None


async def test_a_days_spending_expires_after_the_day(redis: fakeredis.FakeAsyncRedis) -> None:
    await charge(redis, "key", 0.1, NOW)

    [name] = await redis.keys("budget:*")
    assert until_midnight(NOW) < await redis.ttl(name) <= until_midnight(NOW) + 3600


async def test_a_free_request_writes_nothing(redis: fakeredis.FakeAsyncRedis) -> None:
    await charge(redis, "key", 0.0, NOW)

    assert await redis.keys("budget:*") == []


async def test_a_negative_amount_gives_back_what_was_held(
    redis: fakeredis.FakeAsyncRedis,
) -> None:
    await charge(redis, "key", 0.015, NOW)  # held before a run
    await charge(redis, "key", 0.0034 - 0.015, NOW)  # the run cost less

    [name] = await redis.keys("budget:*")
    assert float(await redis.get(name)) == pytest.approx(0.0034)


# --- a run's hold: checked and held at once (#69)


async def test_a_hold_within_the_budget_is_kept(redis: fakeredis.FakeAsyncRedis) -> None:
    await charge(redis, "key", 0.4, NOW)

    assert await hold(redis, "key", 0.12, BUDGET_USD, NOW) is None
    assert await spent_today(redis, "key", NOW) == pytest.approx(0.52)


async def test_a_hold_on_a_spent_budget_is_refused_and_leaves_nothing(
    redis: fakeredis.FakeAsyncRedis,
) -> None:
    await charge(redis, "key", 1.0, NOW)

    assert await hold(redis, "key", 0.12, BUDGET_USD, NOW) == 3585  # 59 min 45 s
    assert await spent_today(redis, "key", NOW) == pytest.approx(1.0)


async def test_the_last_hold_under_the_budget_may_end_past_it(
    redis: fakeredis.FakeAsyncRedis,
) -> None:
    await charge(redis, "key", 0.95, NOW)

    assert await hold(redis, "key", 0.12, BUDGET_USD, NOW) is None
    assert await spent_today(redis, "key", NOW) == pytest.approx(1.07)


async def test_holds_at_once_near_the_budget_let_only_one_run_through(
    redis: fakeredis.FakeAsyncRedis,
) -> None:
    await charge(redis, "key", 0.95, NOW)

    waits = await asyncio.gather(*(hold(redis, "key", 0.12, BUDGET_USD, NOW) for _ in range(10)))

    assert waits.count(None) == 1
    assert await spent_today(redis, "key", NOW) == pytest.approx(1.07)


async def test_a_hold_gives_the_days_counter_its_expiry(redis: fakeredis.FakeAsyncRedis) -> None:
    await hold(redis, "key", 0.12, BUDGET_USD, NOW)

    [name] = await redis.keys("budget:*")
    assert until_midnight(NOW) < await redis.ttl(name) <= until_midnight(NOW) + 3600


def test_the_day_is_the_utc_day_whatever_the_clock_zone() -> None:
    kyiv = NOW.astimezone(timezone(timedelta(hours=2)))  # 01:00:15 of the next local day

    assert until_midnight(kyiv) == until_midnight(NOW) == 3585


# --- configs/service.yaml


def test_the_service_config_of_the_repo_loads() -> None:
    config = load_service_config()

    assert config.rate_limit == LIMIT
    assert config.daily_budget_usd > 0
    assert config.cache_ttl_s > 0
    assert isinstance(config.waiting, Waiting)
    assert config.unavailable_retry_s > 0


def test_a_broken_service_config_names_its_file(tmp_path: Path) -> None:
    path = tmp_path / "service.yaml"
    path.write_text("rate_limit: {requests: 0, window_s: 60}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="service.yaml"):
        load_service_config(path)


def test_a_service_config_takes_no_unknown_field() -> None:
    with pytest.raises(ValueError):
        ServiceConfig.model_validate(
            {
                "rate_limit": {"requests": 1, "window_s": 1},
                "daily_budget_usd": 1,
                "cache_ttl_s": 1,
                "waiting": {"ttl_s": 1, "max_threads": 1},
                "cache_errors": True,
            }
        )
