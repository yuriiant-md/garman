"""The limits and the cache on a real Redis (#51): what fakeredis could get wrong.

The other tests of limits.py and cache.py run on fakeredis. Here the same calls go to a real
server: MULTI with EXPIRE, INCRBYFLOAT, SET with EX, and the expiries Redis really gives.

GARMAN_TEST_REDIS_URL names the Redis: CI starts one as a service container and fails these
tests without the URL; on a laptop they are skipped without it, and `make test-redis` runs them on
the Redis of `make redis`.
Each test writes only keys with its own random id and deletes them after, so even a Redis in use
keeps its data; no FLUSHDB.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from redis.asyncio import Redis

from src.api.cache import keep, read_cached
from src.api.config import RateLimit
from src.api.limits import (
    DAY_EXPIRY_MARGIN_S,
    charge,
    hold,
    over_budget,
    over_rate,
    until_midnight,
)
from tests.test_api_cache import MASKED, a_trace

REDIS_URL = os.environ.get("GARMAN_TEST_REDIS_URL", "")
LIMIT = RateLimit(requests=10, window_s=60)
NOW = datetime(2026, 12, 5, 23, 0, 15, tzinfo=UTC)  # 15 s into a window, an hour to midnight
HOLD_USD = 0.015  # the agent's max_cost_usd, as app.py holds it
TTL_S = 600

IN_CI = os.environ.get("CI") == "true"  # GitHub Actions sets it

pytestmark = pytest.mark.anyio


@pytest.fixture
def key_id() -> str:
    return f"it-{uuid.uuid4().hex}"


@pytest.fixture
async def redis(key_id: str) -> AsyncIterator[Redis]:
    if not REDIS_URL:
        # in CI a lost URL would turn the only real-Redis check into a quiet skip
        if IN_CI:
            pytest.fail("GARMAN_TEST_REDIS_URL is not set: CI must test on its real Redis")
        pytest.skip("GARMAN_TEST_REDIS_URL is not set")
    client = Redis.from_url(REDIS_URL)
    try:
        await client.ping()  # a Redis that is down fails here, with nothing to clean
        try:
            yield client
        finally:
            names = [name async for name in client.scan_iter(match=f"*{key_id}*")]
            if names:
                await client.delete(*names)
    finally:
        await client.aclose()


async def test_the_eleventh_request_waits_and_the_window_expires(redis: Redis, key_id: str) -> None:
    passed = [await over_rate(redis, key_id, LIMIT, NOW) for _ in range(10)]

    assert passed == [None] * 10
    assert await over_rate(redis, key_id, LIMIT, NOW) == 45  # 60 - 15 s
    [name] = [name async for name in redis.scan_iter(match=f"rate:{key_id}:*")]
    assert 0 < await redis.ttl(name) <= LIMIT.window_s  # MULTI gave the counter its expiry


async def test_a_hold_given_back_leaves_the_real_cost_and_the_day_expires(
    redis: Redis, key_id: str
) -> None:
    await charge(redis, key_id, HOLD_USD, NOW)
    await charge(redis, key_id, 0.0034 - HOLD_USD, NOW)  # the run cost less than its hold

    [name] = [name async for name in redis.scan_iter(match=f"budget:{key_id}:*")]
    assert float(await redis.get(name)) == pytest.approx(0.0034)
    assert 0 < await redis.ttl(name) <= until_midnight(NOW) + DAY_EXPIRY_MARGIN_S


async def test_a_spent_budget_waits_until_midnight(redis: Redis, key_id: str) -> None:
    assert await over_budget(redis, key_id, 1.0, NOW) is None

    await charge(redis, key_id, 1.0, NOW)

    assert await over_budget(redis, key_id, 1.0, NOW) == 3585  # 23:00:15 to 00:00


async def test_holds_at_once_near_the_budget_let_only_one_run_through(
    redis: Redis, key_id: str
) -> None:
    # each on its own connection of the pool: the server, not the client, puts them in order
    await charge(redis, key_id, 0.95, NOW)

    waits = await asyncio.gather(*(hold(redis, key_id, 0.12, 1.0, NOW) for _ in range(10)))

    assert waits.count(None) == 1
    [name] = [name async for name in redis.scan_iter(match=f"budget:{key_id}:*")]
    assert float(await redis.get(name)) == pytest.approx(1.07)


async def test_a_kept_answer_is_read_back_and_expires(redis: Redis, key_id: str) -> None:
    name = f"answer:{key_id}"

    await keep(redis, name, a_trace(), TTL_S, NOW)
    cached = await read_cached(redis, name)

    assert cached is not None
    assert cached.answer == MASKED
    assert cached.cached_at == NOW
    assert 0 < await redis.ttl(name) <= TTL_S
