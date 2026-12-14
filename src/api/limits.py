"""What one API key may ask (#50), counted in Redis: requests per window, dollars per day.

Requests: a fixed window. The window's counter is raised and given its expiry in one MULTI
transaction, so a counter never stays without an expiry (a crash between INCR and EXPIRE would
leave one that counts forever). Past the limit the answer is the seconds left in the window, for
Retry-After. A fixed window lets up to twice the limit through around a window's edge; for 10
requests a minute that is fine, and it is one counter per key.

Dollars: the key's counter of the UTC day, with INCRBYFLOAT. A run holds the most it may cost
before it starts, and gives back the rest when its real cost (the trace) is known (app.py).
The hold is the check (#69): `hold` adds the amount first and reads the sum INCRBYFLOAT returns.
Redis runs one command at a time, so each of the runs asked at once gets a sum of its own: the
one whose sum before it was under the budget runs, every other gives its amount back and waits.
A hold given back a moment later may refuse a run that would have fit: never one too many.
The last run let in may end past the budget, by about its hold. `over_budget` only reads the
counter: the door that refuses a request when the day is already spent.

Money and time are counted here in Python, never by the model. The `now` is always given, so
the tests need no waiting.
"""

from datetime import UTC, datetime, timedelta
from math import ceil

import anyio
from redis.asyncio import Redis

from src.api.config import RateLimit

DAY_EXPIRY_MARGIN_S = 3600  # a day's counter outlives the day a little: clocks drift


async def over_rate(redis: Redis, key_id: str, limit: RateLimit, now: datetime) -> int | None:
    """Count one request of the key; None while within the limit, else the seconds to wait."""
    at = now.timestamp()
    window = int(at // limit.window_s)
    name = f"rate:{key_id}:{window}"
    async with redis.pipeline(transaction=True) as pipe:
        pipe.incr(name)
        pipe.expire(name, limit.window_s)
        count, _ = await pipe.execute()
    if count <= limit.requests:
        return None
    return max(1, ceil((window + 1) * limit.window_s - at))


async def over_budget(redis: Redis, key_id: str, budget_usd: float, now: datetime) -> int | None:
    """None while the key has spent less than its daily budget, else the seconds to midnight."""
    if await spent_today(redis, key_id, now) < budget_usd:
        return None
    return until_midnight(now)


async def hold(
    redis: Redis, key_id: str, amount_usd: float, budget_usd: float, now: datetime
) -> int | None:
    """Hold `amount_usd` of the key's day: None once held, else the seconds to midnight, with
    nothing held. Checked and held in one command, so runs at once cannot all slip under."""
    after = await _add(redis, _day_counter(key_id, now), amount_usd, now)
    if after - amount_usd < budget_usd:
        return None
    with anyio.CancelScope(shield=True):  # a farmer leaving now must not leave the amount held
        await charge(redis, key_id, -amount_usd, now)
    return until_midnight(now)


async def spent_today(redis: Redis, key_id: str, now: datetime) -> float:
    """What the key has spent (and holds) in the UTC day of `now`, USD."""
    spent = await redis.get(_day_counter(key_id, now))
    return 0.0 if spent is None else float(spent)


async def charge(redis: Redis, key_id: str, amount_usd: float, now: datetime) -> None:
    """Add `amount_usd` to the key's day of `now`; a negative one gives a held part back,
    zero writes nothing. Give back with the `now` of the hold: the same day's counter."""
    if amount_usd == 0:
        return
    await _add(redis, _day_counter(key_id, now), amount_usd, now)


async def _add(redis: Redis, name: str, amount_usd: float, now: datetime) -> float:
    """Add to a day's counter and give it its expiry in one MULTI; the counter's new sum."""
    async with redis.pipeline(transaction=True) as pipe:
        pipe.incrbyfloat(name, amount_usd)
        pipe.expire(name, until_midnight(now) + DAY_EXPIRY_MARGIN_S)
        after, _ = await pipe.execute()
    return float(after)


def until_midnight(now: datetime) -> int:
    """Whole seconds to the next UTC midnight, at least one."""
    utc = now.astimezone(UTC)
    midnight = datetime.combine(utc.date() + timedelta(days=1), datetime.min.time(), UTC)
    return max(1, ceil((midnight - utc).total_seconds()))


def _day_counter(key_id: str, now: datetime) -> str:
    return f"budget:{key_id}:{now.astimezone(UTC):%Y-%m-%d}"
