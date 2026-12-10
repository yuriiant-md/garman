"""The answer cache (#50): the same question on the same grounds is answered once.

The key is a sha256 of everything an answer rests on: the model, the agent prompt's version,
the farmer, a fingerprint of the files the tools read (the farmer's contracts, playbook and the
rates of the calculators), the farmer's profile and corrections the run reads
(conversation.memory_context), the UTC day (the calculators take today's date), and the
question with its case, spaces and end mark dropped. Change any of them and the old answer is
simply never read again; it expires by its TTL. So a new contract needs no clean-up: the
fingerprint changes, and so does every key. Not in the key: the law corpus in Qdrant, changed
only by a new index; the day in the key bounds such an answer to its day.

Never kept:
- an error, or a partial answer a limit cut short: the next try may well answer;
- a run waiting for the farmer's yes, and /confirm: they act, they do not only tell;
- a run that wrote to the farmer's memory or outbox (NOT_CACHED_TOOLS): served from the cache,
  the next question would answer as if it had saved the fact or the reminder, and save nothing.

The answer is kept masked, with tags in place of the farmer's details; the farmer's text comes
back only when it is served (unmask). The cache only saves money: when Redis fails, a read is a
miss and a write is skipped, with the error in the log, and the farmer still gets the answer.
Two equal questions at once both miss and both run (no lock): rare for one farmer, and each run
is paid by its own key.
"""

import hashlib
import json
import logging
import re
import stat
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.agents.limits import StopReason
from src.agents.trace import Trace

# the tools that write: to the profile (profile_tool.py) or a reminder (reminder_tool.py)
NOT_CACHED_TOOLS = frozenset({"remember_fact", "forget_fact", "save_reminder"})
SPACES = re.compile(r"\s+")
END_MARKS = "?!.…"

logger = logging.getLogger(__name__)


class CachedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str  # masked: the farmer's details as tags
    request_id: str  # of the run that made it, to find its trace
    cached_at: datetime


def normalized(question: str) -> str:
    return SPACES.sub(" ", question.casefold()).strip().rstrip(END_MARKS).strip()


def answer_key(
    *,
    model: str,
    prompt_version: str,
    farmer: str,
    grounds: str,
    memory: str | None,
    day: date,
    question: str,
) -> str:
    """`answer:<farmer>:<sha256>`: the farmer in the clear, so their entries can be found;
    the question only hashed, as the farmer's words stay out of Redis's key list. `grounds` is
    grounds_fingerprint() of the files the tools read."""
    # a JSON list, not a joined string: "a"+"bc" and "ab"+"c" stay two keys
    parts = [model, prompt_version, farmer, grounds, memory, day.isoformat(), normalized(question)]
    digest = hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()
    return f"answer:{farmer}:{digest}"


def grounds_fingerprint(paths: Sequence[Path]) -> str:
    """A sha256 of every file at `paths`, in their order (a folder: each file under it): its
    path, size and change time. A stat per file, no reading: cheap on every request."""
    return hashlib.sha256(json.dumps([_stats(path) for path in paths]).encode()).hexdigest()


def _stats(root: Path) -> list[tuple[str, int, int]]:
    """(path, size, change time) of each file at `root`, sorted; none for a missing root. A
    file gone between the listing and its stat is left out: the folder changed, and so does
    the fingerprint, but the request goes on."""
    paths = sorted(root.rglob("*")) if root.is_dir() else [root]
    found = []
    for path in paths:
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            found.append((str(path.relative_to(root.parent)), info.st_size, info.st_mtime_ns))
    return found


def cacheable(trace: Trace) -> bool:
    """A final answer of a run that wrote nothing: see the module's docstring."""
    if trace.stop_reason != StopReason.ANSWERED or trace.answer is None or trace.error:
        return False
    called = {call.name for step in trace.steps for call in step.tool_calls}
    return not called & NOT_CACHED_TOOLS


async def read_cached(redis: Redis, key: str) -> CachedAnswer | None:
    try:
        raw = await redis.get(key)
    except RedisError as error:
        logger.error("answer cache not read: %s: %s", type(error).__name__, error)
        return None
    if raw is None:
        return None
    try:
        return CachedAnswer.model_validate_json(raw)
    except ValidationError as error:
        logger.warning("broken answer cache entry %s: %s", key, error)
        return None


async def keep(redis: Redis, key: str, trace: Trace, ttl_s: int, now: datetime) -> None:
    """Keep the trace's answer for `ttl_s`, if it may be kept at all."""
    if not cacheable(trace) or trace.answer is None:
        return
    entry = CachedAnswer(answer=trace.answer, request_id=trace.request_id, cached_at=now)
    try:
        await redis.set(key, entry.model_dump_json(), ex=ttl_s)
    except RedisError as error:
        logger.error("answer cache not written: %s: %s", type(error).__name__, error)
