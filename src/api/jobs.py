"""A contract upload's job (#55): its status in Redis, which GET /jobs/{id} reads.

A job is one JSON value under garman:job:<id>, kept `job_ttl_s` (configs/service.yaml) after
its last change: the farmer polls it for a minute, the key need not stay for good. A job not
finished is also in the set garman:jobs:active, so that a restart can find it and mark it lost
(uploads.recover_after_restart): the work of a BackgroundTask dies with its process.

One process serves (make serve; compose runs one api): a second one starting would mark the
first one's jobs lost. A queue with workers of its own (arq, Celery) would keep them; the README
says why the service does without one.
"""

import logging
from datetime import datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis

from src.servers.contract_access import ID_PATTERN

JOB_KEY_PREFIX = "garman:job:"
ACTIVE_JOBS = "garman:jobs:active"
JOB_ID_PATTERN = r"[0-9a-f]{32}"  # uuid4().hex: not a counter, so no one guesses the next

logger = logging.getLogger(__name__)


class JobStatus(StrEnum):
    QUEUED = "queued"  # received; the work starts once the 202 is sent
    RUNNING = "running"
    DONE = "done"  # the contract is on the farmer's shelf
    FAILED = "failed"  # `message` says why
    LOST = "lost"  # the service restarted before the job ended

    @property
    def finished(self) -> bool:
        return self in {JobStatus.DONE, JobStatus.FAILED, JobStatus.LOST}


class JobStage(StrEnum):
    """The progress: how far the work got, whatever the status."""

    RECEIVED = "received"  # the file saved beside the shelf, not read yet
    READING = "reading"  # the PDF read, masked and cut into clauses, as the shelf will
    FILED = "filed"  # on the shelf: the agent sees it from the next question


class Job(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str = Field(pattern=rf"^{JOB_ID_PATTERN}$")
    # whose job: another farmer's is a 404, as an unknown one. Both build paths at a restart
    # (uploads.recover_after_restart): a value read from Redis is checked as the route's was
    farmer: str = Field(pattern=rf"^{ID_PATTERN}$")
    contract_id: str = Field(pattern=rf"^{ID_PATTERN}$")
    status: JobStatus
    stage: JobStage
    created_at: datetime
    updated_at: datetime
    pages: int | None = Field(default=None, ge=0)  # the pages with text, once read
    clauses: int | None = Field(default=None, ge=0)  # the numbered clauses an answer can cite
    message: str | None = None  # for the farmer: why it failed or was lost

    def moved(self, now: datetime, **changes: object) -> Self:
        """A copy at a later point of the work; the job itself never changes."""
        return self.model_validate({**self.model_dump(), **changes, "updated_at": now})


def job_key(job_id: str) -> str:
    return f"{JOB_KEY_PREFIX}{job_id}"


async def save_job(redis: Redis, job: Job, ttl_s: int) -> None:
    """The job as it is now, and in the active set until it is finished: both or neither."""
    async with redis.pipeline(transaction=True) as pipe:
        pipe.set(job_key(job.job_id), job.model_dump_json(), ex=ttl_s)
        if job.status.finished:
            pipe.srem(ACTIVE_JOBS, job.job_id)
        else:
            pipe.sadd(ACTIVE_JOBS, job.job_id)
        await pipe.execute()


async def read_job(redis: Redis, job_id: str) -> Job | None:
    """The job, or None when there is none (or its TTL ran out). A value that is not a job is
    told in the log and read as none: Redis is ours, but a broken value must not be a 500."""
    raw = await redis.get(job_key(job_id))
    if raw is None:
        return None
    try:
        return Job.model_validate_json(raw)
    except ValidationError:
        logger.warning("job %s in Redis is not a job; read as none", job_id)
        return None


async def active_jobs(redis: Redis) -> tuple[Job, ...]:
    """The jobs not finished; an id whose job is gone (its TTL ran out) leaves the set."""
    members = await redis.smembers(ACTIVE_JOBS)
    # bytes from the service's client; str from one made with decode_responses
    ids = sorted(m.decode() if isinstance(m, bytes) else m for m in members)
    jobs, gone = [], []
    for job_id in ids:
        job = await read_job(redis, job_id)
        if job is None or job.status.finished:
            gone.append(job_id)
        else:
            jobs.append(job)
    if gone:
        await redis.srem(ACTIVE_JOBS, *gone)
    return tuple(jobs)
