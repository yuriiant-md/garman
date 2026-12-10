"""A contract the farmer uploads (#55): checked, saved beside the shelf, read in the background.

POST /contracts saves the file as <farmer>/.<contract_id>.pdf.part and answers 202 at once. The
leading dot keeps it off the shelf: ContractShelf lists only names of ID_PATTERN, so the agent
never sees a contract half written or not checked yet. It is saved before the 202, not in the
job: FastAPI closes the request's UploadFile once the reply is sent. Its size and its key are
told before the body is read (body_limit.py).

The job is a FastAPI BackgroundTask: it runs in the same process, after the reply. It reads the
PDF in a worker thread (pymupdf is CPU work: on the event loop it would stall every other
farmer's stream) as the `contracts` server will read it: masked, cleaned, cut into clauses. A PDF
the shelf could not cite fails the job with a reason the farmer can act on: no text (a scan),
no numbered clause (not a contract), or a file pymupdf cannot open; the log gets the class of
that error, never the path or the text. Any other error is a bug: the job fails with a plain
"try again", and the log gets its traceback. A PDF that passes is filed as <contract_id>.pdf
with os.link, which never replaces a file: a contract filed meanwhile under the same id stays.
Beside it goes the marker .<contract_id>.uploaded (#76): compose runs setup_farmers on every
`up`, on this same folder, and the marker tells it the PDF is the farmer's, not a stale one.

A part with no job to end it (the request broke off after the file was saved, or the reply was
never sent, so its BackgroundTask never ran) would hold the id with a 409. The upload's route
removes its part when it fails after saving it; a part older than STALE_PART_S, which no job
takes that long to read, is removed by the next upload of the same id.

A restart: a job's work dies with its process. recover_after_restart, at the start, ends every
job not finished: `done` when its contract is on the shelf (only the job's last save failed, or
it was killed between the link and the marker; the marker is written then), else `lost`. Then
it removes every part left, as no job of the new process has begun yet.
"""

import asyncio
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, NamedTuple

import pymupdf
from fastapi import HTTPException, UploadFile, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.api.jobs import Job, JobStage, JobStatus, active_jobs, save_job
from src.documents.contract import NoTextError, contract_clauses, read_contract
from src.documents.masking import FarmerIdentity
from src.rag.structure import CLAUSE_REF
from src.servers.contract_access import PDF_SUFFIX, upload_marker

# A contract of 100 text pages is under 2 MB; 20 MB leaves room for one with images in it
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
FORM_OVERHEAD_BYTES = 64 * 1024  # the form around the file: its boundaries and contract_id
PDF_MAGIC = b"%PDF-"  # the first bytes of every PDF: a photo or a .docx is a 415 at once
PART_PREFIX, PART_SUFFIX = ".", ".pdf.part"
COPY_CHUNK = 1024 * 1024
# A job reads its PDF in about a second; a part 5 minutes old has no job left to end it
STALE_PART_S = 300
# pymupdf's own errors for a file it cannot open as a PDF; their text names the path
UNREADABLE_PDF = (pymupdf.FileDataError, pymupdf.EmptyFileError, pymupdf.mupdf.FzErrorBase)

# what the farmer reads in the job
NO_TEXT_MESSAGE = "У PDF немає тексту: схоже, це скан. Надішліть PDF, у якому текст можна виділити."
NO_CLAUSES_MESSAGE = (
    "У документі немає жодного пронумерованого пункту (1.1, 2.3 …): схоже, це не договір."
)
BAD_PDF_MESSAGE = "Файл не відкривається як PDF: можливо, він пошкоджений."
TAKEN_MESSAGE = "Договір з таким номером уже є. Завантажте цей під іншим номером."
FAILED_MESSAGE = "Договір не вдалося обробити. Спробуйте ще раз за хвилину."
LOST_MESSAGE = "Сервіс перезапустився, поки договір оброблявся. Завантажте його ще раз."

logger = logging.getLogger(__name__)


class Reading(NamedTuple):
    pages: int  # with text
    clauses: int  # numbered, as get_clause finds them


class NoClausesError(ValueError):
    """A PDF with text, but no numbered clause an answer could cite."""


class TooLargeError(ValueError):
    """A file over MAX_UPLOAD_BYTES."""


def part_path(folder: Path, contract_id: str) -> Path:
    """Where an upload waits until it is read: beside the shelf, off its list."""
    return folder / f"{PART_PREFIX}{contract_id}{PART_SUFFIX}"


def on_shelf(folder: Path, contract_id: str) -> bool:
    """The contract is there as a PDF or as page photos (a link, even a broken one, counts)."""
    forms = (folder / f"{contract_id}{PDF_SUFFIX}", folder / contract_id)
    return any(os.path.lexists(path) for path in forms)


async def receive_upload(
    upload: UploadFile, folder: Path, contract_id: str, max_bytes: int
) -> None:
    """The upload saved as the contract's part, or the HTTP error that refuses it."""
    if await upload.read(len(PDF_MAGIC)) != PDF_MAGIC:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "send the contract as a PDF")
    await upload.seek(0)
    if on_shelf(folder, contract_id):
        raise HTTPException(status.HTTP_409_CONFLICT, f"contract {contract_id} is already there")
    part = part_path(folder, contract_id)
    await asyncio.to_thread(clear_stale_part, part, STALE_PART_S)
    try:
        await asyncio.to_thread(save_part, upload.file, part, max_bytes)
    except FileExistsError:  # another upload's part: not ours to remove
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"contract {contract_id} is being uploaded"
        ) from None
    except TooLargeError:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"a contract is at most {max_bytes} bytes"
        ) from None
    except BaseException:  # cancelled mid-copy: the thread may write on, but the name goes now
        part.unlink(missing_ok=True)
        raise


def clear_stale_part(part: Path, max_age_s: float) -> None:
    """Remove the part when it is older than max_age_s: no job is left to end it."""
    try:
        age_s = time.time() - part.stat().st_mtime
    except FileNotFoundError:
        return
    if age_s > max_age_s:
        logger.warning("a part %.0f s old removed: its upload broke off", age_s)
        part.unlink(missing_ok=True)


def save_part(source: BinaryIO, part: Path, max_bytes: int) -> None:
    """The file copied to `part`, created only if there is none: a second upload of the same
    contract meanwhile is a FileExistsError, and its part is not touched."""
    out = part.open("xb")
    try:
        with out:
            written = 0
            while chunk := source.read(COPY_CHUNK):
                written += len(chunk)
                if written > max_bytes:
                    raise TooLargeError(f"over {max_bytes} bytes")
                out.write(chunk)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def read_upload(part: Path, contract_id: str, identity: FarmerIdentity) -> Reading:
    """The part read as the shelf will read it; a PDF it could not cite raises."""
    document = read_contract(part, doc_id=contract_id, identity=identity)
    clauses = sum(
        1
        for unit in contract_clauses(document)
        if unit.ref is not None and unit.ref.startswith(CLAUSE_REF)
    )
    if not clauses:
        raise NoClausesError(f"{contract_id}: no numbered clause")
    return Reading(pages=len(document.parts), clauses=clauses)


def file_contract(part: Path, target: Path, contract_id: str) -> None:
    """The part on the shelf under its name, marked as the farmer's upload; FileExistsError
    when one is there already. The marker comes after the link, so it never marks a PDF filed
    by someone else; a marker that cannot be written takes the link back off the shelf, as an
    unmarked upload would stop the next setup_farmers."""
    os.link(part, target)
    try:
        upload_marker(target.parent, contract_id).touch()
    except BaseException:
        target.unlink(missing_ok=True)  # our own link, made just above
        raise
    part.unlink()


async def run_upload(
    redis: Redis,
    job: Job,
    folder: Path,
    ttl_s: int,
    *,
    clock: Callable[[], datetime],
    read: Callable[[Path], Reading],
) -> None:
    """The job of one upload, from received to done or failed; it never raises, so that no
    job stays `running` while nothing runs it."""
    part = part_path(folder, job.contract_id)
    running = job.moved(clock(), status=JobStatus.RUNNING, stage=JobStage.READING)
    try:
        await save_job(redis, running, ttl_s)
        reading = await asyncio.to_thread(read, part)
        target = folder / f"{job.contract_id}{PDF_SUFFIX}"
        await asyncio.to_thread(file_contract, part, target, job.contract_id)
    # every failure ends the job, or it would read `running` with nothing running it; _why
    # logs an unexpected one with its traceback
    except Exception as error:  # noqa: BLE001
        ended = running.moved(clock(), status=JobStatus.FAILED, message=_why(error, job))
        await asyncio.to_thread(part.unlink, missing_ok=True)
    else:
        ended = running.moved(
            clock(),
            status=JobStatus.DONE,
            stage=JobStage.FILED,
            pages=reading.pages,
            clauses=reading.clauses,
        )
    try:
        await save_job(redis, ended, ttl_s)
    except RedisError:  # `running` until the next restart, which reads the shelf (below)
        logger.exception("job %s ended %s, but its status is not saved", job.job_id, ended.status)


def _why(error: Exception, job: Job) -> str:
    """The farmer's reason for a failed job. A known one is logged by its class only: pymupdf's
    text names the path on the server, and the farmer's text is no business of the log."""
    known = (
        (NoTextError, NO_TEXT_MESSAGE),
        (NoClausesError, NO_CLAUSES_MESSAGE),
        (FileExistsError, TAKEN_MESSAGE),
        (UNREADABLE_PDF, BAD_PDF_MESSAGE),
    )
    for kinds, message in known:
        if isinstance(error, kinds):
            logger.info("job %s of %s failed: %s", job.job_id, job.farmer, type(error).__name__)
            return message
    # a bug: the whole traceback, in the server's log only (called inside run_upload's except)
    logger.exception("job %s of %s failed", job.job_id, job.farmer)
    return FAILED_MESSAGE


async def recover_after_restart(
    redis: Redis, root: Path, ttl_s: int, now: datetime
) -> tuple[Job, ...]:
    """At the start: the jobs not finished ended, the parts left removed; the lost ones back."""
    unfinished = await active_jobs(redis)
    filed = await asyncio.to_thread(_filed, root, unfinished)
    ended = tuple(
        job.moved(now, status=JobStatus.DONE, stage=JobStage.FILED)
        if job.job_id in filed
        else job.moved(now, status=JobStatus.LOST, message=LOST_MESSAGE)
        for job in unfinished
    )
    for job in ended:
        await save_job(redis, job, ttl_s)
    await asyncio.to_thread(_remove_parts, root)
    return tuple(job for job in ended if job.status is JobStatus.LOST)


def _filed(root: Path, jobs: tuple[Job, ...]) -> frozenset[str]:
    """The jobs whose contract got on the shelf: its part gone (only the last save failed), or
    still there as the same file (killed between the link and the marker). The marker is
    written for each, so the next setup_farmers keeps the PDF (#76). A job is made only when
    its id was free, so the PDF there is the job's own."""
    filed = set()
    for job in jobs:
        folder = root / job.farmer
        target = folder / f"{job.contract_id}{PDF_SUFFIX}"
        part = part_path(folder, job.contract_id)
        if not target.is_file() or (part.exists() and not os.path.samefile(part, target)):
            continue
        upload_marker(folder, job.contract_id).touch()
        filed.add(job.job_id)
    return frozenset(filed)


def _remove_parts(root: Path) -> None:
    if not root.is_dir():
        return
    for folder in root.iterdir():
        if folder.is_dir():
            for part in folder.glob(f"{PART_PREFIX}*{PART_SUFFIX}"):
                part.unlink(missing_ok=True)
