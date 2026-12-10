"""A contract uploaded in the background (#55): POST /contracts → 202 + job, GET /jobs/{id};
a fake model and Redis, real PDFs made by pymupdf, no network."""

import asyncio
import logging
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import fakeredis
import httpx
import pymupdf
import pytest
from redis.exceptions import RedisError

from src.api.config import RateLimit
from src.api.jobs import Job, JobStage, JobStatus, read_job, save_job
from src.api.service import FarmerDesk
from src.api.uploads import (
    BAD_PDF_MESSAGE,
    FAILED_MESSAGE,
    FORM_OVERHEAD_BYTES,
    LOST_MESSAGE,
    NO_CLAUSES_MESSAGE,
    NO_TEXT_MESSAGE,
    STALE_PART_S,
    TAKEN_MESSAGE,
    Reading,
    part_path,
    read_upload,
    recover_after_restart,
    run_upload,
)
from src.servers.contract_access import upload_marker
from tests.agent_fixtures import FakeModel, turn
from tests.test_api import CONFIG, IDENTITY, KEY_B, make_desk, serve

TWO_CLAUSES = "1.1. Price is fixed.\n1.2. Delivery by truck."
AT = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
TTL_S = 3600

pytestmark = pytest.mark.anyio


def pdf_bytes(*pages: str) -> bytes:
    with pymupdf.open() as doc:
        for text in pages:
            doc.new_page().insert_text((72, 72), text)
        return doc.tobytes()


def desk_with_folder(tmp_path: Path, farmer: str = "farmer_a") -> FarmerDesk:
    desk = make_desk(FakeModel(turn("ok")), tmp_path, farmer=farmer)
    desk.contracts.mkdir(parents=True)
    return desk


async def upload(
    client: httpx.AsyncClient, content: bytes, contract_id: str = "k_002"
) -> httpx.Response:
    files = {"file": ("Договір (1).pdf", content, "application/pdf")}
    return await client.post("/contracts", files=files, data={"contract_id": contract_id})


def a_job(status: JobStatus, stage: JobStage, job_id: str = "a" * 32) -> Job:
    return Job(
        job_id=job_id,
        farmer="farmer_a",
        contract_id="k_002",
        status=status,
        stage=stage,
        created_at=AT,
        updated_at=AT,
    )


def shelf_with_part(tmp_path: Path, content: bytes = b"%PDF-1.7") -> Path:
    """farmer_a's folder with k_002 received, not read yet."""
    folder = tmp_path / "farmer_a"
    folder.mkdir()
    part_path(folder, "k_002").write_bytes(content)
    return folder


# --- POST /contracts → 202, then GET /jobs/{id}


async def test_an_upload_is_a_202_with_a_job_that_ends_done_and_the_contract_on_the_shelf(
    tmp_path: Path,
) -> None:
    desk = desk_with_folder(tmp_path)
    content = pdf_bytes(TWO_CLAUSES)  # each PDF made gets an id and a date of its own
    async with serve(("farmer_a", desk)) as client:
        accepted = await upload(client, content)
        job_id = accepted.json()["job_id"]
        job = (await client.get(f"/jobs/{job_id}")).json()
        listed = await client.get("/contracts")

    assert accepted.status_code == 202
    assert accepted.headers["Location"] == f"/jobs/{job_id}"
    assert accepted.json()["status"] == "queued"
    assert job["status"] == "done"
    assert job["stage"] == "filed"
    assert job["contract_id"] == "k_002"
    assert (job["pages"], job["clauses"]) == (1, 2)
    assert job["message"] is None
    assert "farmer" not in job  # the key names the farmer: the job's answer never does
    assert (desk.contracts / "k_002.pdf").read_bytes() == content
    assert not part_path(desk.contracts, "k_002").exists()
    # setup_farmers keeps an uploaded PDF by its marker (#76); the shelf does not list the marker
    assert upload_marker(desk.contracts, "k_002").is_file()
    assert [c["contract_id"] for c in listed.json()["contracts"]] == ["k_002"]


async def test_a_job_goes_queued_then_running_while_the_pdf_is_read_then_done(
    tmp_path: Path,
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    folder = shelf_with_part(tmp_path, pdf_bytes(TWO_CLAUSES))
    job = a_job(JobStatus.QUEUED, JobStage.RECEIVED)
    await save_job(redis, job, TTL_S)
    reading, release = threading.Event(), threading.Event()

    def slow_read(path: Path) -> Reading:  # in a worker thread, as the real one is
        reading.set()
        release.wait(timeout=5)
        return Reading(pages=1, clauses=2)

    task = asyncio.create_task(
        run_upload(redis, job, folder, TTL_S, clock=lambda: AT, read=slow_read)
    )
    await asyncio.to_thread(reading.wait, 5)
    seen = await read_job(redis, job.job_id)
    release.set()
    await task
    done = await read_job(redis, job.job_id)

    assert seen is not None and (seen.status, seen.stage) == (JobStatus.RUNNING, JobStage.READING)
    assert done is not None and (done.status, done.stage) == (JobStatus.DONE, JobStage.FILED)
    assert (done.pages, done.clauses) == (1, 2)
    assert (folder / "k_002.pdf").is_file()


async def test_the_pdf_is_read_off_the_event_loop(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    folder = shelf_with_part(tmp_path)
    loop_thread = threading.get_ident()
    threads = []

    def read(path: Path) -> Reading:
        threads.append(threading.get_ident())
        return Reading(pages=1, clauses=1)

    job = a_job(JobStatus.QUEUED, JobStage.RECEIVED)
    await run_upload(redis, job, folder, TTL_S, clock=lambda: AT, read=read)

    assert threads and threads[0] != loop_thread


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (pdf_bytes(""), NO_TEXT_MESSAGE),  # a scan: no text layer
        (pdf_bytes("Invoice for wheat, no numbered clauses."), NO_CLAUSES_MESSAGE),
        (b"%PDF-1.7\nnot a real pdf body", BAD_PDF_MESSAGE),
    ],
    ids=["no text", "no clauses", "broken"],
)
async def test_a_pdf_that_cannot_serve_as_a_contract_fails_and_leaves_nothing_on_the_shelf(
    tmp_path: Path, content: bytes, message: str
) -> None:
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk)) as client:
        job_id = (await upload(client, content)).json()["job_id"]
        job = (await client.get(f"/jobs/{job_id}")).json()

    assert job["status"] == "failed"
    assert job["message"] == message
    assert list(desk.contracts.iterdir()) == []


@pytest.mark.parametrize(
    "bug",
    # a ValueError or RuntimeError of our own code is no broken PDF: the farmer is not told so
    [KeyError("a bug"), ValueError("a bug"), RecursionError("a bug")],
    ids=["KeyError", "ValueError", "RecursionError"],
)
async def test_an_unexpected_error_fails_the_job_instead_of_leaving_it_running(
    tmp_path: Path, bug: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    folder = shelf_with_part(tmp_path)

    def broken(path: Path) -> Reading:
        raise bug

    job = a_job(JobStatus.QUEUED, JobStage.RECEIVED)
    with caplog.at_level(logging.ERROR, logger="src.api.uploads"):
        await run_upload(redis, job, folder, TTL_S, clock=lambda: AT, read=broken)
    failed = await read_job(redis, job.job_id)

    assert failed is not None and failed.status is JobStatus.FAILED
    assert failed.message == FAILED_MESSAGE
    assert list(folder.iterdir()) == []
    assert any(record.exc_info for record in caplog.records)  # a bug keeps its traceback


async def test_a_contract_filed_meanwhile_under_the_same_id_is_never_replaced(
    tmp_path: Path,
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    folder = shelf_with_part(tmp_path, b"%PDF-1.7 new")

    def read_then_race(path: Path) -> Reading:
        (folder / "k_002.pdf").write_bytes(b"%PDF-1.7 old")  # filed while this one was read
        return Reading(pages=1, clauses=1)

    job = a_job(JobStatus.QUEUED, JobStage.RECEIVED)
    await run_upload(redis, job, folder, TTL_S, clock=lambda: AT, read=read_then_race)
    failed = await read_job(redis, job.job_id)

    assert failed is not None and failed.status is JobStatus.FAILED
    assert failed.message == TAKEN_MESSAGE
    assert (folder / "k_002.pdf").read_bytes() == b"%PDF-1.7 old"
    assert not part_path(folder, "k_002").exists()


async def test_a_marker_that_cannot_be_written_takes_the_contract_back_off_the_shelf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # an unmarked upload would stop the next compose up (#76): better the farmer uploads again
    redis = fakeredis.FakeAsyncRedis()
    folder = shelf_with_part(tmp_path)
    monkeypatch.setattr(
        "src.api.uploads.upload_marker", lambda folder, contract_id: folder / "gone" / "marker"
    )

    job = a_job(JobStatus.QUEUED, JobStage.RECEIVED)
    await run_upload(
        redis, job, folder, TTL_S, clock=lambda: AT, read=lambda path: Reading(1, 1)
    )
    failed = await read_job(redis, job.job_id)

    assert failed is not None and failed.status is JobStatus.FAILED
    assert failed.message == FAILED_MESSAGE
    assert list(folder.iterdir()) == []


def test_a_pdf_read_counts_its_pages_with_text_and_its_clauses(tmp_path: Path) -> None:
    folder = shelf_with_part(tmp_path, pdf_bytes(TWO_CLAUSES, "2.1. Payment in 5 days."))

    reading = read_upload(part_path(folder, "k_002"), "k_002", IDENTITY)

    assert reading == Reading(pages=2, clauses=3)


# --- refused before any job


async def test_a_file_that_is_not_a_pdf_is_a_415_and_no_job(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk), redis=redis) as client:
        reply = await upload(client, b"\xff\xd8\xff\xe0 a photo")

    assert reply.status_code == 415
    assert list(desk.contracts.iterdir()) == []
    assert await redis.keys("garman:job:*") == []


@pytest.mark.parametrize("contract_id", ["../k_1", "K_1", "k 1", "k_1.pdf", "", "_k"])
async def test_a_contract_id_outside_the_pattern_is_a_422(tmp_path: Path, contract_id: str) -> None:
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk)) as client:
        reply = await upload(client, pdf_bytes(TWO_CLAUSES), contract_id=contract_id)

    assert reply.status_code == 422
    assert list(desk.contracts.iterdir()) == []


@pytest.mark.parametrize("existing", ["k_002.pdf", "k_002/", ".k_002.pdf.part"])
async def test_a_contract_id_on_the_shelf_or_being_uploaded_is_a_409(
    tmp_path: Path, existing: str
) -> None:
    desk = desk_with_folder(tmp_path)
    if existing.endswith("/"):
        (desk.contracts / existing).mkdir()  # the contract's page photos
    else:
        (desk.contracts / existing).write_bytes(b"%PDF-1.7 old")
    async with serve(("farmer_a", desk)) as client:
        reply = await upload(client, pdf_bytes(TWO_CLAUSES))

    assert reply.status_code == 409
    if not existing.endswith("/"):
        assert (desk.contracts / existing).read_bytes() == b"%PDF-1.7 old"


async def test_a_part_left_long_ago_is_cleared_and_the_upload_goes_on(tmp_path: Path) -> None:
    desk = desk_with_folder(tmp_path)
    left = part_path(desk.contracts, "k_002")
    left.write_bytes(b"%PDF-1.7 left by a request that broke off")
    old = time.time() - STALE_PART_S - 1
    os.utime(left, (old, old))
    async with serve(("farmer_a", desk)) as client:
        reply = await upload(client, pdf_bytes(TWO_CLAUSES))
        job = (await client.get(f"/jobs/{reply.json()['job_id']}")).json()

    assert reply.status_code == 202
    assert job["status"] == "done"
    assert sorted(path.name for path in desk.contracts.iterdir()) == [
        upload_marker(desk.contracts, "k_002").name,
        "k_002.pdf",
    ]


@pytest.mark.parametrize(
    ("error", "code"),
    [(RedisError("down"), 503), (RuntimeError("a bug"), 500)],
    ids=["Redis down", "a bug"],
)
async def test_an_upload_that_fails_after_its_file_is_saved_leaves_no_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, code: int
) -> None:
    async def failing_save(*args: object) -> None:
        raise error

    monkeypatch.setattr("src.api.app.save_job", failing_save)
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk)) as client:
        reply = await upload(client, pdf_bytes(TWO_CLAUSES))

    assert reply.status_code == code
    assert list(desk.contracts.iterdir()) == []  # the next upload of k_002 is no 409


async def test_a_body_over_the_limit_is_a_413_before_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.api.app.MAX_UPLOAD_BYTES", 1000)
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk)) as client:
        # past the limit and the room it leaves for the form around the file
        reply = await upload(client, b"%PDF-1.7" + b"0" * (1000 + FORM_OVERHEAD_BYTES))

    assert reply.status_code == 413
    assert list(desk.contracts.iterdir()) == []


async def test_an_upload_without_a_key_is_a_401(tmp_path: Path) -> None:
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk), key=None) as client:
        reply = await upload(client, pdf_bytes(TWO_CLAUSES))

    assert reply.status_code == 401
    assert list(desk.contracts.iterdir()) == []


async def test_an_upload_counts_against_the_key_s_rate_limit(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"rate_limit": RateLimit(requests=1, window_s=60)})
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk), config=config) as client:
        first = await upload(client, pdf_bytes(TWO_CLAUSES))
        second = await upload(client, pdf_bytes(TWO_CLAUSES), contract_id="k_003")

    assert first.status_code == 202
    assert second.status_code == 429


# --- GET /jobs/{id}


async def test_polling_a_job_is_not_counted_against_the_rate_limit(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"rate_limit": RateLimit(requests=1, window_s=60)})
    desk = desk_with_folder(tmp_path)
    async with serve(("farmer_a", desk), config=config) as client:
        job_id = (await upload(client, pdf_bytes(TWO_CLAUSES))).json()["job_id"]
        polls = [(await client.get(f"/jobs/{job_id}")).status_code for _ in range(5)]

    assert polls == [200] * 5


async def test_another_farmer_s_job_is_a_404_as_an_unknown_one(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    desks = (
        ("farmer_a", desk_with_folder(tmp_path)),
        ("farmer_b", desk_with_folder(tmp_path / "b", farmer="farmer_b")),
    )
    async with serve(*desks, redis=redis) as client:
        job_id = (await upload(client, pdf_bytes(TWO_CLAUSES))).json()["job_id"]
    async with serve(*desks, key=KEY_B, redis=redis) as other:
        theirs = await other.get(f"/jobs/{job_id}")
        unknown = await other.get(f"/jobs/{'0' * 32}")

    assert theirs.status_code == 404
    assert unknown.status_code == 404
    assert theirs.json() == unknown.json()


async def test_a_job_id_outside_the_pattern_is_a_422(tmp_path: Path) -> None:
    async with serve(("farmer_a", desk_with_folder(tmp_path))) as client:
        reply = await client.get("/jobs/not-a-job")

    assert reply.status_code == 422


async def test_a_job_without_a_key_is_a_401(tmp_path: Path) -> None:
    async with serve(("farmer_a", desk_with_folder(tmp_path)), key=None) as client:
        reply = await client.get(f"/jobs/{'0' * 32}")

    assert reply.status_code == 401


# --- a restart


async def test_a_restart_marks_unfinished_jobs_lost_and_clears_their_files(
    tmp_path: Path,
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    root = tmp_path / "contracts"
    folder = root / "farmer_a"
    folder.mkdir(parents=True)
    part_path(folder, "k_002").write_bytes(b"%PDF-1.7")
    (folder / "k_001.pdf").write_bytes(b"%PDF-1.7 filed")
    running = a_job(JobStatus.RUNNING, JobStage.READING, job_id="1" * 32)
    queued = a_job(JobStatus.QUEUED, JobStage.RECEIVED, job_id="2" * 32)
    done = a_job(JobStatus.DONE, JobStage.FILED, job_id="3" * 32)
    for job in (running, queued, done):
        await save_job(redis, job, TTL_S)

    lost = await recover_after_restart(redis, root, TTL_S, now=AT)

    assert sorted(job.job_id for job in lost) == [running.job_id, queued.job_id]
    for job_id in (running.job_id, queued.job_id):
        job = await read_job(redis, job_id)
        assert job is not None and job.status is JobStatus.LOST
        assert job.message == LOST_MESSAGE
    kept = await read_job(redis, done.job_id)
    assert kept is not None and kept.status is JobStatus.DONE
    assert sorted(path.name for path in folder.iterdir()) == ["k_001.pdf"]
    assert await recover_after_restart(redis, root, TTL_S, now=AT) == ()


async def test_a_restart_marks_done_a_job_whose_contract_got_on_the_shelf(
    tmp_path: Path,
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    root = tmp_path / "contracts"
    folder = root / "farmer_a"
    folder.mkdir(parents=True)
    (folder / "k_002.pdf").write_bytes(b"%PDF-1.7 filed")  # filed; its last save_job failed
    running = a_job(JobStatus.RUNNING, JobStage.READING)
    await save_job(redis, running, TTL_S)

    assert await recover_after_restart(redis, root, TTL_S, now=AT) == ()
    job = await read_job(redis, running.job_id)

    assert job is not None and (job.status, job.stage) == (JobStatus.DONE, JobStage.FILED)
    assert job.message is None
    assert await recover_after_restart(redis, root, TTL_S, now=AT) == ()


async def test_a_restart_finishes_filing_a_contract_linked_before_its_marker(
    tmp_path: Path,
) -> None:
    # killed between os.link and the marker: unmarked, the next compose up would stop (#76)
    redis = fakeredis.FakeAsyncRedis()
    root = tmp_path / "contracts"
    folder = root / "farmer_a"
    folder.mkdir(parents=True)
    part = part_path(folder, "k_002")
    part.write_bytes(b"%PDF-1.7 filed")
    os.link(part, folder / "k_002.pdf")
    running = a_job(JobStatus.RUNNING, JobStage.READING)
    await save_job(redis, running, TTL_S)

    assert await recover_after_restart(redis, root, TTL_S, now=AT) == ()
    job = await read_job(redis, running.job_id)

    assert job is not None and (job.status, job.stage) == (JobStatus.DONE, JobStage.FILED)
    assert sorted(path.name for path in folder.iterdir()) == [
        upload_marker(folder, "k_002").name,
        "k_002.pdf",
    ]


async def test_a_job_is_kept_for_its_ttl_only() -> None:
    redis = fakeredis.FakeAsyncRedis()
    job = a_job(JobStatus.DONE, JobStage.FILED)

    await save_job(redis, job, TTL_S)

    assert 0 < await redis.ttl(f"garman:job:{job.job_id}") <= TTL_S
