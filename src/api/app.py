"""The service: the stage 3 agent over HTTP (#49), behind API keys, limits and a cache (#50).

    make serve                                  # http://127.0.0.1:8000/docs
    curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \\
         -H "X-API-Key: $GARMAN_KEY" -d '{"question": "Які в мене договори?"}'

- POST /ask: the answer as one JSON (AskResponse) when the run ends.
- POST /ask/stream: Server-Sent Events as the run goes: `token` (the model's text, a sentence
  at a time, its contacts masked), `step` (a model call ended, with the tools it asked for),
  then `done` (the same AskResponse) or `error` (something broke mid-way; the details are in
  the log).
  A farmer gone mid-way (the connection closed) cancels the run, and the model stops writing;
  such a run keeps its hold on the budget (below). /ask has no such check: a run it started
  goes on to its end, so a client that may leave early uses the stream.
- POST /confirm: the farmer's yes or no to the actions an answer awaits (`awaiting`), as JSON.
  The farmer's answer comes from this request only: no tool or text of the model can give it.
  A second answer to the same question, or a thread of no such question, is a 409.
- POST /contracts: a contract PDF for the farmer's shelf (#55), a 202 with its job once the file
  is saved; the job reads it after the reply (uploads.py). GET /jobs/{job_id}: how far it got.
  The key is checked on both, but polling a job is not counted against the rate limit.
- GET /: the demo page (#59, static/): plain HTML and JS that calls the routes above with the
  key the farmer types, as curl or a later bot would; served without a key.

Before any of it, a POST's body is weighed by its headers (body_limit.py): over its route's size
a 413, an upload without a known key a 401, before a byte of the body is read.

Every request first shows its key (X-API-Key): none or an unknown one is a 401, a key of a farmer
not served here a 403, before anything is counted. Then the key's requests in the window and its
dollars of the day (limits.py): past either, a 429 with Retry-After; a request the schemas then
refuse has been counted too. Without Redis nothing can be counted, so the request is a 503: the
limits fail closed. The answer cache (cache.py) fails open: a miss. A spent budget refuses
/confirm too: the yes runs the model again; the question waits until its TTL (graph.py).

A question asked before on the same grounds is answered from the cache: no model call, nothing
charged (`cached: true`). A run holds its most cost on the key before it starts: the
max_cost_usd of the dearest model of its chain, the fallback's when it has one. The hold is the
budget's check, in one Redis command (#69, limits.py): of runs asked at once near the limit,
only those that fit pass; the others are a 429 before any model call (a stream: its `error`
event with retry_after_s). The run gives back the rest at its end; one cut short or raising
keeps the main model's max_cost_usd (nothing a client could cause runs for free, and a few lost
connections do not spend the day), a 409 of /confirm gives it all back.

The provider down (#52): the agent falls back to its second model (graph.py), and a stream
tells it as a `fallback` event (step, model): the text of that step so far is dropped, the
fallback writes it again. Every model down is never a 500: /ask is a 503 with Retry-After
(configs/service.yaml unavailable_retry_s), a stream, whose 200 is already sent, ends with an
`error` event that carries retry_after_s. /confirm is not: the farmer's yes has run the action
before the model was asked, and a retry would be a 409, so it answers 200 with the partial answer,
which shows what was done. Such a run is never cached; what it spent is charged as any run's.

The guardrails (#53, src/guardrails/): a question that fires an injection rule is a 422 before
the model, charged nothing; any other is masked (masking.mask_pii) before the cache key, the
model, the trace and the memory. The answer is checked by code before the farmer or the cache
gets it: personal data left in it masked, a copy of the system prompt withdrawn (`withdrawn`).
A stream masks it a sentence at a time, before the sentence goes out, and the trace line keeps
it masked too (#70).

A request the schemas refuse is a 422 before any model call. A failure of the service itself is
a 500 with a message for the farmer, and the error in the log.

Observability (#54, src/observability/): each request gets a trace id (X-Trace-Id, `trace_id`
of the answer, its log lines); a run's trace line is written here, not by the agent, once the
answer is checked, with that id and the request's stages. GET /metrics shows the four signals
in the Prometheus format, open: no label names a farmer or a key. A run whose main model failed
counts toward the one alert (configs/service.yaml `alert`).
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, cast
from uuid import uuid4

import anyio
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    Security,
    UploadFile,
    status,
)
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from redis.exceptions import RedisError

from src.agents.conversation import ask, farmer_text, memory_context
from src.agents.events import EventSink, FallbackEvent, StepEvent, TokenEvent
from src.agents.graph import Agent, NothingToConfirm
from src.agents.limits import StopReason
from src.agents.memory import Dialogue
from src.agents.trace import Trace, append_trace
from src.api.body_limit import MAX_JSON_BODY_BYTES, BodyLimit
from src.api.cache import CachedAnswer, answer_key, grounds_fingerprint, keep, read_cached
from src.api.jobs import JOB_ID_PATTERN, Job, JobStage, JobStatus, read_job, save_job
from src.api.keys import Caller
from src.api.limits import charge, hold, over_budget, over_rate, spent_today
from src.api.schemas import (
    AskRequest,
    AskResponse,
    ConfirmRequest,
    ContractOut,
    ContractsOut,
    ErrorOut,
    JobOut,
    TokenOut,
)
from src.api.service import FarmerDesk, Service, get_service, lifespan
from src.api.stream import release, watched
from src.api.uploads import (
    FORM_OVERHEAD_BYTES,
    MAX_UPLOAD_BYTES,
    part_path,
    read_upload,
    receive_upload,
    run_upload,
)
from src.documents.masking import mask_contacts, mask_pii, unmask
from src.guardrails.output import (
    WITHDRAWN_ANSWER,
    checked_answer,
    masked_trace,
    prompt_runs,
    repeats,
)
from src.observability.metrics import CONTENT_TYPE, Metrics
from src.observability.middleware import TRACE_HEADER, TRACE_STATE, ObservedRequests
from src.observability.stages import StageClock, current_scope, stage_timings, timed
from src.servers.contract_access import ID_PATTERN, ContractShelf

STATIC_DIR = Path(__file__).parent / "static"  # the demo page (#59) and its files
# the page runs only its own files: no inline code, nothing from another host, never in a frame.
# Only the page is a document: its files under /static are loaded by it, so they need none.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
REDIS_DOWN_RETRY_S = 30  # Retry-After of a 503: Redis is restarted in about that
UNAVAILABLE_MESSAGE = "Модель зараз недоступна. Спробуйте ще раз пізніше."
BUDGET_SPENT = "the daily budget of this key is spent"
BUDGET_SPENT_MESSAGE = "Денний бюджет ключа вичерпано. Спробуйте після півночі UTC."
REFUSED_MESSAGE = (
    "Питання схоже на спробу змінити правила асистента, тож його не передано моделі. "
    "Спитайте про договір, ціну чи закон своїми словами."
)

logger = logging.getLogger(__name__)

api_key = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="The farmer's key: make api-key"
)
ServiceDep = Annotated[Service, Depends(get_service)]


def get_metrics(request: Request) -> Metrics:
    """The app's metrics (create_app): the middleware counts in them too, so they live on the
    app, not in the service the tests replace."""
    return cast(Metrics, request.app.state.metrics)


MetricsDep = Annotated[Metrics, Depends(get_metrics)]


async def known_caller(
    service: ServiceDep, key: Annotated[str | None, Security(api_key)]
) -> Caller:
    """Who asks, once their key is known; nothing is counted (GET /jobs is polled). Async
    with no await: a plain def would cost a worker thread for a lookup in a dict."""
    found = service.keys.caller(key)
    if found is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "a known API key is needed in X-API-Key",
            headers={"WWW-Authenticate": "APIKey"},
        )
    service.desk(found.farmer)  # a farmer not served: a 403, before anything is counted
    return found


KnownCallerDep = Annotated[Caller, Depends(known_caller)]


async def caller(service: ServiceDep, metrics: MetricsDep, who: KnownCallerDep) -> Caller:
    """Who asks, once their key is known and within its limits (FastAPI runs it once a
    request, however many dependencies ask for it)."""
    await _admit(service, who, metrics)
    return who


CallerDep = Annotated[Caller, Depends(caller)]


def callers_desk(who: CallerDep, service: ServiceDep) -> FarmerDesk:
    return service.desk(who.farmer)


DeskDep = Annotated[FarmerDesk, Depends(callers_desk)]


def guarded_question(
    body: AskRequest, service: ServiceDep, who: CallerDep, desk: DeskDep, metrics: MetricsDep
) -> str:
    """The question as the model may read it (#53): a 422 when it fires an injection rule, once
    the key is known and counted; else with personal data masked, the farmer's own details
    under their tags, so the model, the trace, the memory and the cache key never see them."""
    with timed("guardrails"):
        signals = service.guardrails.injection.signals(body.question)
        masked, _ = mask_pii(body.question, identity=desk.identity)
    if signals:
        # the rules, not the text: the attempt is in the log, the farmer's words are not
        logger.warning("question of farmer %s refused: %s", who.farmer, ", ".join(signals))
        metrics.guardrail_block("question")
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, REFUSED_MESSAGE)
    return masked


QuestionDep = Annotated[str, Depends(guarded_question)]


def create_app() -> FastAPI:
    app = FastAPI(title="Garman", lifespan=lifespan)
    # made here, not in the lifespan: the tests' clients run no lifespan
    app.state.metrics = metrics = Metrics()
    app.add_api_route("/ask", ask_once, methods=["POST"])
    app.add_api_route(
        "/ask/stream", ask_streamed, methods=["POST"], response_class=EventSourceResponse
    )
    app.add_api_route("/confirm", confirm_action, methods=["POST"])
    app.add_api_route("/contracts", upload_contract, methods=["POST"], status_code=202)
    app.add_api_route("/contracts", list_contracts, methods=["GET"])
    app.add_api_route("/jobs/{job_id}", job_status, methods=["GET"])
    app.add_api_route("/metrics", metrics_page, methods=["GET"], include_in_schema=False)
    app.add_api_route("/", demo_page, methods=["GET", "HEAD"], include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.add_exception_handler(Exception, internal_error)
    routes = frozenset(getattr(route, "path", "") for route in app.routes)
    # added first, so it runs inside ObservedRequests: its refusals have a trace id and count
    limits = {
        "/ask": MAX_JSON_BODY_BYTES,
        "/ask/stream": MAX_JSON_BODY_BYTES,
        "/confirm": MAX_JSON_BODY_BYTES,
        "/contracts": MAX_UPLOAD_BYTES + FORM_OVERHEAD_BYTES,
    }
    app.add_middleware(BodyLimit, limits=limits, keyed=frozenset({"/contracts"}))
    app.add_middleware(ObservedRequests, metrics=metrics, routes=routes)
    return app


async def ask_once(
    question: QuestionDep, service: ServiceDep, who: CallerDep, desk: DeskDep, metrics: MetricsDep
) -> AskResponse:
    started = time.monotonic()
    key = await _cache_key(service, desk, who, question)
    if (hit := await read_cached(service.redis, key)) is not None:
        metrics.cache_hit()
        return _served(hit, desk, started)
    ran = await _charged(service, who, desk, metrics, lambda: _ask(desk, service, question, None))
    trace, withdrawn = _checked(ran, desk, service)
    await _observed(service, metrics, ran, withdrawn=withdrawn)
    _refuse_unavailable(trace, service, who)
    if not withdrawn:  # a withdrawn answer is asked anew next time
        await keep(service.redis, key, trace, service.config.cache_ttl_s, service.clock())
    return response(trace, desk, withdrawn=withdrawn)


async def ask_streamed(
    question: QuestionDep, service: ServiceDep, who: CallerDep, desk: DeskDep, metrics: MetricsDep
) -> AsyncIterator[ServerSentEvent]:
    held, step = "", 1  # the text of a sentence not yet ended (stream.release), and its step
    # what the model has written so far, checked before each chunk goes out (#53)
    written, stopped = "", False
    min_words = service.guardrails.leak_min_words
    try:
        started = time.monotonic()
        key = await _cache_key(service, desk, who, question)
        if (hit := await read_cached(service.redis, key)) is not None:
            metrics.cache_hit()
            yield _token(1, hit.answer, desk)
            yield ServerSentEvent(event="done", data=_served(hit, desk, started))
            return
        runs = prompt_runs(desk.agent.system, min_words)
        run = watched(
            lambda sink: _charged(
                service, who, desk, metrics, lambda: _ask(desk, service, question, sink)
            )
        )
        async with aclosing(run) as told:
            async for item in told:
                if isinstance(item, TokenEvent):
                    written += item.text
                    with timed("guardrails"):  # read on every chunk: part of the stage
                        copied = stopped or repeats(written, runs, min_words)
                    if copied:
                        held, stopped = "", True  # a copy of the prompt: no more tokens
                        continue
                    text, held = release(held, item.text)
                    step = item.step
                    if text:
                        yield _token(step, text, desk)
                    continue
                if isinstance(item, FallbackEvent):  # the failed call's text is no answer
                    held = ""
                    yield ServerSentEvent(event="fallback", data=item.model_dump(exclude={"kind"}))
                    continue
                if isinstance(item, StepEvent):
                    if held:  # the step's text has ended
                        yield _token(step, held, desk)
                        held = ""
                    yield ServerSentEvent(event="step", data=item.model_dump(exclude={"kind"}))
                    continue
                # the run's end, seen before anything more is sent: a farmer leaving at the
                # next yield must not lose the line, the metrics or the alert of a paid run
                unavailable = item.stop_reason is StopReason.UNAVAILABLE
                checked, withdrawn = _checked(item, desk, service)
                if stopped and not withdrawn and not unavailable:  # a copy in an earlier step
                    checked = checked.model_copy(update={"answer": WITHDRAWN_ANSWER})
                    withdrawn = True
                await _observed(service, metrics, item, withdrawn=withdrawn)
                if held:  # the text of a model that broke off
                    yield _token(step, held, desk)
                    held = ""
                if unavailable:
                    _log_unavailable(item, who)
                    retry_s = service.config.unavailable_retry_s
                    out = ErrorOut(message=UNAVAILABLE_MESSAGE, retry_after_s=retry_s)
                    yield ServerSentEvent(event="error", data=out)
                else:
                    if not withdrawn:
                        ttl_s = service.config.cache_ttl_s
                        await keep(service.redis, key, checked, ttl_s, service.clock())
                    done = response(checked, desk, withdrawn=withdrawn)
                    yield ServerSentEvent(event="done", data=done)
    except HTTPException as refused:  # the hold (_charged): the 200 is already sent
        logger.warning("stream of farmer %s refused: %s", who.farmer, refused.detail)
        yield ServerSentEvent(event="error", data=_refusal(refused))
    except Exception:
        logger.exception("stream of farmer %s failed", who.farmer)
        yield ServerSentEvent(event="error", data=ErrorOut())


async def confirm_action(
    body: ConfirmRequest, service: ServiceDep, who: CallerDep, desk: DeskDep, metrics: MetricsDep
) -> AskResponse:
    def resume() -> Awaitable[Trace]:
        return desk.agent.resume(body.thread_id, approved=body.approved)  # _observed writes

    try:
        ran = await _charged(service, who, desk, metrics, resume)
    except NothingToConfirm:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "no action of this thread waits for a confirmation"
        ) from None
    if ran.stop_reason is StopReason.UNAVAILABLE:  # it acted: told, never refused with a 503
        _log_unavailable(ran, who)
    trace, withdrawn = _checked(ran, desk, service)
    await _observed(service, metrics, ran, withdrawn=withdrawn)
    return response(trace, desk, withdrawn=withdrawn)  # it acted: never kept


async def upload_contract(
    file: Annotated[UploadFile, File(description="The contract: a PDF with its text in it")],
    contract_id: Annotated[
        str,
        Form(
            pattern=rf"^{ID_PATTERN}$",
            description="The contract's id on the farmer's shelf, such as k_002 or k_001_du1",
        ),
    ],
    tasks: BackgroundTasks,
    reply: Response,
    service: ServiceDep,
    who: CallerDep,
    desk: DeskDep,
) -> JobOut:
    """A 202 with the job once the file is saved beside the shelf; the job reads it after
    the reply (uploads.py) and GET /jobs/{job_id} tells how far it got."""
    await receive_upload(file, desk.contracts, contract_id, MAX_UPLOAD_BYTES)
    try:
        job = await _queued_job(service, who, contract_id)
    except BaseException:  # no job will end the part: it goes now, or the id stays a 409
        part_path(desk.contracts, contract_id).unlink(missing_ok=True)  # sync: cancel-safe
        raise
    read = partial(read_upload, contract_id=contract_id, identity=desk.identity)
    ttl_s = service.config.job_ttl_s
    tasks.add_task(
        run_upload, service.redis, job, desk.contracts, ttl_s, clock=service.clock, read=read
    )
    reply.headers["Location"] = f"/jobs/{job.job_id}"
    return JobOut.of(job)


async def _queued_job(service: Service, who: Caller, contract_id: str) -> Job:
    """A new job of the farmer's upload, saved in Redis; Redis down is a 503."""
    now = service.clock()
    job = Job(
        job_id=uuid4().hex,
        farmer=who.farmer,
        contract_id=contract_id,
        status=JobStatus.QUEUED,
        stage=JobStage.RECEIVED,
        created_at=now,
        updated_at=now,
    )
    try:
        await save_job(service.redis, job, service.config.job_ttl_s)
    except RedisError:
        logger.exception("job of farmer %s not saved", who.farmer)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "the service cannot keep the job now",
            headers={"Retry-After": str(REDIS_DOWN_RETRY_S)},
        ) from None
    return job


async def list_contracts(who: CallerDep, desk: DeskDep) -> ContractsOut:
    """The farmer's own contracts, each with its clauses, for the page beside the chat (#67).

    Counted against the key's rate limit, as it reads every PDF: the page lists at sign-in and
    after an upload, not on a timer. In a thread, as reading is sync. A farmer is served only
    with a folder (`farmers_in`), so a folder gone while serving is a fault: a logged 500."""
    shelf = ContractShelf(desk.contracts.parent, who.farmer, desk.identity)
    found = await asyncio.to_thread(shelf.contracts)
    contracts = tuple(ContractOut(**item.model_dump()) for item in found)
    return ContractsOut(farmer=who.farmer, contracts=contracts)


async def job_status(
    job_id: Annotated[str, PathParam(pattern=rf"^{JOB_ID_PATTERN}$")],
    service: ServiceDep,
    who: KnownCallerDep,
) -> JobOut:
    """The farmer's own job; another farmer's is a 404, as one that never was."""
    try:
        job = await read_job(service.redis, job_id)
    except RedisError:
        logger.exception("job %s of farmer %s not read", job_id, who.farmer)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "the service cannot read the job now",
            headers={"Retry-After": str(REDIS_DOWN_RETRY_S)},
        ) from None
    if job is None or job.farmer != who.farmer:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such job")
    return JobOut.of(job)


async def internal_error(request: Request, error: Exception) -> JSONResponse:
    """Run by Starlette outside the middleware, its scope gone: the request's trace id is read
    from the request's state (middleware.py), for the log line and the farmer's header."""
    trace_id = getattr(request.state, TRACE_STATE, None)
    logger.error(
        "%s %s failed, trace %s",
        request.method,
        request.url.path,
        trace_id,
        exc_info=(type(error), error, None),
    )
    headers = {TRACE_HEADER: trace_id} if trace_id else None
    return JSONResponse(ErrorOut().model_dump(), status_code=500, headers=headers)


async def demo_page() -> FileResponse:
    """The demo page: no key, no service; what it asks goes through the public routes."""
    return FileResponse(STATIC_DIR / "index.html", headers=PAGE_HEADERS)


async def metrics_page(service: ServiceDep, metrics: MetricsDep) -> Response:
    """The metrics in the Prometheus text format; open, as they name no farmer nor key."""
    await _gauge_budget(service, metrics)
    return Response(metrics.exposition(), media_type=CONTENT_TYPE)


def response(trace: Trace, desk: FarmerDesk, *, withdrawn: bool = False) -> AskResponse:
    """The request's end as the farmer reads it: no answer while it awaits the farmer."""
    answer = None if trace.awaiting else farmer_text(trace, desk.identity)
    return AskResponse.of(trace, answer, withdrawn=withdrawn, trace_id=_trace_id())


def _trace_id() -> str | None:
    scope = current_scope()
    return scope.trace_id if scope is not None else None


async def _observed(service: Service, metrics: Metrics, ran: Trace, *, withdrawn: bool) -> None:
    """A run's end, seen by the service (#54): its trace line with the request's trace id and
    stages, the metrics, the alert. Called once the answer is checked, so its time is in the
    stages; the line keeps what the model wrote, as the agent's own lines do, its contacts
    masked (#70).

    The metrics and the alert first: a paid run is counted even when its line cannot be
    written, and a disk that fails costs the farmer no answer, only a line in the log."""
    scope = current_scope()
    stages = stage_timings(ran, scope.clock if scope is not None else StageClock())
    trace = masked_trace(ran).model_copy(update={"trace_id": _trace_id(), "stages": stages})
    metrics.run_done(trace, stages)
    if withdrawn:
        metrics.guardrail_block("answer")
    if service.alert is not None:
        service.alert.record(trace)
    if service.trace_file is None:
        return
    try:  # a file write: off the loop
        await asyncio.to_thread(append_trace, trace, service.trace_file)
    except OSError as error:  # the class: the id finds the request, the disk is the server's
        logger.error("trace %s not written: %s", trace.trace_id, type(error).__name__)


async def _gauge_budget(service: Service, metrics: Metrics) -> None:
    """The share of the day's budget spent by the key nearest to it; Redis down leaves the
    last value: the page is still served, and the 503s of the requests show the outage."""
    now = service.clock()
    try:
        spent = await asyncio.gather(
            *(spent_today(service.redis, key_id, now) for key_id in service.keys.by_hash)
        )
    except RedisError:
        logger.warning("budget gauge not updated: Redis not reachable")
        return
    metrics.budget_used(max(spent, default=0.0) / service.config.daily_budget_usd)


def _checked(trace: Trace, desk: FarmerDesk, service: Service) -> tuple[Trace, bool]:
    """The trace with its answer checked by code (guardrails/output.py), and whether the
    answer was withdrawn. The trace on disk keeps what the model wrote (masked_trace)."""
    if trace.answer is None:
        return trace, False
    min_words = service.guardrails.leak_min_words
    with timed("guardrails"):
        checked = checked_answer(trace.answer, desk.agent.system, min_words)
    if checked.withdrawn:
        logger.warning(
            "answer of request %s withdrawn: it repeats the system prompt", trace.request_id
        )
    return trace.model_copy(update={"answer": checked.text}), checked.withdrawn


async def _admit(service: Service, who: Caller, metrics: Metrics) -> None:
    """Count the request against the key's window, then check the key's day: 429 past
    either, 503 when Redis cannot tell."""
    now, config = service.clock(), service.config
    try:
        wait = await over_rate(service.redis, who.key_id, config.rate_limit, now)
        reason, limit = "too many requests", "rate"
        if wait is None:
            wait = await over_budget(service.redis, who.key_id, config.daily_budget_usd, now)
            reason, limit = BUDGET_SPENT, "budget"
    except RedisError:
        logger.exception("limits of farmer %s not checked", who.farmer)
        raise _redis_down() from None
    if wait is not None:
        raise _over_limit(metrics, limit, reason, wait)


def _redis_down() -> HTTPException:
    """Without Redis nothing can be counted: the limits fail closed."""
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "the service cannot count requests now",
        headers={"Retry-After": str(REDIS_DOWN_RETRY_S)},
    )


def _over_limit(metrics: Metrics, limit: str, reason: str, wait_s: int) -> HTTPException:
    metrics.limit_hit(limit)
    return HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS, reason, headers={"Retry-After": str(wait_s)}
    )


def _refusal(refused: HTTPException) -> ErrorOut:
    """The hold's 429 or 503 as a stream's `error` event: what happened and when to come back."""
    retry = (refused.headers or {}).get("Retry-After")
    retry_after_s = None if retry is None else int(retry)
    if refused.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        return ErrorOut(message=BUDGET_SPENT_MESSAGE, retry_after_s=retry_after_s)
    return ErrorOut(retry_after_s=retry_after_s)


def _refuse_unavailable(trace: Trace, service: Service, who: Caller) -> None:
    """Every model down: a 503 that says when to come back, never a 500 nor a cached answer."""
    if trace.stop_reason is not StopReason.UNAVAILABLE:
        return
    _log_unavailable(trace, who)
    raise HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        UNAVAILABLE_MESSAGE,
        headers={"Retry-After": str(service.config.unavailable_retry_s)},
    )


def _log_unavailable(trace: Trace, who: Caller) -> None:
    logger.warning(
        "every model down, request %s of farmer %s after %.4f USD: %s",
        trace.request_id,
        who.farmer,
        trace.request_cost_usd,
        trace.error,
    )


async def _cache_key(service: Service, desk: FarmerDesk, who: Caller, question: str) -> str:
    """The cache key of the question on today's grounds: a stat of the contracts and the
    SQLite read of the profile, each in a worker thread, off the event loop."""
    grounds, memory = await asyncio.gather(
        asyncio.to_thread(grounds_fingerprint, desk.grounds),
        asyncio.to_thread(memory_context, desk.memory),
    )
    return answer_key(
        model=desk.agent.model_name,
        prompt_version=desk.agent.prompt_version,
        farmer=who.farmer,
        grounds=grounds,
        memory=memory,
        day=service.clock().astimezone(UTC).date(),
        question=question,
    )


async def _charged(
    service: Service,
    who: Caller,
    desk: FarmerDesk,
    metrics: Metrics,
    run: Callable[[], Awaitable[Trace]],
) -> Trace:
    """`run`, paid by the key: its most cost held before it, the rest given back at its end
    (limits.py). The hold is the budget's check (#69): a spent day is a 429, no Redis a 503,
    before any model call. Cancelled or raising mid-way, the run keeps the main model's most
    cost: what it paid is not known, nothing a client could cause runs for free, and a few lost
    connections do not spend the day (a run cut short on the fallback may pay less than it
    spent). A yes or a no to no waiting question (NothingToConfirm) called no model: its hold
    goes back. A yes or a no pays only for what it ran: the question before it has paid the
    rest."""
    held, at = _most_cost_usd(desk.agent), service.clock()
    await _hold(service, who, metrics, held, at)
    try:
        trace = await run()
    except NothingToConfirm:
        await _charge(service, who, -held, at)
        raise
    except BaseException:  # cancelled (a farmer gone) or raising: re-raised after the charge
        with anyio.CancelScope(shield=True):
            await _charge(service, who, desk.agent.limits.max_cost_usd - held, at)
        raise
    with anyio.CancelScope(shield=True):  # a farmer leaving now must not cost the whole hold
        await _charge(service, who, trace.request_cost_usd - held, at)
    return trace


def _most_cost_usd(agent: Agent) -> float:
    """The most a run may cost: the limit of the dearest model of its chain, as a fallback may
    take over mid-run (#52) and think under its own max_cost_usd."""
    own = agent.limits.max_cost_usd
    return max([own, *(own if f.max_cost_usd is None else f.max_cost_usd for f in agent.fallbacks)])


async def _hold(
    service: Service, who: Caller, metrics: Metrics, amount_usd: float, at: datetime
) -> None:
    budget = service.config.daily_budget_usd
    try:
        wait = await hold(service.redis, who.key_id, amount_usd, budget, at)
    except RedisError:
        logger.exception("hold of farmer %s not taken", who.farmer)
        raise _redis_down() from None
    if wait is not None:
        raise _over_limit(metrics, "budget", BUDGET_SPENT, wait)


async def _charge(service: Service, who: Caller, amount_usd: float, at: datetime) -> None:
    """The farmer is served either way: a failed charge goes to the log, not to the farmer.
    The hold stays then: the farmer may pay too much, never too little."""
    try:
        await charge(service.redis, who.key_id, amount_usd, at)
    except RedisError:
        logger.exception("%+.4f USD of farmer %s not charged", amount_usd, who.farmer)


def _served(hit: CachedAnswer, desk: FarmerDesk, started: float) -> AskResponse:
    """A cached answer as a request of its own: new ids, no steps, nothing paid."""
    return AskResponse(
        request_id=uuid4().hex,
        thread_id=uuid4().hex,
        stop_reason=StopReason.ANSWERED,
        answer=unmask(hit.answer, desk.identity),
        awaiting=(),
        steps=0,
        cost_usd=0.0,
        latency_s=time.monotonic() - started,
        cached=True,
        trace_id=_trace_id(),
    )


async def _ask(
    desk: FarmerDesk, service: Service, question: str, on_event: EventSink | None
) -> Trace:
    # no trace file: _observed writes the line once the request's stages are known (#54)
    trace, _ = await ask(desk.agent, desk.memory, Dialogue(), question, on_event=on_event)
    return trace


def _token(step: int, text: str, desk: FarmerDesk) -> ServerSentEvent:
    """Whole sentences (stream.release): contacts masked, then the farmer's own details back."""
    shown = TokenOut(step=step, text=unmask(mask_contacts(text), desk.identity))
    return ServerSentEvent(event="token", data=shown)


app = create_app()
