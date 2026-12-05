"""The service: the stage 3 agent over HTTP (#49), behind API keys, limits and a cache (#50).

    make serve                                  # http://127.0.0.1:8000/docs
    curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \\
         -H "X-API-Key: $GARMAN_KEY" -d '{"question": "Які в мене договори?"}'

- POST /ask: the answer as one JSON (AskResponse) when the run ends.
- POST /ask/stream: Server-Sent Events as the run goes: `token` (the model's text, chunk by
  chunk), `step` (a model call ended, with the tools it asked for), then `done` (the same
  AskResponse) or `error` (something broke mid-way; the details are in the log).
  A farmer gone mid-way (the connection closed) cancels the run, and the model stops writing;
  such a run keeps its hold on the budget (below). /ask has no such check: a run it started
  goes on to its end, so a client that may leave early uses the stream.
- POST /confirm: the farmer's yes or no to the actions an answer awaits (`awaiting`), as JSON.
  The farmer's answer comes from this request only: no tool or text of the model can give it.
  A second answer to the same question, or a thread of no such question, is a 409.

Every request first shows its key (X-API-Key): none or an unknown one is a 401, a key of a farmer
not served here a 403, before anything is counted. Then the key's requests in the window and its
dollars of the day (limits.py): past either, a 429 with Retry-After; a request the schemas then
refuse has been counted too. Without Redis nothing can be counted, so the request is a 503: the
limits fail closed. The answer cache (cache.py) fails open: a miss. A spent budget refuses
/confirm too: the yes runs the model again; the question waits until its TTL (graph.py).

A question asked before on the same grounds is answered from the cache: no model call, nothing
charged (`cached: true`). A run holds its most cost (max_cost_usd) on the key before it starts
and gives back the rest at its end; a run cut short keeps the hold, one that raised gives it
back (a 409, a 500: nothing a client could cause to run for free).

The provider down (#52): the agent falls back to its second model (graph.py), and a stream
tells it as a `fallback` event (step, model): the text of that step so far is dropped, the
fallback writes it again. Every model down is never a 500: /ask is a 503 with Retry-After
(configs/service.yaml unavailable_retry_s), a stream, whose 200 is already sent, ends with an
`error` event that carries retry_after_s. /confirm is not: the farmer's yes has run the action
before the model was asked, and a retry would be a 409, so it answers 200 with the partial answer,
which shows what was done. Such a run is never cached; what it spent is charged as any run's.
The hold is the main model's max_cost_usd, while a run on the fallback may cost up to the
fallback's: a run that ends is charged its real cost, so only runs in flight, or cut short by a
farmer gone, may pass the day's budget, by at most the rate limit's runs at once.

A request the schemas refuse is a 422 before any model call. A failure of the service itself is
a 500 with a message for the farmer, and the error in the log.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from redis.exceptions import RedisError

from src.agents.conversation import ask, farmer_text, memory_context
from src.agents.events import EventSink, FallbackEvent, StepEvent, TokenEvent
from src.agents.graph import NothingToConfirm
from src.agents.limits import StopReason
from src.agents.memory import Dialogue
from src.agents.trace import Trace
from src.api.cache import CachedAnswer, answer_key, grounds_fingerprint, keep, read_cached
from src.api.keys import Caller
from src.api.limits import charge, over_budget, over_rate
from src.api.schemas import AskRequest, AskResponse, ConfirmRequest, ErrorOut, TokenOut
from src.api.service import FarmerDesk, Service, get_service, lifespan
from src.api.stream import release, watched
from src.documents.masking import unmask

REDIS_DOWN_RETRY_S = 30  # Retry-After of a 503: Redis is restarted in about that
UNAVAILABLE_MESSAGE = "Модель зараз недоступна. Спробуйте ще раз пізніше."

logger = logging.getLogger(__name__)

api_key = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="The farmer's key: make api-key"
)
ServiceDep = Annotated[Service, Depends(get_service)]


async def caller(
    service: ServiceDep, key: Annotated[str | None, Security(api_key)]
) -> Caller:
    """Who asks, once their key is known and within its limits (FastAPI runs it once a
    request, however many dependencies ask for it)."""
    found = service.keys.caller(key)
    if found is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "a known API key is needed in X-API-Key",
            headers={"WWW-Authenticate": "APIKey"},
        )
    service.desk(found.farmer)  # a farmer not served: a 403, before anything is counted
    await _admit(service, found)
    return found


CallerDep = Annotated[Caller, Depends(caller)]


def callers_desk(who: CallerDep, service: ServiceDep) -> FarmerDesk:
    return service.desk(who.farmer)


DeskDep = Annotated[FarmerDesk, Depends(callers_desk)]


def create_app() -> FastAPI:
    app = FastAPI(title="Garman", lifespan=lifespan)
    app.add_api_route("/ask", ask_once, methods=["POST"])
    app.add_api_route(
        "/ask/stream", ask_streamed, methods=["POST"], response_class=EventSourceResponse
    )
    app.add_api_route("/confirm", confirm_action, methods=["POST"])
    app.add_exception_handler(Exception, internal_error)
    return app


async def ask_once(
    body: AskRequest, service: ServiceDep, who: CallerDep, desk: DeskDep
) -> AskResponse:
    started = time.monotonic()
    key = await _cache_key(service, desk, who, body.question)
    if (hit := await read_cached(service.redis, key)) is not None:
        return _served(hit, desk, started)
    trace = await _charged(service, who, desk, lambda: _ask(desk, service, body.question, None))
    _refuse_unavailable(trace, service, who)
    await keep(service.redis, key, trace, service.config.cache_ttl_s, service.clock())
    return response(trace, desk)


async def ask_streamed(
    body: AskRequest, service: ServiceDep, who: CallerDep, desk: DeskDep
) -> AsyncIterator[ServerSentEvent]:
    held, step = "", 1  # the start of a tag cut between two chunks (stream.release), and its step
    try:
        started = time.monotonic()
        key = await _cache_key(service, desk, who, body.question)
        if (hit := await read_cached(service.redis, key)) is not None:
            yield _token(1, hit.answer, desk)
            yield ServerSentEvent(event="done", data=_served(hit, desk, started))
            return
        run = watched(
            lambda sink: _charged(
                service, who, desk, lambda: _ask(desk, service, body.question, sink)
            )
        )
        async with aclosing(run) as told:
            async for item in told:
                if isinstance(item, TokenEvent):
                    text, held = release(held, item.text)
                    step = item.step
                    if text:
                        yield _token(step, text, desk)
                    continue
                if isinstance(item, FallbackEvent):  # the failed call's text is no answer
                    held = ""
                    yield ServerSentEvent(event="fallback", data=item.model_dump(exclude={"kind"}))
                    continue
                if held:  # the step's text has ended (a step, or a model that broke off)
                    yield _token(step, held, desk)
                    held = ""
                if isinstance(item, StepEvent):
                    yield ServerSentEvent(event="step", data=item.model_dump(exclude={"kind"}))
                elif item.stop_reason is StopReason.UNAVAILABLE:
                    _log_unavailable(item, who)
                    retry_s = service.config.unavailable_retry_s
                    out = ErrorOut(message=UNAVAILABLE_MESSAGE, retry_after_s=retry_s)
                    yield ServerSentEvent(event="error", data=out)
                else:
                    await keep(service.redis, key, item, service.config.cache_ttl_s, service.clock())
                    yield ServerSentEvent(event="done", data=response(item, desk))
    except Exception:
        logger.exception("stream of farmer %s failed", who.farmer)
        yield ServerSentEvent(event="error", data=ErrorOut())


async def confirm_action(
    body: ConfirmRequest, service: ServiceDep, who: CallerDep, desk: DeskDep
) -> AskResponse:
    def resume() -> Awaitable[Trace]:
        return desk.agent.resume(
            body.thread_id, approved=body.approved, trace_file=service.trace_file
        )

    try:
        trace = await _charged(service, who, desk, resume)
    except NothingToConfirm:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "no action of this thread waits for a confirmation"
        ) from None
    if trace.stop_reason is StopReason.UNAVAILABLE:  # it acted: told, never refused with a 503
        _log_unavailable(trace, who)
    return response(trace, desk)  # it acted: never kept


async def internal_error(request: Request, error: Exception) -> JSONResponse:
    logger.error(
        "%s %s failed", request.method, request.url.path, exc_info=(type(error), error, None)
    )
    return JSONResponse(ErrorOut().model_dump(), status_code=500)


def response(trace: Trace, desk: FarmerDesk) -> AskResponse:
    """The request's end as the farmer reads it: no answer while it awaits the farmer."""
    answer = None if trace.awaiting else farmer_text(trace, desk.identity)
    return AskResponse.of(trace, answer)


async def _admit(service: Service, who: Caller) -> None:
    """Count the request against the key's window, then check the key's day: 429 past
    either, 503 when Redis cannot tell."""
    now, config = service.clock(), service.config
    try:
        wait = await over_rate(service.redis, who.key_id, config.rate_limit, now)
        reason = "too many requests"
        if wait is None:
            wait = await over_budget(service.redis, who.key_id, config.daily_budget_usd, now)
            reason = "the daily budget of this key is spent"
    except RedisError:
        logger.exception("limits of farmer %s not checked", who.farmer)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "the service cannot count requests now",
            headers={"Retry-After": str(REDIS_DOWN_RETRY_S)},
        ) from None
    if wait is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, reason, headers={"Retry-After": str(wait)}
        )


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
        trace.cost_usd,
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
    service: Service, who: Caller, desk: FarmerDesk, run: Callable[[], Awaitable[Trace]]
) -> Trace:
    """`run`, paid by the key: its most cost held before it, the rest given back at its end
    (limits.py). Cancelled mid-way, it keeps the hold; raising, it gets the hold back."""
    held, at = desk.agent.limits.max_cost_usd, service.clock()
    await _charge(service, who, held, at)
    try:
        trace = await run()
    except Exception:
        await _charge(service, who, -held, at)
        raise
    with anyio.CancelScope(shield=True):  # a farmer leaving now must not cost the whole hold
        await _charge(service, who, trace.cost_usd - held, at)
    return trace


async def _charge(service: Service, who: Caller, amount_usd: float, at: datetime) -> None:
    """The farmer is served either way: a failed charge goes to the log, not to the farmer."""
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
    )


async def _ask(
    desk: FarmerDesk, service: Service, question: str, on_event: EventSink | None
) -> Trace:
    trace, _ = await ask(
        desk.agent, desk.memory, Dialogue(), question, service.trace_file, on_event=on_event
    )
    return trace


def _token(step: int, text: str, desk: FarmerDesk) -> ServerSentEvent:
    shown = TokenOut(step=step, text=unmask(text, desk.identity))
    return ServerSentEvent(event="token", data=shown)


app = create_app()
