"""The service: the stage 3 agent over HTTP (#49).

    make serve                                  # http://127.0.0.1:8000/docs
    curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \\
         -d '{"farmer": "farmer_c", "question": "Які в мене договори?"}'

- POST /ask: the answer as one JSON (AskResponse) when the run ends.
- POST /ask/stream: Server-Sent Events as the run goes: `token` (the model's text, chunk by
  chunk), `step` (a model call ended, with the tools it asked for), then `done` (the same
  AskResponse) or `error` (something broke mid-way; the details are in the log).
  A farmer gone mid-way (the connection closed) cancels the run, and the model stops writing.
  /ask has no such check: a run it started goes on to its end, so a client that may leave early
  uses the stream.
- POST /confirm: the farmer's yes or no to the actions an answer awaits (`awaiting`), as JSON.
  The farmer's answer comes from this request only: no tool or text of the model can give it.
  A second answer to the same question, or a thread of no such question, is a 409.

A request the schemas refuse is a 422 before any model call; an unknown farmer too. A failure
of the service itself is a 500 with a message for the farmer, and the error in the log.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from src.agents.conversation import ask, farmer_text
from src.agents.events import EventSink, StepEvent, TokenEvent
from src.agents.graph import NothingToConfirm
from src.agents.memory import Dialogue
from src.agents.trace import Trace
from src.api.schemas import AskRequest, AskResponse, ConfirmRequest, ErrorOut, TokenOut
from src.api.service import FarmerDesk, Service, get_service, lifespan
from src.api.stream import release, watched
from src.documents.masking import unmask

logger = logging.getLogger(__name__)

ServiceDep = Annotated[Service, Depends(get_service)]


def asking_desk(body: AskRequest, service: ServiceDep) -> FarmerDesk:
    return service.desk(body.farmer)


def confirming_desk(body: ConfirmRequest, service: ServiceDep) -> FarmerDesk:
    return service.desk(body.farmer)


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
    body: AskRequest,
    service: ServiceDep,
    desk: Annotated[FarmerDesk, Depends(asking_desk)],
) -> AskResponse:
    trace = await _ask(desk, service, body.question, on_event=None)
    return response(trace, desk)


async def ask_streamed(
    body: AskRequest,
    service: ServiceDep,
    desk: Annotated[FarmerDesk, Depends(asking_desk)],
) -> AsyncIterator[ServerSentEvent]:
    held, step = "", 1  # the start of a tag cut between two chunks (stream.release), and its step
    run = watched(lambda sink: _ask(desk, service, body.question, sink))
    try:
        async with aclosing(run) as told:
            async for item in told:
                if isinstance(item, TokenEvent):
                    text, held = release(held, item.text)
                    step = item.step
                    if text:
                        yield _token(step, text, desk)
                    continue
                if held:  # the step's text has ended (a step, or a model that broke off)
                    yield _token(step, held, desk)
                    held = ""
                if isinstance(item, StepEvent):
                    yield ServerSentEvent(event="step", data=item.model_dump(exclude={"kind"}))
                else:
                    yield ServerSentEvent(event="done", data=response(item, desk))
    except Exception:
        logger.exception("stream of farmer %s failed", body.farmer)
        yield ServerSentEvent(event="error", data=ErrorOut())


async def confirm_action(
    body: ConfirmRequest,
    service: ServiceDep,
    desk: Annotated[FarmerDesk, Depends(confirming_desk)],
) -> AskResponse:
    try:
        trace = await desk.agent.resume(
            body.thread_id, approved=body.approved, trace_file=service.trace_file
        )
    except NothingToConfirm:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "no action of this thread waits for a confirmation"
        ) from None
    return response(trace, desk)


async def internal_error(request: Request, error: Exception) -> JSONResponse:
    logger.error(
        "%s %s failed", request.method, request.url.path, exc_info=(type(error), error, None)
    )
    return JSONResponse(ErrorOut().model_dump(), status_code=500)


def response(trace: Trace, desk: FarmerDesk) -> AskResponse:
    """The request's end as the farmer reads it: no answer while it awaits the farmer."""
    answer = None if trace.awaiting else farmer_text(trace, desk.identity)
    return AskResponse.of(trace, answer)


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
