"""Each HTTP request of the service, seen from outside (#54): its trace id, its code, its time.

A pure ASGI middleware, not Starlette's BaseHTTPMiddleware: that one runs the app in a task of
its own and holds a streamed body, while this one only wraps `send`. For each request it:
- gives a new trace id and opens the request's scope (stages.py): the code of the request, its
  tasks and its worker threads see the id and add to the request's clock of stages;
- puts the id in the X-Trace-Id header of the reply, a 401, a 422 or a 429 too: what the farmer
  quotes in a complaint, to find the trace line and the log lines of that request;
- counts the request in flight while it runs, then its route, its code and its seconds: the time
  to the reply's last byte (for a stream, its last event). Work the app does after the reply
  (a BackgroundTask: the upload's job, #55) is in flight, but not in the request's seconds.

The route is the app's route the path matches, "/jobs/{job_id}" for /jobs/<id>, else "other": a
label of every path probed would grow without end. A failure that ends as a 500 comes out of the app as an exception: the 500 is
written outside this middleware, by Starlette's handler (app.py internal_error), after the
scope is gone; so the id is also kept in the request's state, for that handler's header and
log line. A client gone before any reply is counted as 499, not as the server's 500.
"""

import asyncio
import time
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.routing import compile_path
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.observability.metrics import Metrics
from src.observability.stages import request_scope

TRACE_HEADER = "X-Trace-Id"
TRACE_STATE = "trace_id"  # in the request's state: request.state.trace_id
OTHER_ROUTE = "other"
INTERNAL_ERROR = 500
CLIENT_CLOSED = 499  # nginx's code for a client gone before the reply


class ObservedRequests:
    def __init__(self, app: ASGIApp, metrics: Metrics, routes: frozenset[str]) -> None:
        self.app = app
        self.metrics = metrics
        # each route's path with the pattern Starlette's router matches it by
        self.routes = tuple((route, compile_path(route)[0]) for route in sorted(routes))

    def route_of(self, path: str) -> str:
        return next((route for route, pattern in self.routes if pattern.match(path)), OTHER_ROUTE)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        trace_id = uuid4().hex
        # for the 500 handler, which runs outside this middleware, after its scope is gone
        scope.setdefault("state", {})[TRACE_STATE] = trace_id
        code = INTERNAL_ERROR  # until the app starts a reply
        replied = False
        sent_at: float | None = None  # the reply's last byte

        async def send_with_id(message: Message) -> None:
            nonlocal code, replied, sent_at
            if message["type"] == "http.response.start":
                code, replied = message["status"], True
                MutableHeaders(scope=message).append(TRACE_HEADER, trace_id)
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                sent_at = time.perf_counter()

        route = self.route_of(scope["path"])
        started = time.perf_counter()
        try:
            with request_scope(trace_id), self.metrics.in_flight.track_inprogress():
                await self.app(scope, receive, send_with_id)
        except asyncio.CancelledError:
            if not replied:  # the client left before any reply: not the server's error
                code = CLIENT_CLOSED
            raise
        finally:
            ended = sent_at if sent_at is not None else time.perf_counter()
            self.metrics.request_done(route, code, ended - started)
