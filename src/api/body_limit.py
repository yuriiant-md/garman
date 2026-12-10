"""What a POST may send, told by its headers before a byte of its body is read (#55).

FastAPI reads a request's body before it runs the route's dependencies: a JSON body into memory,
a form's file into a temporary file. So the key check of `caller` (app.py) comes after the
whole body is in, and without a limit anyone could make the service take in a gigabyte. This
middleware stands before that:

- each POST route has its size: a question is at most MAX_QUESTION_CHARS, so its JSON fits in
  MAX_JSON_BODY_BYTES; a contract in MAX_UPLOAD_BYTES and its form. Over it: 413. The size is
  read from Content-Length; a body without one (chunked) is a 411 on these routes, as a client
  sending a file or a JSON says its length (curl, browsers, httpx);
- an upload also shows a known key first, else 401 before its body is read. Its key is
  looked up in the service the lifespan put on the app's state, the one `get_service` gives.
  A question's route keeps its own check: its 401 is counted with the request's other
  refusals, and its body is small.

Added inside ObservedRequests, so a refusal here has a trace id and is counted in /metrics.
uvicorn may close the connection after the refusal, as the body is left unread: a client
still sending a large file can see the connection reset rather than the 413.
"""

from collections.abc import Mapping

from fastapi import status
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

API_KEY_HEADER = "x-api-key"  # app.py api_key: X-API-Key
# A question of MAX_QUESTION_CHARS (2000) is at most 12 KB of JSON, each character a \uXXXX
MAX_JSON_BODY_BYTES = 64 * 1024


class BodyLimit:
    def __init__(self, app: ASGIApp, limits: Mapping[str, int], keyed: frozenset[str]) -> None:
        self.app = app
        self.limits = dict(limits)  # POST path → the most bytes its body may have
        self.keyed = keyed  # POST paths that show a known key before their body is read

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or scope["method"] != "POST" or path not in self.limits:
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        refusal = self._refusal(scope, headers, path)
        if refusal is None:
            await self.app(scope, receive, send)
            return
        code, detail = refusal
        extra = {"WWW-Authenticate": "APIKey"} if code == status.HTTP_401_UNAUTHORIZED else None
        await JSONResponse({"detail": detail}, status_code=code, headers=extra)(
            scope, receive, send
        )

    def _refusal(self, scope: Scope, headers: Headers, path: str) -> tuple[int, str] | None:
        if path in self.keyed and not _known_key(scope, headers.get(API_KEY_HEADER)):
            return status.HTTP_401_UNAUTHORIZED, "a known API key is needed in X-API-Key"
        length = headers.get("content-length")
        if length is None:
            return status.HTTP_411_LENGTH_REQUIRED, "send the body with a Content-Length"
        # "²".isdigit() is true, yet int("²") raises: digits of ASCII only
        if not (length.isascii() and length.isdigit()) or int(length) > self.limits[path]:
            return status.HTTP_413_CONTENT_TOO_LARGE, "the request body is too large"
        return None


def _known_key(scope: Scope, key: str | None) -> bool:
    """The key names a farmer of the service's list; no service yet (the lifespan has not
    put it on the app) lets the request on, to the route's own check."""
    service = getattr(scope["app"].state, "service", None)
    if service is None:
        return True
    return service.keys.caller(key) is not None
