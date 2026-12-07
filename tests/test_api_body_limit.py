"""The size of a request's body, and the key of an upload, told before the body is read
(src/api/body_limit.py): a fake ASGI app under the middleware, then the service over HTTP."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.types import Message, Receive, Scope, Send

from src.api.body_limit import MAX_JSON_BODY_BYTES, BodyLimit
from src.api.schemas import MAX_QUESTION_CHARS
from tests.agent_fixtures import FakeModel, turn
from tests.test_api import KEY_A, make_desk, make_service, serve

pytestmark = pytest.mark.anyio

LIMITS = {"/contracts": 1000, "/ask": 100}
KEYED = frozenset({"/contracts"})


class Recorder:
    """The app under the middleware, and the body's channel: whether either was reached."""

    def __init__(self) -> None:
        self.app_called = False
        self.body_read = False
        self.sent: list[Message] = []

    async def app(self, scope: Scope, receive: Receive, send: Send) -> None:
        self.app_called = True

    async def receive(self) -> Message:
        self.body_read = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(self, message: Message) -> None:
        self.sent.append(message)

    @property
    def status(self) -> int | None:
        starts = [m for m in self.sent if m["type"] == "http.response.start"]
        return starts[0]["status"] if starts else None


def scope_of(path: str, headers: dict[str, str], tmp_path: Path, method: str = "POST") -> Scope:
    service = make_service(("farmer_a", make_desk(FakeModel(turn("ok")), tmp_path)))
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()],
        "app": SimpleNamespace(state=SimpleNamespace(service=service)),
    }


async def call(scope: Scope) -> Recorder:
    recorder = Recorder()
    gate = BodyLimit(recorder.app, limits=LIMITS, keyed=KEYED)
    await gate(scope, recorder.receive, recorder.send)
    return recorder


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Content-Length": "5000"}, 401),  # no key: refused before its size is even weighed
        ({"Content-Length": "500", "X-API-Key": "not-a-key"}, 401),
        ({"Content-Length": "5000", "X-API-Key": KEY_A}, 413),
        ({"Content-Length": "²", "X-API-Key": KEY_A}, 413),  # "²".isdigit(), but no int
        ({"Transfer-Encoding": "chunked", "X-API-Key": KEY_A}, 411),
    ],
    ids=["no key", "unknown key", "too large", "not ascii digits", "chunked"],
)
async def test_an_upload_refused_by_its_headers_never_has_its_body_read(
    tmp_path: Path, headers: dict[str, str], status: int
) -> None:
    recorder = await call(scope_of("/contracts", headers, tmp_path))

    assert recorder.status == status
    assert not recorder.body_read
    assert not recorder.app_called


async def test_an_upload_of_a_known_key_within_the_limit_goes_on(tmp_path: Path) -> None:
    headers = {"Content-Length": "500", "X-API-Key": KEY_A}

    recorder = await call(scope_of("/contracts", headers, tmp_path))

    assert recorder.app_called
    assert recorder.status is None  # the app replies, not the middleware


async def test_a_question_is_weighed_but_its_key_is_left_to_the_route(tmp_path: Path) -> None:
    small = await call(scope_of("/ask", {"Content-Length": "50"}, tmp_path))
    large = await call(scope_of("/ask", {"Content-Length": "500"}, tmp_path))

    assert small.app_called  # no key here: the route's 401 is counted as the others are
    assert large.status == 413 and not large.body_read


@pytest.mark.parametrize(("path", "method"), [("/jobs/abc", "POST"), ("/contracts", "GET")])
async def test_other_paths_and_methods_pass_untouched(
    tmp_path: Path, path: str, method: str
) -> None:
    recorder = await call(scope_of(path, {}, tmp_path, method=method))

    assert recorder.app_called


@pytest.mark.parametrize("path", ["/ask", "/ask/stream", "/confirm"])
async def test_a_json_body_over_64_kb_is_a_413_before_any_model_call(
    tmp_path: Path, path: str
) -> None:
    model = FakeModel(turn("ok"))
    body = b'{"question": "' + b"x" * MAX_JSON_BODY_BYTES + b'"}'
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        reply = await client.post(path, content=body, headers={"Content-Type": "application/json"})

    assert reply.status_code == 413
    assert model.requests == []


async def test_a_413_carries_the_trace_id_and_is_counted(tmp_path: Path) -> None:
    async with serve(("farmer_a", make_desk(FakeModel(turn("ok")), tmp_path))) as client:
        reply = await client.post("/ask", content=b"x" * (MAX_JSON_BODY_BYTES + 1))
        page = (await client.get("/metrics")).text

    assert reply.headers["X-Trace-Id"]
    assert 'garman_requests_total{code="413",route="/ask"} 1.0' in page


def test_the_json_limit_holds_the_longest_question() -> None:
    # a character is at most 6 bytes in JSON (a \uXXXX escape); the rest is the braces and key
    assert MAX_QUESTION_CHARS * 6 + 1024 < MAX_JSON_BODY_BYTES
