"""The service over HTTP (#49): a fake model and tools behind dependency_overrides, no network."""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from pathlib import Path

import anyio
import anyio.lowlevel
import httpx
import pytest
from anthropic.types import MessageParam, ToolParam

from src.agents.conversation import Memory
from src.agents.events import EventSink, TokenEvent
from src.agents.feedback import FeedbackStore
from src.agents.graph import Agent
from src.agents.limits import Limits, StopReason
from src.agents.memory import Summarizer
from src.agents.model import ChatModel, ModelTurn, TextSink
from src.agents.profile import ProfileStore
from src.agents.reminder_tool import save_reminder_tool
from src.agents.reminders import ReminderStore
from src.agents.tools import AgentTool
from src.agents.trace import Trace
from src.api.app import create_app
from src.api.schemas import MAX_QUESTION_CHARS, ErrorOut
from src.api.service import FarmerDesk, Service, farmers_in, get_service
from src.api.stream import MAX_TAG_CHARS, release, watched
from src.documents.masking import FarmerIdentity
from src.llm.calls import CallKind, ModelCallError
from src.servers.contract_access import ContractShelf
from tests.agent_fixtures import MEMORY, Clock, FakeModel, turn
from tests.agent_fixtures import ask as tool_request
from tests.test_agent_confirm import NOW, TODAY, remind
from tests.test_agent_graph import PRICES, SEARCH

LIMITS = Limits(
    max_steps=5, max_tokens=10_000, max_cost_usd=1.0, tool_timeout_s=1, request_timeout_s=60
)
FARM = "ФГ «Зелений Гай»"
IDENTITY = FarmerIdentity(farm=(FARM,))
# FakeModel streams a text in two halves: this one is cut inside the tag
TAGGED = "Договори [ГОСПОДАРСТВО]: k_001."
SHOWN = f"Договори {FARM}: k_001."
QUESTION = {"farmer": "farmer_a", "question": "Які в мене договори?"}

pytestmark = pytest.mark.anyio


def make_desk(
    model: ChatModel, tmp_path: Path, farmer: str = "farmer_a", tools: Sequence[AgentTool] = ()
) -> FarmerDesk:
    path = tmp_path / "profile.sqlite"
    profile = ProfileStore(path, farmer, MEMORY.fact_ttl_days)
    memory = Memory(
        summarizer=Summarizer(
            model=FakeModel(turn("не має викликатися")),
            prompt="Стисни розмову.",
            prompt_version="v1",
            prices=PRICES,
            memory=MEMORY,
        ),
        profile=profile,
        feedback=FeedbackStore(path, farmer, 180, 5),
    )
    agent = Agent(
        model=model,
        tools=(SEARCH, *tools),
        system="Ти помічник фермера.",
        limits=LIMITS,
        prices=PRICES,
        model_name="haiku-5.5",
        prompt_version="v1",
        clock=Clock(),
    )
    return FarmerDesk(agent=agent, memory=memory, identity=IDENTITY)


def serve(*desks: tuple[str, FarmerDesk]) -> httpx.AsyncClient:
    app = create_app()
    service = Service(desks=dict(desks))
    app.dependency_overrides[get_service] = lambda: service
    # a 500 is checked as the farmer gets it, not raised into the test
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
def reminder_tool(tmp_path: Path) -> AgentTool:
    """save_reminder of farmer_a, with the contract k_001 on the shelf."""
    (tmp_path / "contracts" / "farmer_a").mkdir(parents=True)
    (tmp_path / "contracts" / "farmer_a" / "k_001.pdf").write_bytes(b"%PDF-1.7")
    return save_reminder_tool(
        ReminderStore(tmp_path / "outbox", "farmer_a"),
        ContractShelf(tmp_path / "contracts", "farmer_a"),
        today=lambda: TODAY,
        now=lambda: NOW,
    )


@pytest.fixture
def model() -> FakeModel:
    return FakeModel(turn("Шукаю.", tool_request(query="договори")), turn(TAGGED))


@pytest.fixture
async def client(model: FakeModel, tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        yield client


def events(body: str) -> list[tuple[str, dict[str, object]]]:
    """The SSE events of a body as (event, data); the keep-alive comments are skipped."""
    parsed = []
    for block in body.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        fields = dict(line.split(": ", 1) for line in lines)
        if fields:
            parsed.append((fields["event"], json.loads(fields["data"])))
    return parsed


# --- /ask


async def test_ask_answers_as_json_with_the_farmers_details_back(
    client: httpx.AsyncClient,
) -> None:
    reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 200
    body = reply.json()
    assert body["answer"] == SHOWN
    assert body["stop_reason"] == StopReason.ANSWERED
    assert body["steps"] == 2
    assert body["awaiting"] == []
    assert body["cost_usd"] > 0


@pytest.mark.parametrize(
    "path, payload",
    [
        ("/ask", {"farmer": "farmer_a", "question": "   "}),
        ("/ask", {"farmer": "farmer_a", "question": "п" * (MAX_QUESTION_CHARS + 1)}),
        ("/ask", {"question": "Які в мене договори?"}),
        ("/ask", {**QUESTION, "model": "opus"}),
        ("/ask", {**QUESTION, "farmer": "../farmer_a"}),
        ("/ask", {**QUESTION, "farmer": "farmer_z"}),  # well formed, but not served
        ("/ask/stream", {**QUESTION, "farmer": "farmer_z"}),
        ("/confirm", {"farmer": "farmer_a", "thread_id": "a" * 32, "approved": "так"}),
        ("/confirm", {"farmer": "farmer_a", "thread_id": "../x", "approved": True}),
    ],
    ids=[
        "blank question",
        "question too long",
        "no farmer",
        "unknown field",
        "farmer as a path",
        "unknown farmer",
        "unknown farmer, stream",
        "yes as text",
        "thread as a path",
    ],
)
async def test_a_bad_request_is_a_422_before_any_model_call(
    client: httpx.AsyncClient, model: FakeModel, path: str, payload: dict[str, object]
) -> None:
    reply = await client.post(path, json=payload)

    assert reply.status_code == 422
    assert model.requests == []


async def test_a_broken_service_is_a_500_with_a_message_for_the_farmer(tmp_path: Path) -> None:
    # a bad key: the request itself is wrong, the agent raises it (graph.py)
    error = ModelCallError(CallKind.STATUS, "invalid x-api-key sk-ant-secret", 401)
    async with serve(("farmer_a", make_desk(FakeModel(error), tmp_path))) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 500
    assert reply.json() == ErrorOut().model_dump()
    assert "sk-ant" not in reply.text


# --- /ask/stream


async def test_the_stream_tells_tokens_and_steps_in_order_then_done(
    client: httpx.AsyncClient,
) -> None:
    reply = await client.post("/ask/stream", json=QUESTION)

    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/event-stream")
    told = events(reply.text)
    kinds = [kind for kind, _ in told]
    assert kinds == ["token", "token", "step", "token", "token", "step", "done"]
    assert told[2][1] == {"step": 1, "tools": ["search_corpus"]}
    answer = [data["text"] for kind, data in told if kind == "token" and data["step"] == 2]
    # the tag cut between two chunks came back whole, then unmasked
    assert "".join(map(str, answer)) == SHOWN
    assert told[-1][1]["answer"] == SHOWN


async def test_a_failure_mid_stream_ends_it_with_an_error_event(tmp_path: Path) -> None:
    error = ModelCallError(CallKind.STATUS, "invalid x-api-key sk-ant-secret", 401)
    model = FakeModel(turn("Шукаю.", tool_request(query="договори")), error)
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        reply = await client.post("/ask/stream", json=QUESTION)

    told = events(reply.text)
    assert [kind for kind, _ in told] == ["token", "token", "step", "error"]
    assert told[-1][1] == ErrorOut().model_dump()
    assert "sk-ant" not in reply.text


class StallingModel:
    """Writes one chunk, then waits for ever, as a slow model does; notes being cancelled."""

    def __init__(self) -> None:
        self.cancelled = asyncio.Event()

    async def call(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        tools: Sequence[ToolParam],
        on_text: TextSink | None = None,
    ) -> ModelTurn:
        if on_text is not None:
            on_text("Шукаю ")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        raise AssertionError("unreachable")


async def test_a_farmer_gone_mid_stream_cancels_the_model_call(tmp_path: Path) -> None:
    # driven by hand: the ASGI client of the tests reads a whole body, it cannot leave early
    model = StallingModel()
    app = create_app()
    service = Service(desks={"farmer_a": make_desk(model, tmp_path)})
    app.dependency_overrides[get_service] = lambda: service
    first_token = asyncio.Event()
    incoming: list[dict[str, object]] = [
        {"type": "http.request", "body": json.dumps(QUESTION).encode()}
    ]

    async def receive() -> dict[str, object]:
        if incoming:
            return incoming.pop(0)
        await first_token.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        if b"event: token" in message.get("body", b""):  # type: ignore[operator]
            first_token.set()

    async with asyncio.timeout(5):
        await app(stream_scope(), receive, send)  # type: ignore[arg-type]

    assert first_token.is_set()
    assert model.cancelled.is_set()


def stream_scope() -> dict[str, object]:
    scope: dict[str, object] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ask/stream",
        "raw_path": b"/ask/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    return scope


# --- /confirm


async def test_an_action_waits_for_the_yes_given_in_confirm_and_only_once(
    tmp_path: Path, reminder_tool: AgentTool
) -> None:
    answer = turn("Готово: нагадаю 15 грудня.")
    model = FakeModel(turn("Збережу.", remind()), answer)  # type: ignore[arg-type]
    desk = make_desk(model, tmp_path, tools=(reminder_tool,))
    async with serve(("farmer_a", desk)) as client:
        asked = (await client.post("/ask", json=QUESTION)).json()
        confirm = {"farmer": "farmer_a", "thread_id": asked["thread_id"], "approved": True}

        done = await client.post("/confirm", json=confirm)
        again = await client.post("/confirm", json=confirm)

    assert asked["stop_reason"] == StopReason.AWAITING_CONFIRMATION
    assert asked["answer"] is None
    assert [action["tool"] for action in asked["awaiting"]] == ["save_reminder"]
    assert done.status_code == 200
    assert done.json()["answer"] == "Готово: нагадаю 15 грудня."
    assert again.status_code == 409


async def test_a_farmer_cannot_confirm_the_action_of_another(
    tmp_path: Path, reminder_tool: AgentTool
) -> None:
    model = FakeModel(turn("Збережу.", remind()), turn("Готово."))  # type: ignore[arg-type]
    own = make_desk(model, tmp_path, tools=(reminder_tool,))
    other = make_desk(FakeModel(turn("ok")), tmp_path / "b", farmer="farmer_b")
    (tmp_path / "b").mkdir()
    async with serve(("farmer_a", own), ("farmer_b", other)) as client:
        asked = (await client.post("/ask", json=QUESTION)).json()
        confirm = {"farmer": "farmer_b", "thread_id": asked["thread_id"], "approved": True}

        reply = await client.post("/confirm", json=confirm)

    assert reply.status_code == 409


# --- a tag cut between two chunks


@pytest.mark.parametrize(
    "held, text, shown, kept",
    [
        ("", "Договори [ГОСПО", "Договори ", "[ГОСПО"),
        ("[ГОСПО", "ДАРСТВО]: k_001.", "[ГОСПОДАРСТВО]: k_001.", ""),
        ("", "без тегів", "без тегів", ""),
        ("", "[S1] і [", "[S1] і ", "["),
        ("", "[" + "x" * MAX_TAG_CHARS, "[" + "x" * MAX_TAG_CHARS, ""),  # no tag of ours
    ],
)
def test_a_cut_tag_is_held_until_its_end_comes(held: str, text: str, shown: str, kept: str) -> None:
    assert release(held, text) == (shown, kept)


# --- the farmers the service opens


def test_a_farmer_is_served_only_with_a_folder_and_a_playbook(tmp_path: Path) -> None:
    root, playbooks = tmp_path / "farmers", tmp_path / "playbooks"
    for farmer in ("farmer_a", "farmer_b", "farmer_c", "Not A Farmer"):
        (root / farmer).mkdir(parents=True)
    playbooks.mkdir()
    for farmer in ("farmer_a", "farmer_c", "farmer_d"):  # farmer_d has no contracts' folder
        (playbooks / f"{farmer}.yaml").write_text("{}", encoding="utf-8")

    assert farmers_in(root, playbooks) == ("farmer_a", "farmer_c")


def test_no_farmer_to_serve_stops_the_start(tmp_path: Path) -> None:
    (tmp_path / "farmers" / "farmer_b").mkdir(parents=True)

    with pytest.raises(RuntimeError, match="no farmers"):
        farmers_in(tmp_path / "farmers", tmp_path / "playbooks")


# --- leaving a watched run


async def test_leaving_early_waits_for_the_run_to_stop_even_when_cancelled() -> None:
    # FastAPI cancels a stream through anyio, which cancels every await after it: the wait for
    # the run must be shielded, or the run would go on unseen while the request is already gone
    stopped = asyncio.Event()

    async def run(sink: EventSink) -> Trace:
        sink(TokenEvent(step=1, text="Шукаю"))
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)  # closing the model's stream takes a moment
            stopped.set()
            raise
        raise AssertionError("unreachable")

    with anyio.CancelScope() as scope:
        async with aclosing(watched(run)) as events:
            async for _ in events:
                scope.cancel()
                await anyio.lowlevel.checkpoint()  # the cancellation lands here

    assert stopped.is_set()


class FailsMidText:
    """Writes the start of a tag, then the API breaks off: a transient error, no step ends."""

    async def call(
        self,
        *,
        system: str,
        messages: Sequence[MessageParam],
        tools: Sequence[ToolParam],
        on_text: TextSink | None = None,
    ) -> ModelTurn:
        if on_text is not None:
            on_text("Ваше [ГОСПО")
        raise ModelCallError(CallKind.STATUS, "overloaded", 529)


async def test_text_held_for_a_tag_is_not_lost_when_the_model_breaks_off(tmp_path: Path) -> None:
    async with serve(("farmer_a", make_desk(FailsMidText(), tmp_path))) as client:
        reply = await client.post("/ask/stream", json=QUESTION)

    told = events(reply.text)
    assert [kind for kind, _ in told] == ["token", "token", "done"]
    assert "".join(str(data["text"]) for kind, data in told if kind == "token") == "Ваше [ГОСПО"
    assert told[-1][1]["stop_reason"] == StopReason.ERROR
