"""The service over HTTP (#49, #50): a fake model, tools and Redis behind dependency_overrides,
no network."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anthropic
import anyio
import anyio.lowlevel
import fakeredis
import httpx
import pytest
from anthropic.types import MessageParam, ToolParam
from fastapi import FastAPI
from redis.exceptions import ConnectionError as RedisConnectionError

from src.agents.conversation import Memory
from src.agents.events import EventSink, TokenEvent
from src.agents.feedback import FeedbackStore
from src.agents.graph import Agent
from src.agents.limits import FallbackConfig, Limits, StopReason, Waiting, load_agent_config
from src.agents.memory import Summarizer
from src.agents.model import AnthropicChatModel, ChatModel, ModelChoice, ModelTurn, TextSink
from src.agents.profile import FactKey, ProfileStore
from src.agents.reminder_tool import save_reminder_tool
from src.agents.reminders import ReminderStore
from src.agents.tools import AgentTool
from src.agents.trace import Trace
from src.api.app import create_app
from src.api.config import RateLimit, ServiceConfig
from src.api.keys import key_hash, parse_keys
from src.api.limits import charge, until_midnight
from src.api.schemas import MAX_QUESTION_CHARS, ErrorOut
from src.api.service import (
    FarmerDesk,
    Service,
    fallback_models,
    farmers_in,
    load_fallback,
)
from src.api.stream import release, watched
from src.documents.masking import FarmerIdentity, mask_contacts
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
QUESTION = {"question": "Які в мене договори?"}
OVERLOADED = ModelCallError(CallKind.STATUS, "overloaded", 529)

KEY_A, KEY_B, KEY_Z = "key-of-farmer-a", "key-of-farmer-b", "key-of-farmer-z"
# farmer_z has a key, but no desk: the service does not serve them
KEYS = parse_keys(
    f"farmer_a:{key_hash(KEY_A)},farmer_b:{key_hash(KEY_B)},farmer_z:{key_hash(KEY_Z)}"
)
CONFIG = ServiceConfig(
    rate_limit=RateLimit(requests=10, window_s=60),
    daily_budget_usd=1.0,
    cache_ttl_s=600,
    waiting=Waiting(ttl_s=3600, max_threads=5),
    unavailable_retry_s=60,
)
CLOCK_AT = datetime(2026, 12, 5, 23, 0, 15, tzinfo=UTC)  # 45 s to the next minute window

pytestmark = pytest.mark.anyio


def make_desk(
    model: ChatModel,
    tmp_path: Path,
    farmer: str = "farmer_a",
    tools: Sequence[AgentTool] = (),
    prompt_version: str = "v1",
    fallback: ChatModel | None = None,
    fallback_max_cost_usd: float | None = None,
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
        prompt_version=prompt_version,
        clock=Clock(),
        fallbacks=()
        if fallback is None
        else (ModelChoice("haiku-4.5", fallback, PRICES, max_cost_usd=fallback_max_cost_usd),),
    )
    contracts = tmp_path / "contracts" / farmer
    return FarmerDesk(agent=agent, memory=memory, identity=IDENTITY, contracts=contracts)


def make_service(
    *desks: tuple[str, FarmerDesk],
    redis: fakeredis.FakeAsyncRedis | None = None,
    config: ServiceConfig = CONFIG,
    clock_at: datetime = CLOCK_AT,
) -> Service:
    return Service(
        desks=dict(desks),
        redis=redis if redis is not None else fakeredis.FakeAsyncRedis(),
        config=config,
        keys=KEYS,
        clock=lambda: clock_at,
    )


def serve(
    *desks: tuple[str, FarmerDesk],
    key: str | None = KEY_A,
    redis: fakeredis.FakeAsyncRedis | None = None,
    config: ServiceConfig = CONFIG,
    clock_at: datetime = CLOCK_AT,
) -> httpx.AsyncClient:
    """A client of a service of `desks`, sending `key` (None: no key at all)."""
    app = create_app()
    service = make_service(*desks, redis=redis, config=config, clock_at=clock_at)
    app.state.service = service
    # a 500 is checked as the farmer gets it, not raised into the test
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    headers = {"X-API-Key": key} if key is not None else {}
    return httpx.AsyncClient(transport=transport, base_url="http://test", headers=headers)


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
        ("/ask", {"question": "   "}),
        ("/ask", {"question": "п" * (MAX_QUESTION_CHARS + 1)}),
        ("/ask", {**QUESTION, "model": "opus"}),
        ("/ask", {**QUESTION, "farmer": "farmer_b"}),  # the key names the farmer, not the body
        ("/ask/stream", {**QUESTION, "farmer": "farmer_b"}),
        ("/confirm", {"thread_id": "a" * 32, "approved": "так"}),
        ("/confirm", {"thread_id": "../x", "approved": True}),
        ("/confirm", {"farmer": "farmer_b", "thread_id": "a" * 32, "approved": True}),
    ],
    ids=[
        "blank question",
        "question too long",
        "unknown field",
        "farmer in the body",
        "farmer in the body, stream",
        "yes as text",
        "thread as a path",
        "farmer in the body, confirm",
    ],
)
async def test_a_bad_request_is_a_422_before_any_model_call(
    client: httpx.AsyncClient, model: FakeModel, path: str, payload: dict[str, object]
) -> None:
    reply = await client.post(path, json=payload)

    assert reply.status_code == 422
    assert model.requests == []


# --- the API key, the limit and the budget (#50)

ENDPOINTS = [
    ("/ask", QUESTION),
    ("/ask/stream", QUESTION),
    ("/confirm", {"thread_id": "a" * 32, "approved": True}),
]


@pytest.mark.parametrize("key", [None, "", "not-a-key", key_hash(KEY_A)])
@pytest.mark.parametrize("path, payload", ENDPOINTS)
async def test_no_key_or_an_unknown_one_is_a_401_before_any_model_call(
    tmp_path: Path, key: str | None, path: str, payload: dict[str, object]
) -> None:
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path)), key=key) as client:
        reply = await client.post(path, json=payload)

    assert reply.status_code == 401
    assert model.requests == []


@pytest.mark.parametrize("path, payload", ENDPOINTS)
async def test_a_key_of_a_farmer_not_served_is_a_403(
    client: httpx.AsyncClient, path: str, payload: dict[str, object]
) -> None:
    reply = await client.post(path, json=payload, headers={"X-API-Key": KEY_Z})

    assert reply.status_code == 403


async def test_a_farmer_not_served_is_a_403_before_any_count(tmp_path: Path) -> None:
    server = fakeredis.FakeServer()
    redis = fakeredis.FakeAsyncRedis(server=server)
    desk = make_desk(FakeModel(turn(TAGGED)), tmp_path)
    async with serve(("farmer_a", desk), key=KEY_Z, redis=redis) as client:
        counted = await client.post("/ask", json=QUESTION)
        server.connected = False
        no_redis = await client.post("/ask", json=QUESTION)

    assert counted.status_code == no_redis.status_code == 403
    server.connected = True
    assert await redis.keys("*") == []


async def test_ten_requests_pass_then_a_429_tells_when_to_come_back(tmp_path: Path) -> None:
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        passed = [
            (await client.post("/ask", json={"question": f"Питання {n}"})).status_code
            for n in range(10)
        ]
        refused = await client.post("/ask", json={"question": "Питання 10"})

    assert passed == [200] * 10
    assert refused.status_code == 429
    assert refused.headers["Retry-After"] == "45"
    assert len(model.requests) == 10  # the eleventh never reached the model


async def test_each_key_has_its_own_limit(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    desks = (
        ("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)),
        ("farmer_b", make_desk(FakeModel(turn("ok")), tmp_path / "b", farmer="farmer_b")),
    )
    async with serve(*desks, redis=redis) as client:
        for n in range(11):
            await client.post("/ask", json={"question": f"Питання {n}"})
    async with serve(*desks, key=KEY_B, redis=redis) as other:
        reply = await other.post("/ask", json=QUESTION)

    assert reply.status_code == 200


async def test_a_spent_budget_is_a_429_until_midnight(tmp_path: Path) -> None:
    model = FakeModel(turn(TAGGED))
    tiny = CONFIG.model_copy(update={"daily_budget_usd": 1e-6})  # one request spends it
    async with serve(("farmer_a", make_desk(model, tmp_path)), config=tiny) as client:
        first = await client.post("/ask", json=QUESTION)
        second = await client.post("/ask/stream", json={"question": "Інше питання"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["Retry-After"] == str(until_midnight(CLOCK_AT))
    assert len(model.requests) == 1


async def test_a_run_is_charged_to_the_key_by_its_real_cost(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    async with serve(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)), redis=redis) as c:
        cost = (await c.post("/ask", json=QUESTION)).json()["cost_usd"]

    [day] = await redis.keys("budget:*")
    assert float(await redis.get(day)) == pytest.approx(cost)
    assert key_hash(KEY_A) in day.decode()


async def test_no_redis_is_a_503_and_no_model_call(tmp_path: Path) -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    model = FakeModel(turn(TAGGED))
    gone = fakeredis.FakeAsyncRedis(server=server)
    async with serve(("farmer_a", make_desk(model, tmp_path)), redis=gone) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 503
    assert "Retry-After" in reply.headers
    assert model.requests == []


# --- the answer cache (#50)


async def test_the_same_question_again_is_answered_from_the_cache_for_free(
    tmp_path: Path,
) -> None:
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        first = (await client.post("/ask", json=QUESTION)).json()
        again = (await client.post("/ask", json={"question": "  які в мене ДОГОВОРИ "})).json()

    assert len(model.requests) == 1
    assert first["cached"] is False
    assert again["cached"] is True
    assert again["answer"] == first["answer"] == SHOWN
    assert again["cost_usd"] == 0
    assert again["request_id"] != first["request_id"]


async def test_a_cached_answer_streams_as_one_token_then_done(tmp_path: Path) -> None:
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        await client.post("/ask", json=QUESTION)
        reply = await client.post("/ask/stream", json=QUESTION)

    told = events(reply.text)
    assert [kind for kind, _ in told] == ["token", "done"]
    assert told[0][1] == {"step": 1, "text": SHOWN}
    assert told[1][1]["cached"] is True
    assert len(model.requests) == 1


async def test_a_streamed_answer_is_cached_too(tmp_path: Path) -> None:
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        await client.post("/ask/stream", json=QUESTION)
        again = (await client.post("/ask", json=QUESTION)).json()

    assert again["cached"] is True
    assert len(model.requests) == 1


async def test_a_new_prompt_version_misses_the_cache(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    old, new = FakeModel(turn(TAGGED)), FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(old, tmp_path)), redis=redis) as client:
        await client.post("/ask", json=QUESTION)
    newer = make_desk(new, tmp_path, prompt_version="v2")
    async with serve(("farmer_a", newer), redis=redis) as client:
        reply = (await client.post("/ask", json=QUESTION)).json()

    assert reply["cached"] is False
    assert len(new.requests) == 1


async def test_an_error_is_never_cached(tmp_path: Path) -> None:
    model = FakeModel(turn("", finish="max_tokens"), turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        failed = (await client.post("/ask", json=QUESTION)).json()
        retried = (await client.post("/ask", json=QUESTION)).json()

    assert failed["stop_reason"] == StopReason.ERROR
    assert retried["stop_reason"] == StopReason.ANSWERED
    assert retried["cached"] is False


# --- the provider down (#52)


async def test_the_fallback_answers_when_the_main_model_is_down(tmp_path: Path) -> None:
    desk = make_desk(FakeModel(OVERLOADED), tmp_path, fallback=FakeModel(turn(TAGGED)))
    async with serve(("farmer_a", desk)) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 200
    assert reply.json()["answer"] == SHOWN


async def test_every_model_down_is_a_503_with_retry_after_and_never_a_500(
    tmp_path: Path,
) -> None:
    desk = make_desk(FakeModel(OVERLOADED), tmp_path, fallback=FakeModel(OVERLOADED))
    async with serve(("farmer_a", desk)) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 503
    assert reply.headers["Retry-After"] == str(CONFIG.unavailable_retry_s)
    assert "недоступн" in reply.json()["detail"]


async def test_a_model_down_is_never_cached(tmp_path: Path) -> None:
    model = FakeModel(OVERLOADED, turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        failed = await client.post("/ask", json=QUESTION)
        retried = (await client.post("/ask", json=QUESTION)).json()

    assert failed.status_code == 503
    assert retried["stop_reason"] == StopReason.ANSWERED
    assert retried["cached"] is False


async def test_every_model_down_in_the_stream_ends_it_with_an_error_that_says_when_to_retry(
    tmp_path: Path,
) -> None:
    desk = make_desk(FakeModel(OVERLOADED), tmp_path, fallback=FakeModel(OVERLOADED))
    async with serve(("farmer_a", desk)) as client:
        reply = await client.post("/ask/stream", json=QUESTION)

    told = events(reply.text)
    assert [kind for kind, _ in told] == ["fallback", "error"]
    assert told[-1][1]["retry_after_s"] == CONFIG.unavailable_retry_s


async def test_the_stream_tells_the_fallback_and_drops_the_text_of_the_failed_call(
    tmp_path: Path,
) -> None:
    desk = make_desk(FailsMidText(), tmp_path, fallback=FakeModel(turn("Готово.")))
    async with serve(("farmer_a", desk)) as client:
        reply = await client.post("/ask/stream", json=QUESTION)

    told = events(reply.text)
    assert [kind for kind, _ in told] == ["fallback", "token", "step", "done"]
    assert told[0][1] == {"step": 1, "model": "haiku-4.5"}
    # the failed call's text, held until its sentence ends, is dropped: never shown
    assert "".join(str(data["text"]) for kind, data in told if kind == "token") == "Готово."


async def test_a_confirmation_that_acted_is_told_even_with_every_model_down(
    tmp_path: Path, reminder_tool: AgentTool
) -> None:
    model = FakeModel(turn("Збережу.", remind()), OVERLOADED)  # type: ignore[arg-type]
    desk = make_desk(model, tmp_path, tools=(reminder_tool,))
    async with serve(("farmer_a", desk)) as client:
        asked = (await client.post("/ask", json=QUESTION)).json()
        reply = await client.post(
            "/confirm", json={"thread_id": asked["thread_id"], "approved": True}
        )

    # the reminder is saved: a 503 would say nothing was done, and a retry would be a 409
    assert reply.status_code == 200
    body = reply.json()
    assert body["stop_reason"] == StopReason.UNAVAILABLE
    assert "save_reminder" in body["answer"]


async def test_a_new_contract_misses_the_cache(tmp_path: Path) -> None:
    model = FakeModel(turn(TAGGED))
    desk = make_desk(model, tmp_path)
    desk.contracts.mkdir(parents=True)
    async with serve(("farmer_a", desk)) as client:
        await client.post("/ask", json=QUESTION)
        (desk.contracts / "k_002.pdf").write_bytes(b"%PDF-1.7")
        reply = (await client.post("/ask", json=QUESTION)).json()

    assert reply["cached"] is False
    assert len(model.requests) == 2


async def test_a_changed_profile_misses_the_cache(tmp_path: Path) -> None:
    model = FakeModel(turn(TAGGED))
    desk = make_desk(model, tmp_path)
    async with serve(("farmer_a", desk)) as client:
        await client.post("/ask", json=QUESTION)
        desk.memory.profile.remember(FactKey.CROPS, "пшениця", now=datetime.now(UTC))
        reply = (await client.post("/ask", json=QUESTION)).json()

    assert reply["cached"] is False
    assert len(model.requests) == 2


async def test_each_farmer_has_their_own_cache(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    other_model = FakeModel(turn("ok"))
    desks = (
        ("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)),
        ("farmer_b", make_desk(other_model, tmp_path / "b", farmer="farmer_b")),
    )
    async with serve(*desks, redis=redis) as client:
        await client.post("/ask", json=QUESTION)
    async with serve(*desks, key=KEY_B, redis=redis) as other:
        reply = (await other.post("/ask", json=QUESTION)).json()

    assert reply["cached"] is False
    assert len(other_model.requests) == 1


async def test_the_next_day_misses_the_cache(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    model = FakeModel(turn(TAGGED))
    desk = make_desk(model, tmp_path)
    async with serve(("farmer_a", desk), redis=redis) as client:
        await client.post("/ask", json=QUESTION)
    tomorrow = CLOCK_AT + timedelta(hours=1)  # 00:00:15 of the next UTC day
    async with serve(("farmer_a", desk), redis=redis, clock_at=tomorrow) as client:
        reply = (await client.post("/ask", json=QUESTION)).json()

    assert reply["cached"] is False
    assert len(model.requests) == 2


async def test_a_run_cut_short_by_the_farmer_keeps_its_hold_on_the_budget(
    tmp_path: Path,
) -> None:
    # the model is paid by the token, the run left no trace to count them: the most it could
    # cost stays charged, so leaving early is no way around the budget
    redis = fakeredis.FakeAsyncRedis()
    model = StallingModel()
    app = create_app()
    service = make_service(("farmer_a", make_desk(model, tmp_path)), redis=redis)
    app.state.service = service

    await leave_after_the_first_token(app)

    [day] = await redis.keys("budget:*")
    assert float(await redis.get(day)) == pytest.approx(LIMITS.max_cost_usd)


async def test_a_refused_confirmation_gives_its_hold_back(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    async with serve(("farmer_a", make_desk(FakeModel(turn(TAGGED)), tmp_path)), redis=redis) as c:
        reply = await c.post("/confirm", json={"thread_id": "a" * 32, "approved": True})

    assert reply.status_code == 409
    assert await spent_of_the_day(redis) == pytest.approx(0)


# --- the hold: the budget checked and held at once (#69)


async def spent_of_the_day(redis: fakeredis.FakeAsyncRedis) -> float:
    return sum([float(await redis.get(day)) for day in await redis.keys("budget:*")])


@pytest.fixture
def door_read_too_early(monkeypatch: pytest.MonkeyPatch) -> None:
    """The door (_admit) read the day's counter before another run's hold came: it lets the
    request in, and only the run's own hold can stop it."""

    async def within_the_budget(*_: object) -> None:
        return None

    monkeypatch.setattr("src.api.app.over_budget", within_the_budget)


async def test_runs_at_once_near_the_budget_let_only_one_through(tmp_path: Path) -> None:
    redis = fakeredis.FakeAsyncRedis()
    await charge(redis, key_hash(KEY_A), 0.95, CLOCK_AT)  # each run holds 1.0 (LIMITS)
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path)), redis=redis) as client:
        replies = await asyncio.gather(
            *(client.post("/ask", json={"question": f"Питання {n}"}) for n in range(5))
        )

    codes = sorted(reply.status_code for reply in replies)
    assert codes == [200, 429, 429, 429, 429]
    assert len(model.requests) == 1


async def test_a_run_in_flight_holds_its_dearest_model_and_cut_short_keeps_the_main_ones(
    tmp_path: Path,
) -> None:
    # the fallback may take over mid-run: its own limit is the run's most cost; a farmer gone
    # keeps the main model's, so a few lost connections do not spend the day
    redis = fakeredis.FakeAsyncRedis()
    desk = make_desk(StallingModel(), tmp_path, fallback=StallingModel(), fallback_max_cost_usd=3.0)
    app = create_app()
    app.state.service = make_service(("farmer_a", desk), redis=redis)
    in_flight: list[float] = []

    async def read_the_day() -> None:
        in_flight.append(await spent_of_the_day(redis))

    await leave_after_the_first_token(app, at_first_token=read_the_day)

    assert in_flight == [pytest.approx(3.0)]
    assert await spent_of_the_day(redis) == pytest.approx(LIMITS.max_cost_usd)


async def test_a_hold_that_finds_the_budget_spent_is_a_429_and_calls_no_model(
    tmp_path: Path, door_read_too_early: None
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    await charge(redis, key_hash(KEY_A), CONFIG.daily_budget_usd, CLOCK_AT)
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path)), redis=redis) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 429
    assert reply.headers["Retry-After"] == str(until_midnight(CLOCK_AT))
    assert model.requests == []
    assert await spent_of_the_day(redis) == pytest.approx(CONFIG.daily_budget_usd)


async def test_a_stream_whose_hold_finds_the_budget_spent_ends_with_an_error_to_wait(
    tmp_path: Path, door_read_too_early: None
) -> None:
    # the stream's 200 is sent before the run: the wait comes in its error event
    redis = fakeredis.FakeAsyncRedis()
    await charge(redis, key_hash(KEY_A), CONFIG.daily_budget_usd, CLOCK_AT)
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path)), redis=redis) as client:
        reply = await client.post("/ask/stream", json=QUESTION)

    [(kind, data)] = events(reply.text)
    assert kind == "error"
    assert data["retry_after_s"] == until_midnight(CLOCK_AT)
    assert model.requests == []


async def test_a_hold_redis_cannot_take_is_a_503_and_calls_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def redis_gone(*_: object) -> None:
        raise RedisConnectionError("connection refused")

    monkeypatch.setattr("src.api.app.hold", redis_gone)
    model = FakeModel(turn(TAGGED))
    async with serve(("farmer_a", make_desk(model, tmp_path))) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 503
    assert "Retry-After" in reply.headers
    assert model.requests == []


async def test_a_run_that_raises_keeps_the_main_models_hold(tmp_path: Path) -> None:
    # what it paid the model before it broke is not known: the main model's most cost stays
    redis = fakeredis.FakeAsyncRedis()
    error = ModelCallError(CallKind.STATUS, "invalid x-api-key", 401)
    desk = make_desk(
        FakeModel(error), tmp_path, fallback=FakeModel(turn(TAGGED)), fallback_max_cost_usd=3.0
    )
    async with serve(("farmer_a", desk), redis=redis) as client:
        reply = await client.post("/ask", json=QUESTION)

    assert reply.status_code == 500
    assert await spent_of_the_day(redis) == pytest.approx(LIMITS.max_cost_usd)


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
    # each step's text held until its sentence ends: one token, not its two chunks
    assert kinds == ["token", "step", "token", "step", "done"]
    assert told[1][1] == {"step": 1, "tools": ["search_corpus"]}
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
    assert [kind for kind, _ in told] == ["token", "step", "error"]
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
            on_text("Шукаю договори. Далі")  # a sentence ended: let out at once (stream.release)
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
    service = make_service(("farmer_a", make_desk(model, tmp_path)))
    app.state.service = service

    assert await leave_after_the_first_token(app)
    assert model.cancelled.is_set()


async def leave_after_the_first_token(
    app: FastAPI, at_first_token: Callable[[], Awaitable[None]] | None = None
) -> bool:
    """Ask on the stream, then close the connection at the first token; True if one came.
    `at_first_token` runs while the run is still in flight, before the farmer leaves."""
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
            if at_first_token is not None and not first_token.is_set():
                await at_first_token()
            first_token.set()

    async with asyncio.timeout(5):
        await app(stream_scope(), receive, send)  # type: ignore[arg-type]
    return first_token.is_set()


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
        "headers": [
            (b"content-type", b"application/json"),
            # as every real client sends it: a POST without one is a 411 (body_limit.py)
            (b"content-length", str(len(json.dumps(QUESTION).encode())).encode()),
            (b"host", b"test"),
            (b"x-api-key", KEY_A.encode()),
        ],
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
        confirm = {"thread_id": asked["thread_id"], "approved": True}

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
    redis = fakeredis.FakeAsyncRedis()
    desks = (("farmer_a", own), ("farmer_b", other))
    async with serve(*desks, redis=redis) as client:
        asked = (await client.post("/ask", json=QUESTION)).json()
    async with serve(*desks, key=KEY_B, redis=redis) as stranger:
        confirm = {"thread_id": asked["thread_id"], "approved": True}
        reply = await stranger.post("/confirm", json=confirm)

    assert reply.status_code == 409


async def test_a_confirmation_is_charged_and_never_cached(
    tmp_path: Path, reminder_tool: AgentTool
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    model = FakeModel(turn("Збережу.", remind()), turn("Готово."))  # type: ignore[arg-type]
    desk = make_desk(model, tmp_path, tools=(reminder_tool,))
    async with serve(("farmer_a", desk), redis=redis) as client:
        asked = (await client.post("/ask", json=QUESTION)).json()
        done = (
            await client.post("/confirm", json={"thread_id": asked["thread_id"], "approved": True})
        ).json()

    # the thread is paid once: the question's part by /ask, the rest by /confirm. The cost a
    # line tells is the thread's so far, so the two lines' costs are not added up.
    [day] = await redis.keys("budget:*")
    assert asked["cost_usd"] < done["cost_usd"]
    assert float(await redis.get(day)) == pytest.approx(done["cost_usd"])
    assert await redis.keys("answer:*") == []


async def test_two_pauses_of_one_thread_are_each_paid_once_a_no_too(
    tmp_path: Path, reminder_tool: AgentTool
) -> None:
    redis = fakeredis.FakeAsyncRedis()
    model = FakeModel(
        turn("Збережу.", remind()),  # type: ignore[arg-type]
        turn("І ще одне.", remind("r2", due_date="2026-12-20")),  # type: ignore[arg-type]
        turn("Друге не зберігаю."),
    )
    desk = make_desk(model, tmp_path, tools=(reminder_tool,))
    async with serve(("farmer_a", desk), redis=redis) as client:
        asked = (await client.post("/ask", json=QUESTION)).json()
        thread = asked["thread_id"]
        again = (await client.post("/confirm", json={"thread_id": thread, "approved": True})).json()
        done = (await client.post("/confirm", json={"thread_id": thread, "approved": False})).json()

    assert [action["call_id"] for action in again["awaiting"]] == ["r2"]
    assert done["stop_reason"] == StopReason.ANSWERED
    [day] = await redis.keys("budget:*")
    assert float(await redis.get(day)) == pytest.approx(done["cost_usd"])  # three steps, once


# --- the text held until its sentence ends (#70)


@pytest.mark.parametrize(
    "held, text, shown, kept",
    [
        ("", "Договори [ГОСПО", "", "Договори [ГОСПО"),  # a tag cut between two chunks
        ("Договори [ГОСПО", "ДАРСТВО]: k_001. Далі", "Договори [ГОСПОДАРСТВО]: k_001. ", "Далі"),
        ("", "Телефон +380 50 123", "", "Телефон +380 50 123"),  # a phone cut between two
        ("Телефон +380 50 123", " 45 67. Далі", "Телефон +380 50 123 45 67. ", "Далі"),
        ("", "Кінець. ", "", "Кінець. "),  # what follows the end is not known yet
        ("", "Тел. 2-31-", "", "Тел. 2-31-"),  # the dot of a phone's cue ends no sentence
        ("", "Тел. відд. 2", "", "Тел. відд. 2"),  # nor one in the words after the cue
        ("", "Тел. відд. 2-31-98. Далі", "Тел. відд. 2-31-98. ", "Далі"),
        ("", "Телефон +380\n50 123", "", "Телефон +380\n50 123"),  # a new line in a phone
        ("", "Пункт 7.2. 1", "", "Пункт 7.2. 1"),  # nor before a number
        ("", "Пишіть на ivan@agro.com.ua", "", "Пишіть на ivan@agro.com.ua"),  # no end in it
        ("", "Пункт 7.2 договору", "", "Пункт 7.2 договору"),  # nor in a number
        ("", "Пеня — 10 %.", "", "Пеня — 10 %."),  # its end is known when a space follows
        ("", "Перше! Друге? Третє… Ні", "Перше! Друге? Третє… ", "Ні"),
        ("", "Рядок таблиці\nНаступний", "Рядок таблиці\n", "Наступний"),
    ],
)
def test_the_text_is_held_until_its_sentence_ends(
    held: str, text: str, shown: str, kept: str
) -> None:
    assert release(held, text) == (shown, kept)


@pytest.mark.parametrize(
    "text",
    [
        "Тел. 2-31-98, 2-16-98. Далі.",
        "Тел. відділу збуту 2-31-98. Далі.",  # the cue's reach: 12 signs, masking.CODE_PATTERNS
        "Моб.: +380\n50 123 45 67. Пишіть на petrenko@example.com. Далі.",
        "Пункт 7.2. Телефон (04137) 5-4.3-08. Далі.",
    ],
)
def test_a_stream_cut_anywhere_masks_as_the_whole_text_does(text: str) -> None:
    # stream.release and masking.mask_contacts must agree: a cut never splits a contact
    def digits(masked: str) -> str:
        return "".join(sign for sign in masked if sign.isdigit())

    whole = digits(mask_contacts(text))
    for at in range(1, len(text)):
        shown, held = release("", text[:at])
        later, held = release(held, text[at:])
        streamed = "".join(mask_contacts(part) for part in (shown, later, held))
        assert digits(streamed) == whole, text[:at]


# --- the farmers the service opens


def test_a_farmer_is_served_only_with_a_folder_and_a_playbook(tmp_path: Path) -> None:
    root, playbooks = tmp_path / "farmers", tmp_path / "playbooks"
    for farmer in ("farmer_a", "farmer_b", "farmer_c", "Not A Farmer"):
        (root / farmer).mkdir(parents=True)
    playbooks.mkdir()
    for farmer in ("farmer_a", "farmer_c", "farmer_d"):  # farmer_d has no contracts' folder
        (playbooks / f"{farmer}.yaml").write_text("{}", encoding="utf-8")

    assert farmers_in(root, playbooks) == ("farmer_a", "farmer_c")


def test_the_service_falls_back_only_to_a_model_its_client_can_call() -> None:
    config = load_agent_config()
    openrouter = FallbackConfig(model="gpt-4o", max_cost_usd=0.1)

    with pytest.raises(ValueError, match="gpt-4o"):
        load_fallback(config.model_copy(update={"fallback": openrouter}))
    assert load_fallback(config.model_copy(update={"fallback": None})) is None


async def test_the_fallback_runs_on_the_same_pool_with_its_own_timeout_and_retries() -> None:
    settings = load_fallback(load_agent_config())
    assert settings is not None
    async with anthropic.AsyncAnthropic(api_key="test", timeout=1, max_retries=0) as client:
        [choice] = fallback_models(settings, client)

        assert (choice.max_cost_usd, choice.max_tokens) == (
            settings.max_cost_usd,
            settings.max_tokens,
        )
        assert settings.max_tokens is not None
        assert isinstance(choice.model, AnthropicChatModel)
        own = choice.model.client
        assert (own.timeout, own.max_retries) == (
            settings.model.timeout_s,
            settings.model.max_retries,
        )
        assert own._client is client._client  # one pool of connections, closed with `client`
        assert (choice.name, choice.prices) == (settings.name, settings.prices)
        assert fallback_models(None, client) == ()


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
    assert [kind for kind, _ in told] == ["token", "error"]
    assert "".join(str(data["text"]) for kind, data in told if kind == "token") == "Ваше [ГОСПО"
    assert told[-1][1]["retry_after_s"] == CONFIG.unavailable_retry_s
