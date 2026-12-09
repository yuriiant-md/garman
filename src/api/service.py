"""What the service opens once and every request shares, and the dependencies that give it (#49).

The lifespan opens, for the whole process: one client of the API (its pool of connections),
the MCP servers `contracts` and `calculators` of each farmer, the corpus search (bge-m3, the
reranker, Qdrant), Redis (REDIS_URL: the limits and the answer cache, #50), and an agent with its
memory for each farmer. It reads configs/service.yaml and the API keys (GARMAN_API_KEYS, keys.py).
No Qdrant or no Redis stops the start: without Redis no limit or budget would hold.

A farmer is served with both a folder of contracts (data/raw/farmers/, scripts/setup_farmers.py)
and a playbook
(configs/playbooks/, which the calculators need to start); a folder without one is skipped, with a
warning: farmer_b of the stage 3 tasks is only "another farmer". Each farmer's agent holds the
runs waiting for that farmer's yes (graph.py), so a thread of one farmer is unknown to another's.

A request gets it all through get_service(), from the app's state, where the tests put a
service of fake models and tools instead (no network, no paid call). The state, not a
dependency override: the upload's key is checked by a middleware (body_limit.py), before any
dependency runs, and both must see the same service.

Two things the async agent (#48) asks of the service:
- a sized pool of worker threads: a local tool over its timeout is abandoned, not killed, and
  its thread holds a slot until it ends (graph.py). WORKER_THREADS leaves room for those;
- the MCP servers close only after the last request: uvicorn finishes the open requests before
  the lifespan ends (make serve sets how long it waits, --timeout-graceful-shutdown).

As in the CLI, the farmer's dialogue is not kept between requests: each question starts a new
conversation, with the profile and the corrections the farmer gave (data/memory/profile.sqlite).

The agent has a fallback (#52, configs/agent.yaml `fallback`): a second model on the same client,
so on the same pool of connections, with its own timeout and retries from models.yaml.
MODEL_FAULTS takes models down for the drill (faults.py), as FAULTS does tools.

Observability (#54): the search and its reranker are timed for each request's stages, the
service's log lines carry the request's trace id, and the alert of the main model failing goes
to Telegram (TELEGRAM_BOT_TOKEN, TELEGRAM_ALERT_CHAT_ID) or to the log; one under way is sent
before the service stops.
"""

import asyncio
import logging
import os
import re
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import cast

import anthropic
from fastapi import FastAPI, HTTPException, Request, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from scripts.chunk_rag import CHUNKS_PATH
from scripts.index_rag import QDRANT_URL, STRUCTURAL_COLLECTION, reachable_client
from src.agents.conversation import Memory
from src.agents.corpus_tool import search_corpus_tool
from src.agents.faults import FaultPlan, model_fault_plan
from src.agents.feedback import FeedbackStore
from src.agents.graph import Agent
from src.agents.limits import AgentConfig, load_agent_config
from src.agents.mcp_tools import (
    AGENT_PROMPT_PATH,
    McpConnection,
    garman_servers,
    system_prompt,
)
from src.agents.memory import SUMMARY_PROMPT_PATH, Summarizer
from src.agents.model import AnthropicChatModel, ChatModel, ModelChoice, anthropic_client
from src.agents.profile import PROFILE_PATH, ProfileStore
from src.agents.profile_tool import profile_tools
from src.agents.reminder_tool import save_reminder_tool
from src.agents.reminders import OUTBOX_DIR, ReminderStore
from src.agents.tools import AgentTool
from src.api.config import ServiceConfig, load_service_config
from src.api.keys import ApiKeys, load_keys
from src.api.uploads import recover_after_restart
from src.documents.masking import IDENTITY_NAME, FarmerIdentity, load_identity
from src.extraction.anthropic_extractor import AnthropicConfig
from src.extraction.prompts import Prompt, load_prompt
from src.extraction.run import (
    ANTHROPIC,
    RUN_STAMP_FORMAT,
    load_anthropic_config,
    load_prices,
    model_provider,
)
from src.guardrails.config import Guardrails, load_guardrails
from src.guardrails.log_masking import masked_logs
from src.observability.alert import FailureAlert, notifier_from_env
from src.observability.logs import traced_logs
from src.observability.stages import TimedReranker, TimedSearch
from src.rag.answer_config import load_answer_config
from src.rag.chunking import Chunk
from src.rag.context import ContextSettings, Search
from src.rag.documents import read_jsonl
from src.rag.embedding import bge_m3
from src.rag.index import index_stamp
from src.rag.search import Searcher, bge_reranker
from src.servers.calculators_server import PLAYBOOKS_DIR_ENV, RATES_PATH_ENV
from src.servers.contract_access import ID_PATTERN, ContractShelf
from src.servers.contracts_server import CONTRACTS_DIR_ENV, DEFAULT_CONTRACTS_DIR
from src.tools.playbook import PLAYBOOKS_DIR, RATES_PATH

TRACES_DIR = Path("data/traces")  # the farmers' questions: never in git
WORKER_THREADS = 32  # the local tools, the SQLite reads, and room for abandoned tool calls
FARMER_FOLDER = re.compile(ID_PATTERN)
REDIS_URL = "redis://127.0.0.1:6379/0"  # docker compose up -d redis

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FarmerDesk:
    """What serves one farmer: the agent with its tools, the memory, the details to unmask."""

    agent: Agent
    memory: Memory
    identity: FarmerIdentity
    contracts: Path  # the farmer's folder of contracts
    # what the calculators read beside the contracts: the farmer's playbook, the rates
    config_files: tuple[Path, ...] = ()

    @property
    def grounds(self) -> tuple[Path, ...]:
        """The files the farmer's answers rest on: their changes are cache.py's new keys."""
        return (self.contracts, *self.config_files)


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Service:
    desks: Mapping[str, FarmerDesk]
    redis: Redis  # what each key spent (limits.py) and the answers kept (cache.py)
    config: ServiceConfig
    keys: ApiKeys
    trace_file: Path | None = None  # where each request's trace is appended
    clock: Callable[[], datetime] = field(default=utc_now)  # the limits' windows and days
    # the injection rules for questions, the leak check of answers (#53)
    guardrails: Guardrails = field(default_factory=load_guardrails)
    alert: FailureAlert | None = None  # the main model failing, told to a human (#54)

    def desk(self, farmer: str) -> FarmerDesk:
        """The farmer's desk. A key of a farmer the service does not serve (no folder or no
        playbook) is a 403: the key is good, the farmer cannot be served here."""
        if farmer not in self.desks:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "the farmer of this key is not served")
        return self.desks[farmer]


def get_service(request: Request) -> Service:
    """The service the lifespan opened, or the one a test put on the app's state."""
    return cast(Service, request.app.state.service)


@dataclass(frozen=True)
class FallbackSettings:
    """The fallback model as models.yaml and configs/agent.yaml give it (#52)."""

    name: str  # its models.yaml section
    model: AnthropicConfig
    prices: tuple[float, float]
    max_cost_usd: float
    max_tokens: int | None  # None: the agent's own


@dataclass(frozen=True)
class Settings:
    """What the service reads before anything starts: a broken file stops it here."""

    config: AgentConfig
    model: AnthropicConfig
    prices: tuple[float, float]
    fallback: FallbackSettings | None
    prompt: Prompt
    summary_prompt: Prompt
    context: ContextSettings  # of configs/answer.yaml: what search_corpus packs
    chunks: tuple[Chunk, ...]
    contracts_root: Path
    playbooks: Path  # configs/playbooks/: a farmer without one is not served
    rates: Path  # configs/rates.yaml, as the calculators read it
    qdrant_url: str
    service: ServiceConfig  # configs/service.yaml
    keys: ApiKeys
    redis_url: str
    guardrails: Guardrails  # configs/guardrails.yaml


def load_settings(environ: Mapping[str, str] = os.environ) -> Settings:
    config = load_agent_config()
    return Settings(
        config=config,
        model=load_anthropic_config(section=config.model),
        prices=load_prices(section=config.model),
        fallback=load_fallback(config),
        prompt=load_prompt(AGENT_PROMPT_PATH),
        summary_prompt=load_prompt(SUMMARY_PROMPT_PATH),
        context=load_answer_config().context,
        chunks=read_jsonl(CHUNKS_PATH, Chunk),
        contracts_root=Path(environ.get(CONTRACTS_DIR_ENV, str(DEFAULT_CONTRACTS_DIR))),
        playbooks=Path(environ.get(PLAYBOOKS_DIR_ENV, str(PLAYBOOKS_DIR))),
        rates=Path(environ.get(RATES_PATH_ENV) or RATES_PATH),
        qdrant_url=environ.get("QDRANT_URL", QDRANT_URL),
        service=load_service_config(),
        keys=load_keys(environ),
        redis_url=environ.get("REDIS_URL") or REDIS_URL,  # REDIS_URL= of .env.example is empty
        guardrails=load_guardrails(),
    )


def load_fallback(config: AgentConfig) -> FallbackSettings | None:
    """The fallback of configs/agent.yaml; one the service's client cannot call stops the start."""
    if config.fallback is None:
        return None
    section = config.fallback.model
    if model_provider(section) != ANTHROPIC:
        raise ValueError(f"fallback {section!r}: the service calls only {ANTHROPIC} models")
    return FallbackSettings(
        name=section,
        model=load_anthropic_config(section=section),
        prices=load_prices(section=section),
        max_cost_usd=config.fallback.max_cost_usd,
        max_tokens=config.fallback.max_tokens,
    )


def fallback_models(
    fallback: FallbackSettings | None, client: anthropic.AsyncAnthropic
) -> tuple[ModelChoice, ...]:
    """The fallback on a copy of `client`: the same pool of connections, closed with it, and
    the fallback's own timeout and retries."""
    if fallback is None:
        return ()
    own = client.with_options(
        timeout=fallback.model.timeout_s, max_retries=fallback.model.max_retries
    )
    model = AnthropicChatModel(fallback.model, client=own)
    return (
        ModelChoice(
            fallback.name, model, fallback.prices, fallback.max_cost_usd, fallback.max_tokens
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=WORKER_THREADS, thread_name_prefix="garman")
    )
    settings = load_settings()
    async with AsyncExitStack() as stack:
        stack.enter_context(masked_logs())  # personal data out of every record while serving
        stack.enter_context(traced_logs())  # the service's lines, each with its trace id (#54)
        search = open_search(stack, settings)
        redis = await open_redis(stack, settings.redis_url)
        # the uploads a restart cut short (#55): lost, their files removed, before any new one
        lost = await recover_after_restart(
            redis, settings.contracts_root, settings.service.job_ttl_s, utc_now()
        )
        if lost:
            logger.warning("%d contract uploads lost in a restart", len(lost))
        app.state.service = service = await open_service(stack, settings, search, redis)
        if service.alert is not None:  # an alert under way is sent before the service stops
            stack.push_async_callback(service.alert.drain)
        logger.info("serving farmers: %s", ", ".join(app.state.service.desks))
        if keyless := sorted(settings.keys.farmers() - set(app.state.service.desks)):
            logger.warning("API keys of farmers not served: %s", ", ".join(keyless))
        yield


async def open_redis(stack: AsyncExitStack, url: str) -> Redis:
    """A client of Redis, closed with `stack`; checked at once, so a service that could not
    count a request never starts. The URL is not logged: it may hold a password."""
    client = Redis.from_url(url)
    stack.push_async_callback(client.aclose)
    try:
        await client.ping()
    except RedisError as error:
        raise RuntimeError(f"Redis is not reachable (REDIS_URL): {type(error).__name__}") from None
    return client


def open_search(stack: AsyncExitStack, settings: Settings) -> Search:
    """The stage 2 search, as the agent's CLI opens it, its Qdrant client closed with `stack`;
    no Qdrant or a stale index stops the start, so the service never answers without its
    corpus."""
    client = reachable_client(settings.qdrant_url)
    if client is None:
        raise RuntimeError(f"Qdrant is not reachable at {settings.qdrant_url}")
    stack.callback(client.close)
    embedder = bge_m3()
    stamp = index_stamp(settings.chunks, embedder)
    # timed for each request's stages (#54): the rerank apart from the rest of the search
    reranker = TimedReranker(bge_reranker())
    return TimedSearch(Searcher(client, STRUCTURAL_COLLECTION, embedder, stamp, reranker))


def farmers_in(root: Path, playbooks: Path) -> tuple[str, ...]:
    """The farmers with a folder in `root` and a playbook in `playbooks`, sorted."""
    folders = sorted(path.name for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    named = [name for name in folders if FARMER_FOLDER.fullmatch(name)]
    farmers = tuple(name for name in named if (playbooks / f"{name}.yaml").is_file())
    if skipped := sorted(set(named) - set(farmers)):
        logger.warning("not served, no playbook in %s: %s", playbooks, ", ".join(skipped))
    if not farmers:
        raise RuntimeError(f"no farmers in {root} with a playbook: run scripts/setup_farmers.py")
    return farmers


async def open_service(
    stack: AsyncExitStack, settings: Settings, search: Search, redis: Redis
) -> Service:
    """Every farmer's MCP servers and one client of the API, closed when `stack` is."""
    farmers = farmers_in(settings.contracts_root, settings.playbooks)
    extra_env = {CONTRACTS_DIR_ENV: str(settings.contracts_root.resolve())}
    connections = {
        farmer: await stack.enter_async_context(
            McpConnection(
                garman_servers(farmer, extra_env=extra_env),
                call_timeout_s=settings.config.limits.tool_timeout_s,
            )
        )
        for farmer in farmers
    }
    client = await stack.enter_async_context(anthropic_client(settings.model))
    model = AnthropicChatModel(settings.model, client=client)
    shared = Shared(
        settings=settings,
        model=model,
        system=system_prompt(settings.prompt.text, connections[farmers[0]].instructions),
        summarizer=Summarizer(
            model=model,
            prompt=settings.summary_prompt.text,
            prompt_version=settings.summary_prompt.version,
            prices=settings.prices,
            memory=settings.config.memory,
        ),
        corpus=search_corpus_tool(search, settings.context),
        faults=FaultPlan.from_env(),
        fallbacks=fallback_models(settings.fallback, client),
        model_faults=model_fault_plan(),
    )
    desks = {farmer: farmer_desk(farmer, connections[farmer].tools, shared) for farmer in farmers}
    started = datetime.now().strftime(RUN_STAMP_FORMAT)
    return Service(
        desks=MappingProxyType(desks),
        redis=redis,
        config=settings.service,
        keys=settings.keys,
        trace_file=TRACES_DIR / f"{started}.jsonl",
        guardrails=settings.guardrails,
        alert=FailureAlert(settings.service.alert, notifier_from_env(os.environ)),
    )


@dataclass(frozen=True)
class Shared:
    """What every farmer's agent shares: the model, the prompt, the corpus search."""

    settings: Settings
    model: ChatModel
    system: str  # the agent prompt with what the MCP servers ask of a client
    summarizer: Summarizer
    corpus: AgentTool
    faults: FaultPlan  # FAULTS in the environment: the fault drills of stage 3
    fallbacks: tuple[ModelChoice, ...]  # the models that take over when the main one is down
    model_faults: FaultPlan  # MODEL_FAULTS in the environment: the drill of #52


def farmer_desk(farmer: str, server_tools: tuple[AgentTool, ...], shared: Shared) -> FarmerDesk:
    settings = shared.settings
    memory_config = settings.config.memory
    profile = ProfileStore(PROFILE_PATH, farmer, memory_config.fact_ttl_days)
    memory = Memory(
        summarizer=shared.summarizer,
        profile=profile,
        feedback=FeedbackStore(
            PROFILE_PATH,
            farmer,
            memory_config.feedback.ttl_days,
            memory_config.feedback.max_corrections,
        ),
    )
    reminders = save_reminder_tool(
        ReminderStore(OUTBOX_DIR, farmer), ContractShelf(settings.contracts_root, farmer)
    )
    agent = Agent(
        model=shared.model,
        tools=(*server_tools, shared.corpus, reminders, *profile_tools(profile)),
        system=shared.system,
        limits=settings.config.limits,
        prices=settings.prices,
        model_name=settings.config.model,
        prompt_version=settings.prompt.version,
        retry=settings.config.retries,
        faults=shared.faults,
        fallbacks=shared.fallbacks,
        model_faults=shared.model_faults,
        waiting=settings.service.waiting,
        guard=settings.guardrails.injection,
    )
    folder = settings.contracts_root / farmer
    identity = load_identity(folder / IDENTITY_NAME)
    return FarmerDesk(
        agent=agent,
        memory=memory,
        identity=identity,
        contracts=folder,
        config_files=(settings.playbooks / f"{farmer}.yaml", settings.rates),
    )
