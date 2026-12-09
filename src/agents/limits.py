"""Where the agent must stop: configs/agent.yaml and the check before each model call.

The graph calls `stop_reason` before every model call. The first limit reached stops the run:
the agent writes the reason to the trace and returns what it has so far, it does not go on.
The check runs before the call because the cost of a call is known only after it, so a run can
pass its token or dollar budget by at most one model call.

Money is counted here in Python from the prices in configs/models.yaml, never by the model.
"""

from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, model_validator

from src.agents.faults import RetryPolicy
from src.agents.profile import FactKey
from src.extraction.metrics import TOKENS_PER_PRICE_UNIT
from src.extraction.metrics import cost_usd as tokens_cost_usd
from src.extraction.run import MODELS

AGENT_CONFIG_PATH = Path("configs/agent.yaml")
# The prompt cache (#57), 5-minute entries: a token written costs 1.25 of the input price, a
# token read 0.1 (Anthropic's pricing page, checked 07.12.2026 for Haiku 5.5 and Haiku 4.5, the
# agent's two models). Other models may differ: Sonnet 5.5 and Opus 5.5 read at 0.05.
CACHE_WRITE_PRICE_FACTOR = 1.25
CACHE_READ_PRICE_FACTOR = 0.1


class StopReason(StrEnum):
    """Why a run ended; every trace ends with one."""

    ANSWERED = "answered"  # the model gave its final answer
    MAX_STEPS = "max_steps"
    BUDGET = "budget"  # tokens or dollars
    TIMEOUT = "timeout"  # the whole request took too long
    # the model's reply cannot be acted on: malformed, refused, cut by max_tokens
    ERROR = "error"
    # every model of the chain is down after the SDK's retries: busy, out of reach (#52)
    UNAVAILABLE = "unavailable"
    # not a limit: a tool with a side effect waits for the farmer's yes (graph.py, Agent.resume)
    AWAITING_CONFIRMATION = "awaiting_confirmation"


class Limits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(gt=0)  # model calls per request
    # input + output summed over every call of the request; each call's input repeats the history,
    # so this is the tokens paid for, not the size of the context
    max_tokens: int = Field(gt=0)
    max_cost_usd: float = Field(gt=0)
    tool_timeout_s: float = Field(gt=0)  # the tool calls of one turn run in parallel within it
    request_timeout_s: float = Field(gt=0)  # the whole request


class Waiting(BaseModel):
    """How long, and how many, runs of one agent may wait for the farmer's yes (graph.py).

    The service (#50) keeps them in memory: a farmer who never answers must not keep them there
    for good. The CLI asks and resumes at once, so it sets none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ttl_s: float = Field(gt=0)
    max_threads: PositiveInt


class FeedbackConfig(BaseModel):
    """Which of the farmer's corrections go to the model (feedback.py)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ttl_days: PositiveInt  # days a correction is sent from the day it was made
    max_corrections: PositiveInt  # the last ones sent with every request


class MemoryConfig(BaseModel):
    """What the agent remembers: the dialogue, the farmer's profile and their corrections."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # the dialogue sent again with each question; over it the oldest turns become a summary
    history_max_tokens: int = Field(gt=0)
    # of the cap, kept for the summary: the turns kept word for word get the rest, and a longer
    # summary is cut at a sentence, so a summarized dialogue always fits the cap (memory.py)
    summary_max_tokens: int = Field(gt=0)
    keep_turns: int = Field(gt=0)  # the last turns kept word for word when the rest is summarized
    fact_ttl_days: dict[FactKey, PositiveInt]  # days a fact of the profile lives (profile.py)
    feedback: FeedbackConfig

    @model_validator(mode="after")
    def _every_fact_has_a_ttl(self) -> Self:
        missing = [key.value for key in FactKey if key not in self.fact_ttl_days]
        if missing:
            raise ValueError(f"fact_ttl_days has no ttl for: {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def _the_summary_leaves_room_for_turns(self) -> Self:
        if self.summary_max_tokens >= self.history_max_tokens:
            raise ValueError(
                f"summary_max_tokens {self.summary_max_tokens} leaves no room in "
                f"history_max_tokens {self.history_max_tokens} for the last turns"
            )
        return self


class FallbackConfig(BaseModel):
    """The model the agent thinks with when its own is down (#52), and its own limits: a dearer
    model would stop at the main model's cost limit after its first call, and one that counts the
    same prompt as more tokens at its token limit before the tool that answers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str  # a section of configs/models.yaml, not the main model's
    max_cost_usd: float = Field(gt=0)
    max_tokens: int | None = Field(default=None, gt=0)  # None: the agent's own (limits)


class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str  # a section of configs/models.yaml
    limits: Limits
    memory: MemoryConfig
    retries: RetryPolicy = RetryPolicy()
    fallback: FallbackConfig | None = None  # the service's; the CLI runs of stage 3 use none

    @model_validator(mode="after")
    def _retries_fit_the_tool_timeout(self) -> Self:
        # the pauses alone must leave time for the calls: run_guarded starts no pause that would
        # end past the turn's tool_timeout_s, so with longer pauses a tool would never be retried
        waits = self.retries.total_wait_s
        if waits >= self.limits.tool_timeout_s:
            raise ValueError(
                f"retries waits {waits:g} s, not less than tool_timeout_s "
                f"{self.limits.tool_timeout_s:g} s: the turn would abandon the call mid-retry"
            )
        return self


def load_agent_config(path: Path = AGENT_CONFIG_PATH) -> AgentConfig:
    """The config, or a ValueError that names the file and what is wrong in it."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        config = AgentConfig.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"{path}: {error}") from error
    if config.model not in MODELS:
        raise ValueError(f"{path}: model {config.model!r} is not a section of configs/models.yaml")
    if config.fallback is not None:
        fallback = config.fallback.model
        if fallback not in MODELS:
            raise ValueError(
                f"{path}: fallback {fallback!r} is not a section of configs/models.yaml"
            )
        if fallback == config.model:
            raise ValueError(f"{path}: fallback {fallback!r} is the main model: it falls with it")
    return config


class Usage(BaseModel):
    """What a run has spent so far. Immutable: each model call makes a new Usage.

    With the prompt cache (#57) a call's prompt is three counts: the uncached rest
    (input_tokens, as the API names it), what it wrote to the cache and what it read from it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    steps: int = 0  # model calls made
    input_tokens: int = 0  # the prompt's uncached part
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def tokens(self) -> int:
        """Every token of every call, cached or not: the limit must not grow with the cache."""
        cached = self.cache_write_tokens + self.cache_read_tokens
        return self.input_tokens + cached + self.output_tokens

    def add_call(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        prices: tuple[float, float],
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> "Usage":
        """This usage plus one model call; prices are USD per 1M input and output tokens."""
        price_input = prices[0]
        cached = (
            cache_write_tokens * price_input * CACHE_WRITE_PRICE_FACTOR
            + cache_read_tokens * price_input * CACHE_READ_PRICE_FACTOR
        ) / TOKENS_PER_PRICE_UNIT
        return Usage(
            steps=self.steps + 1,
            input_tokens=self.input_tokens + input_tokens,
            output_tokens=self.output_tokens + output_tokens,
            cost_usd=self.cost_usd + tokens_cost_usd(input_tokens, output_tokens, *prices) + cached,
            cache_write_tokens=self.cache_write_tokens + cache_write_tokens,
            cache_read_tokens=self.cache_read_tokens + cache_read_tokens,
        )


def stop_reason(usage: Usage, limits: Limits, *, elapsed_s: float) -> StopReason | None:
    """The limit the run has reached, or None to go on.

    When several are reached at once, timeout wins, then budget, then steps: a run that hung
    is the first thing to see in a trace, and money matters more than the number of steps.
    """
    if elapsed_s >= limits.request_timeout_s:
        return StopReason.TIMEOUT
    if usage.tokens >= limits.max_tokens or usage.cost_usd >= limits.max_cost_usd:
        return StopReason.BUDGET
    if usage.steps >= limits.max_steps:
        return StopReason.MAX_STEPS
    return None
