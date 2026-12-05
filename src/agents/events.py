"""What the agent tells while it works, for the service to stream to the farmer (#49).

A run given `on_event` (graph.Agent.run and resume) calls it as the run goes:
- TokenEvent: a chunk of the model's text as the model writes it. `step` names the model call
  that wrote it, so a client can tell a step's "Шукаю в договорі…" from the answer;
- StepEvent: a model call has ended; `tools` names the tools it asked for, none for an answer;
- FallbackEvent: the model of a step is down and the next model of the chain makes the step
  again (#52): a client drops the text it got for that step so far.
The text is the model's own, with the farmer's tags in it (masking.py): the service puts the
farmer's details back before the farmer reads it. The events only show the run; the trace stays
its record.

The sink is called on the event loop, between awaits: it must return at once (put the event on a
queue), never block or raise.
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TokenEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["token"] = "token"
    step: int = Field(ge=1)
    text: str


class StepEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["step"] = "step"
    step: int = Field(ge=1)
    tools: tuple[str, ...] = ()  # the tools the model asked for in this step, in its order


class FallbackEvent(BaseModel):
    """The model of `step` failed and `model`, the next of the chain, makes the step again (#52):
    the text the failed call told for this step is not part of the answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["fallback"] = "fallback"
    step: int = Field(ge=1)
    model: str  # the models.yaml section that takes over


type AgentEvent = TokenEvent | StepEvent | FallbackEvent
type EventSink = Callable[[AgentEvent], None]
