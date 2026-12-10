"""A request watched as it goes: the agent's events off a queue, then its trace (#49).

watched() starts the run as a task of its own and hands out what the run tells, in order, as it
comes; the trace comes last, or the run's error is raised there. A caller that stops early (the
farmer gone: FastAPI cancels the stream) cancels the run, and with it the model's stream
(model.py) and the tool calls it waits for (graph.py): no one pays for an answer no one reads.
The caller closes it with contextlib.aclosing, so this happens at once, not when the generator is
collected; the wait for the run to stop is shielded, since anyio, which FastAPI cancels with,
cancels every await of a cancelled request, that one too.

release() keeps a tag cut between two chunks of text ("[ГОСПОД" + "АРСТВО]") until its end
comes, so the farmer's details can go back in its place (masking.unmask) before the farmer sees
the text. A "[" with no "]" within MAX_TAG_CHARS is no tag of ours, and is let through.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable

import anyio

from src.agents.events import AgentEvent, EventSink
from src.agents.trace import Trace

MAX_TAG_CHARS = 32  # longer than any tag of masking.IDENTITY_TAGS, brackets included

type Run = Callable[[EventSink], Awaitable[Trace]]

logger = logging.getLogger(__name__)


async def watched(run: Run) -> AsyncGenerator[AgentEvent | Trace]:
    """The events of `run` as they come, then its trace; leaving early cancels the run."""
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()  # None: the run has ended

    async def until_done() -> Trace:
        try:
            return await run(queue.put_nowait)
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(until_done())
    try:
        while (event := await queue.get()) is not None:
            yield event
        yield await task  # the run's own error is raised here
    finally:
        if not task.done():
            task.cancel()
            with anyio.CancelScope(shield=True):  # see the module's docstring
                await asyncio.wait({task})
            if not task.cancelled() and (error := task.exception()) is not None:
                logger.error("a run left early failed while it stopped: %r", error)


def release(held: str, text: str) -> tuple[str, str]:
    """(the text that may be shown now, the text to hold for the next chunk)."""
    joined = held + text
    start = joined.rfind("[")
    if start == -1 or "]" in joined[start:] or len(joined) - start > MAX_TAG_CHARS:
        return joined, ""
    return joined[:start], joined[start:]
