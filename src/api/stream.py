"""A request watched as it goes: the agent's events off a queue, then its trace (#49).

watched() starts the run as a task of its own and hands out what the run tells, in order, as it
comes; the trace comes last, or the run's error is raised there. A caller that stops early (the
farmer gone: FastAPI cancels the stream) cancels the run, and with it the model's stream
(model.py) and the tool calls it waits for (graph.py): no one pays for an answer no one reads.
The caller closes it with contextlib.aclosing, so this happens at once, not when the generator is
collected; the wait for the run to stop is shielded, since anyio, which FastAPI cancels with,
cancels every await of a cancelled request, that one too.

release() holds the text until its sentence ends (#70): a phone, an e-mail or an IBAN cut
between two chunks ("+380 50 123" + " 45 67") is whole by then, so app.py masks it
(masking.mask_contacts) before the farmer sees it, and a tag cut the same way ("[ГОСПОД" +
"АРСТВО]") is whole when its farmer's details go back (masking.unmask). A sentence ends at
. ! ? … with a space after it, or at a new line: the dots of an e-mail or of "7.2" end none.
Where a contact could go on, the text is cut nowhere, as a cut there would mask its two parts
apart and miss it:
- before a digit, "+" or "(": "+380\n50 123 45 67" is one phone; and before what is not known
  yet, the end of the text so far;
- within 12 signs after a phone's cue (masking.PHONE_CUE), the reach of the mask that finds a
  short number after it: "Тел. 2-31-98" and "тел. відд. 2-31-98" are phones, "2-31-98" alone
  is not.
The text of a step that ends with no such end is let out when the step ends.
"""

import asyncio
import logging
import re
from collections.abc import AsyncGenerator, Awaitable, Callable

import anyio

from src.agents.events import AgentEvent, EventSink
from src.agents.trace import Trace
from src.documents.masking import PHONE_CUE

# an end, then a sign known and no start of a number
SENTENCE_END = re.compile(r"(?:[.!?…]\s+|\n)(?=[^\d\s+(])")
# a cut here would leave the cue apart from its phone (masking.CODE_PATTERNS, its reach)
OPEN_CUE = re.compile(rf"{PHONE_CUE}[^\d\n]{{0,12}}$", re.IGNORECASE)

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
    """(the whole sentences that may be shown now, the text to hold for the next chunk)."""
    joined = held + text
    ends = (end.end() for end in SENTENCE_END.finditer(joined))
    cut = max((end for end in ends if not OPEN_CUE.search(joined[:end])), default=0)
    return joined[:cut], joined[cut:]
