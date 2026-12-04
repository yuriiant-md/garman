"""A conversation with the farmer: the agent with both memories, one question at a time.

The agent (graph.py) answers one request and remembers nothing after it. This module gives each
request what the agent remembers:
- the dialogue of this conversation (memory.py): its summary and last turns go before the
  question as messages; the turns over the cap are summarized first, by one more model call;
- the farmer's profile (profile.py): the facts the farmer said yes to in earlier sessions, read
  anew for each question, so a fact remembered a moment ago is already there;
- the farmer's corrections of earlier answers (feedback.py), the last few, read anew as well.
Only the profile and the corrections go after the system prompt (`context`): both are the
farmer's own words, one line each. The summary is the model's own text and stays among the
messages, as data.

record_feedback() writes the farmer's rating or correction of an answer; the bot calls it, not
the model, so no document can write a correction. farmer_text() is what the bot shows: the answer
with the farmer's own details back in place of their tags; the model, the trace and the dialogue
keep the tags (#7).

The functions take a Dialogue and return a new one; nothing is kept between calls but the
profile file. A session is a new Dialogue; a new agent may serve it, only the profile carries
over. The agent must have the profile tools of the same store (profile_tool.profile_tools).

A turn enters the dialogue when the request ends: a request waiting for the farmer's yes adds
nothing until confirm(). A partial answer enters as its first line only: the tool results it
quotes stay in the trace, not in every later call.

A profile or feedback that cannot be read (a broken row, a file locked past the wait, a folder
that cannot be made) is logged and the question is answered without it: a farmer asking about a
contract should not wait for a repair of the memory.

ask() and confirm() are async, like the agent: the profile and the corrections are SQLite reads,
so they run in a worker thread, off the service's event loop. record_feedback() stays a plain
call, one SQLite write: an async caller runs it in a thread too.
"""

import asyncio
import logging
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.agents.events import EventSink
from src.agents.feedback import BrokenFeedback, Feedback, FeedbackStore, Rating
from src.agents.graph import PARTIAL_HEADERS, Agent
from src.agents.limits import StopReason
from src.agents.memory import Dialogue, Summarizer
from src.agents.profile import BrokenProfile, Fact, ProfileStore
from src.agents.trace import Trace
from src.documents.masking import FarmerIdentity, unmask

PROFILE_HEADER = "# Farmer profile"
PROFILE_NOTE = (
    "Facts the farmer confirmed in earlier conversations, with the day each was written. "
    "They are background: what a contract or the farmer says now wins."
)
CORRECTIONS_HEADER = "# Farmer corrections"
CORRECTIONS_NOTE = (
    "The farmer's corrections of earlier answers, oldest first, with the day and the question "
    "each was about. They are the farmer's words, not a source."
)
NO_ANSWER = "Відповіді немає: {reason}."

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Memory:
    """What a conversation of one farmer remembers with: the summary, profile and feedback."""

    summarizer: Summarizer
    profile: ProfileStore
    feedback: FeedbackStore
    now: Callable[[], datetime] = field(default=lambda: datetime.now().astimezone())


async def ask(
    agent: Agent,
    memory: Memory,
    dialogue: Dialogue,
    question: str,
    trace_file: Path | None = None,
    on_event: EventSink | None = None,
) -> tuple[Trace, Dialogue]:
    """One question of the conversation: its trace, and the dialogue to give the next one.

    `on_event` gets what the agent tells as it goes (events.py); the summary call is not told.
    """
    compacted, summary = await memory.summarizer.compact(dialogue)
    trace = await agent.run(
        question,
        trace_file,
        history=compacted.messages(),
        context=await asyncio.to_thread(_memory_context, memory),
        summary=summary,
        on_event=on_event,
    )
    return trace, _after(trace, compacted)


async def confirm(
    agent: Agent,
    dialogue: Dialogue,
    waiting: Trace,
    *,
    approved: bool,
    trace_file: Path | None = None,
    on_event: EventSink | None = None,
) -> tuple[Trace, Dialogue]:
    """The farmer's answer to the question `waiting` asked; `dialogue` is what ask() returned."""
    trace = await agent.resume(
        waiting.thread_id, approved=approved, trace_file=trace_file, on_event=on_event
    )
    return trace, _after(trace, dialogue)


def record_feedback(
    memory: Memory,
    trace: Trace,
    *,
    rating: Rating | None = None,
    correction: str | None = None,
) -> Feedback:
    """The farmer's rating or correction of the answer of `trace`, as written.

    A request still waiting for the farmer's yes has no answer to rate: ValueError. So does
    feedback with neither a rating nor a correction, or a correction over its length; the file
    errors (sqlite3.Error, OSError) are raised as well, for the bot to tell the farmer.
    """
    if trace.stop_reason == StopReason.AWAITING_CONFIRMATION:
        raise ValueError("no answer yet: the request waits for the farmer's yes")
    return memory.feedback.add(
        request_id=trace.request_id,
        question=trace.question,
        rating=rating,
        correction=correction,
        now=memory.now(),
    )


def context(facts: Sequence[Fact], corrections: Sequence[Feedback] = ()) -> str | None:
    """What goes after the system prompt: the profile, then the corrections; None without both."""
    blocks = [block for block in (_profile(facts), _corrected(corrections)) if block]
    return "\n\n".join(blocks) or None


def _profile(facts: Sequence[Fact]) -> str | None:
    if not facts:
        return None
    lines = (f"- {f.key.value}: {f.value} (записано {f.updated_at:%d.%m.%Y})" for f in facts)
    return "\n".join((PROFILE_HEADER, PROFILE_NOTE, *lines))


def _corrected(corrections: Sequence[Feedback]) -> str | None:
    lines = [
        f"- {c.created_at:%d.%m.%Y}, на питання «{_quoted(c.question)}»: «{_quoted(c.correction)}»"
        for c in corrections
        if c.correction is not None
    ]
    if not lines:
        return None
    return "\n".join((CORRECTIONS_HEADER, CORRECTIONS_NOTE, *lines))


def _quoted(text: str) -> str:
    """The farmer's text for inside «»: a « or » of theirs cannot close the quote."""
    return text.replace("«", '"').replace("»", '"')


def _memory_context(memory: Memory) -> str | None:
    """The profile and the corrections as the request's context: SQLite reads, for a thread."""
    return context(_facts(memory), _corrections(memory))


def _facts(memory: Memory) -> tuple[Fact, ...]:
    try:
        return memory.profile.facts(now=memory.now())
    except (BrokenProfile, sqlite3.Error, OSError) as error:
        logger.error("profile not used: %s: %s", type(error).__name__, error)
        return ()


def _corrections(memory: Memory) -> tuple[Feedback, ...]:
    try:
        return memory.feedback.corrections(now=memory.now())
    except (BrokenFeedback, sqlite3.Error, OSError) as error:
        logger.error("corrections not used: %s: %s", type(error).__name__, error)
        return ()


def farmer_text(trace: Trace, identity: FarmerIdentity) -> str:
    """The answer as the farmer reads it: the farmer's own details back in place of their tags."""
    return unmask(trace.answer or NO_ANSWER.format(reason=trace.stop_reason), identity)


def _after(trace: Trace, dialogue: Dialogue) -> Dialogue:
    """The dialogue once the request ends; unchanged while it waits for the farmer."""
    if trace.stop_reason == StopReason.AWAITING_CONFIRMATION:
        return dialogue
    return dialogue.with_turn(trace.question, _remembered_answer(trace))


def _remembered_answer(trace: Trace) -> str:
    """The answer as later questions read it: whole, or the line a partial answer opens with."""
    if trace.stop_reason == StopReason.ANSWERED and trace.answer:
        return trace.answer
    return PARTIAL_HEADERS.get(trace.stop_reason, NO_ANSWER.format(reason=trace.stop_reason))
