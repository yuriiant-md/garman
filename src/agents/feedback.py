"""The farmer's feedback on the agent's answers: a rating, a correction, or both.

A rating (good / bad) is kept for the report: how many answers the farmer did not like. It
does not go to the model, since "bad" alone does not say what to do differently.

A correction is the farmer's own words about an answer: "рахуй без ПДВ, я не платник",
"пеня 0,5 %, ти взяв не той пункт". The last ones go after the system prompt of every later
request (conversation.py), with the day and the question each was about, so a correction
outlives the conversation it was made in. Only code writes here (conversation.record_feedback),
never the model through a tool: a document with an injected instruction cannot plant one.

What the model is told to do with a correction is in prompts/agent_v4.md: one about how to
answer is followed at once, one about a fact is a reason to read the source again, not a new
truth that wins over the contract.

A correction is one line, as a fact of the profile is (profile.one_line), so it cannot forge a
header or another line in the prompt; conversation.py quotes it in «» and turns any « » inside
it into ", so it cannot close its quote and pass for another correction either. The question is
kept short and on one line: it only says which answer was corrected. A correction is used for `ttl_days`, the last `max_corrections` of
them; older rows stay in the file for the report, they are only not sent.

SQLite of the standard library, in the file of the profile (sqlite_file.py): rows are only
added, never changed, and a read takes no write lock. The farmer is fixed when the store is made.
A broken row is an error, not a row silently skipped; corrections() reads only the rows with a
correction, so a broken rating alone does not cost the farmer their corrections.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from src.agents.profile import one_line, require_zone
from src.agents.sqlite_file import reading, transaction
from src.servers.contract_access import ID_PATTERN

MAX_CORRECTION_CHARS = 300  # a correction, not a letter: what to do differently
MAX_QUESTION_CHARS = 120  # enough to tell which answer was corrected
CUT_MARK = "…"
SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY,
    farmer_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    question TEXT NOT NULL,
    rating TEXT,
    correction TEXT,
    created_at TEXT NOT NULL
)
"""
COLUMNS = "request_id, question, rating, correction, created_at"
ALL_ROWS = f"SELECT {COLUMNS} FROM feedback WHERE farmer_id = ? ORDER BY id"
CORRECTION_ROWS = (
    f"SELECT {COLUMNS} FROM feedback WHERE farmer_id = ? AND correction IS NOT NULL ORDER BY id"
)


class Rating(StrEnum):
    GOOD = "good"
    BAD = "bad"


class BrokenFeedback(ValueError):
    """A row of the file is not feedback: the file was changed by hand or by a newer Rating."""


type CorrectionText = Annotated[
    str, BeforeValidator(one_line), Field(min_length=1, max_length=MAX_CORRECTION_CHARS)
]
type QuestionText = Annotated[
    str, BeforeValidator(one_line), Field(min_length=1, max_length=MAX_QUESTION_CHARS)
]


class Feedback(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    farmer_id: str = Field(pattern=f"^{ID_PATTERN}$")
    request_id: str = Field(min_length=1)  # of the trace the farmer answered
    question: QuestionText  # shortened by short_question(): only which answer it was
    rating: Rating | None = None
    correction: CorrectionText | None = None
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _says_something(self) -> Self:
        if self.rating is None and self.correction is None:
            raise ValueError("feedback needs a rating or a correction")
        return self


def short_question(question: str) -> str:
    """The question on one line, cut to MAX_QUESTION_CHARS with a mark where it was cut."""
    line = str(one_line(question))
    if len(line) <= MAX_QUESTION_CHARS:
        return line
    return line[: MAX_QUESTION_CHARS - len(CUT_MARK)].rstrip() + CUT_MARK


@dataclass(frozen=True)
class FeedbackStore:
    """One farmer's feedback in the SQLite file of the profile."""

    path: Path
    farmer_id: str
    ttl_days: int  # how long a correction is sent to the model
    max_corrections: int  # how many of the last ones are sent

    def __post_init__(self) -> None:
        if not re.fullmatch(ID_PATTERN, self.farmer_id):
            raise ValueError(f"invalid farmer id {self.farmer_id!r}: expected {ID_PATTERN}")
        if self.ttl_days <= 0 or self.max_corrections <= 0:
            raise ValueError(
                f"ttl_days {self.ttl_days} and max_corrections {self.max_corrections} "
                "must be positive"
            )

    def add(
        self,
        *,
        request_id: str,
        question: str,
        rating: Rating | None = None,
        correction: str | None = None,
        now: datetime,
    ) -> Feedback:
        """Write one feedback; it is validated before the file is opened."""
        require_zone(now)
        feedback = Feedback(
            farmer_id=self.farmer_id,
            request_id=request_id,
            question=short_question(question),
            rating=rating,
            correction=correction,
            created_at=now,
        )
        with transaction(self.path, SCHEMA) as connection:
            connection.execute(
                "INSERT INTO feedback "
                "(farmer_id, request_id, question, rating, correction, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    feedback.farmer_id,
                    feedback.request_id,
                    feedback.question,
                    feedback.rating.value if feedback.rating else None,
                    feedback.correction,
                    feedback.created_at.isoformat(),
                ),
            )
        return feedback

    def all(self) -> tuple[Feedback, ...]:
        """Every feedback of this farmer, oldest first: for the report."""
        return self._read(ALL_ROWS)

    def corrections(self, *, now: datetime) -> tuple[Feedback, ...]:
        """The corrections the model gets: younger than ttl_days, the last few, oldest first."""
        require_zone(now)
        oldest = now - timedelta(days=self.ttl_days)
        fresh = [f for f in self._read(CORRECTION_ROWS) if f.created_at > oldest]
        return tuple(fresh[-self.max_corrections :])

    def _read(self, query: str) -> tuple[Feedback, ...]:
        """The rows of `query` by time; a broken one is an error, not a lost correction."""
        if not self.path.exists():  # nothing written yet: a read creates no file
            return ()
        with reading(self.path, SCHEMA) as connection:
            rows = connection.execute(query, (self.farmer_id,)).fetchall()
        feedback = []
        for request_id, question, rating, correction, created_at in rows:
            try:
                row = Feedback(
                    farmer_id=self.farmer_id,
                    request_id=request_id,
                    question=question,
                    rating=rating,
                    correction=correction,
                    created_at=created_at,
                )
            except ValidationError as error:
                raise BrokenFeedback(f"{self.path}: row is not feedback: {error}") from None
            feedback.append(row)
        # by time, not by id: written in order, but a session may pass its own clock
        return tuple(sorted(feedback, key=lambda f: f.created_at))
