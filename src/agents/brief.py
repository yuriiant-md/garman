"""The short shape of an answer (#62): 1–3 points first, the rest after a «Детальніше:» line.

The farmer reads the brief; the page folds what follows the marker (src/api/static/app.js),
so the marker here, in the prompt and on the page must be the same text.
"""

import re
from collections.abc import Iterator

DETAILS_MARKER = "Детальніше:"
MAX_POINTS = 3
MAX_BRIEF_CHARS = 600  # about three short sentences with their clause numbers

# the marker opens its own line; the word inside a point is no details line
DETAILS_LINE = re.compile(rf"^[ \t]*{re.escape(DETAILS_MARKER)}", re.MULTILINE)
# the bullets of a point; the page draws the same ones as a list (LIST_ITEM in app.js)
BULLETS = "-–•*"
# a point: a bullet, «1. » or «1) » at the start of a line, then some text
POINT = re.compile(rf"^[ \t]*(?:[{re.escape(BULLETS)}]|\d{{1,2}}[.)])[ \t]+\S", re.MULTILINE)


def brief_of(answer: str) -> str:
    """The text before the details line; all of the answer if it has none."""
    found = DETAILS_LINE.search(answer)
    head = answer if found is None else answer[: found.start()]
    return head.strip()


def brief_failures(answer: str) -> Iterator[str]:
    """What keeps the brief from its shape; nothing if it holds 1–3 points in the length."""
    brief = brief_of(answer)
    points = len(POINT.findall(brief))
    if points == 0:
        yield "the brief has no point"
    elif points > MAX_POINTS:
        yield f"the brief has {points} points, at most {MAX_POINTS}"
    if len(brief) > MAX_BRIEF_CHARS:
        yield f"the brief has {len(brief)} characters, at most {MAX_BRIEF_CHARS}"
