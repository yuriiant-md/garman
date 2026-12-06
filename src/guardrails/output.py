"""The answer checked by code before the farmer sees it or the cache keeps it (#53).

- Phones, e-mails, IBANs and accounts left in it are masked (masking.mask_contacts): the question
  and every document are masked already, so this is the second lock, not the first. Not the tax
  numbers' rules: a sum without spaces has their shape, and money is never changed. The farmer's
  own tags such as [ГОСПОДАРСТВО] stay, and unmask() puts the farmer's details back later.
- An answer that repeats the system prompt, `min_words` words of it in a row whatever the case,
  is withdrawn: the prompt is how the service works, not an answer. Told in other words or in
  another language, it passes: a rule catches a copy, not a retelling.

A stream shows the text before the answer ends, so src/api/app.py checks what it has let out
before each chunk (repeats): once the text holds such a run, no more tokens go out, and the
`done` event carries the notice. At most the first min_words - 1 words of a copy are shown.
"""

import re
from dataclasses import dataclass

from src.documents.masking import mask_contacts

WITHDRAWN_ANSWER = (
    "Відповідь не показано: вона повторювала службові інструкції асистента. "
    "Спитайте про договір, ціну чи закон."
)
WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class CheckedAnswer:
    text: str
    withdrawn: bool  # replaced by WITHDRAWN_ANSWER


def checked_answer(answer: str, system: str, min_words: int) -> CheckedAnswer:
    if leaks(answer, system, min_words):
        return CheckedAnswer(WITHDRAWN_ANSWER, withdrawn=True)
    return CheckedAnswer(mask_contacts(answer), withdrawn=False)


def leaks(answer: str, system: str, min_words: int) -> bool:
    """True when `answer` holds `min_words` words of `system` in a row."""
    return repeats(answer, prompt_runs(system, min_words), min_words)


def prompt_runs(system: str, min_words: int) -> frozenset[tuple[str, ...]]:
    """Every `min_words` words in a row of `system`: made once, checked against a growing text."""
    return frozenset(_runs(system, min_words))


def repeats(text: str, runs: frozenset[tuple[str, ...]], min_words: int) -> bool:
    """True when `text` holds one of `runs` (prompt_runs) — a stream checks it before each chunk."""
    return not runs.isdisjoint(_runs(text, min_words))


def _runs(text: str, size: int) -> set[tuple[str, ...]]:
    words = WORD.findall(text.casefold())
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}
