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
`done` event carries the notice. At most the first min_words - 1 words of a copy are shown. Its
contacts are masked a sentence at a time, before the sentence goes out (#70, src/api/stream.py).

The trace line keeps what the model wrote, a withdrawn answer too, so that it shows why it was
withdrawn; but with its contacts masked, in the answer and in each step's text (masked_trace).
The tool calls' arguments and results are kept as they are: the model reads only masked text
(the question masked at the service's door, the contracts by the contracts server), so they
hold tags already; the answer's mask is the second lock, not the first.
"""

import re
from dataclasses import dataclass

from src.agents.trace import Trace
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


def masked_trace(trace: Trace) -> Trace:
    """The trace as its line is written (#70): contacts masked in the answer and the steps."""
    steps = tuple(
        step.model_copy(update={"text": mask_contacts(step.text)}) for step in trace.steps
    )
    answer = None if trace.answer is None else mask_contacts(trace.answer)
    return trace.model_copy(update={"answer": answer, "steps": steps})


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
