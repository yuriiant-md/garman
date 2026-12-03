"""Is a quote word for word in a contract clause? Python checks, never the model (#36).

The model finds a quote for each difference compare_deals reports; this check decides whether the
clause holds it. Words and digits must match exactly: "9 400" is not "9400", "подвійної" is not
"потрійної", and an ellipsis between two pieces is not in the clause. What does not change a word
is let through: case, the kind of space, apostrophe, quotation mark or dash, signs that are not
seen (a soft hyphen, a zero-width space), quotation marks or an ellipsis around the whole quote
and a stop sign after it. The quote must start and end on whole words: "іна товару" is not in
"Ціна товару", "9 40" or "400" is not in "9 400", "0" is not in "0,1". A quote of fewer than
MIN_QUOTE_WORDS words proves nothing: "сплачує пеню" is in many clauses.

Verbatim is not complete: "сплачує пеню" is in "не сплачує пеню", "Пеня становить 5" in "Пеня
становить 5 % ...". What a quote leaves out of its clause is for get_clause and the reader to see,
not for this check. A true quote is refused where a sign and a space join its first or last digit
to another: "7.3 10 днів", "становить 100. 2. Строк", "до 01.12.2025, 15 днів" could each be
one number, as "9 400, 00" is; the model then sends a longer quote.
"""

import re
import unicodedata
from typing import Literal

MIN_QUOTE_WORDS = 3
type QuoteProblem = Literal["too_short", "not_in_clause"]

_SIGNS = str.maketrans(
    {
        **dict.fromkeys("’ʼ‘`", "'"),
        **dict.fromkeys("«»„“”", '"'),
        **dict.fromkeys("–—‑−", "-"),
    }
)
_INVISIBLE = "Cf"  # the Unicode category of signs that are not seen: U+00AD, U+200B, U+FEFF
_ENDS = re.compile(r'^(?:\s|"|…|\.{3})+|(?:\s|"|…|[.,;:])+$')  # around the quote, not inside
_WORD = re.compile(r"\w+")
# what may stand between the digits of one number: 9 400, 01.12, 0,1, or 9 400, 00 as a scan
# spaces it; two patterns, as a lookbehind must be of one width
_NUMBER_JOINS = ("[ .,]", "[.,] ")


def quote_problem(quote: str, clause_text: str) -> QuoteProblem | None:
    """None when the clause holds the quote word for word; else why not."""
    core = _ENDS.sub("", _plain(quote))
    if len(_WORD.findall(core)) < MIN_QUOTE_WORDS:
        return "too_short"
    return None if _whole(core).search(_plain(clause_text)) else "not_in_clause"


def _plain(text: str) -> str:
    """One case, one kind of each sign, one space: what a copy may change, not a word."""
    seen = "".join(
        char
        for char in unicodedata.normalize("NFC", text)
        if unicodedata.category(char) != _INVISIBLE
    )
    return " ".join(seen.translate(_SIGNS).casefold().split())


def _whole(core: str) -> re.Pattern[str]:
    """The quote, found only where it does not cut a word or a number at either end."""
    return re.compile(_not_after(core[0]) + re.escape(core) + _not_before(core[-1]))


def _not_after(first: str) -> str:
    """What may not stand right before the quote's first sign."""
    if first.isdecimal():
        return r"(?<!\w)" + "".join(rf"(?<!\d{join})" for join in _NUMBER_JOINS)
    return r"(?<!\w)" if _WORD.match(first) else ""


def _not_before(last: str) -> str:
    """What may not stand right after the quote's last sign."""
    if last.isdecimal():
        return r"(?!\w)" + "".join(rf"(?!{join}\d)" for join in _NUMBER_JOINS)
    return r"(?!\w)" if _WORD.match(last) else ""
