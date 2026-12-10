"""Personal data masked in every log record of the service (#53).

The service logs failures, not questions, but a failure's text may quote what failed: a model's
error, a tool's exception with its arguments. While masked_logs() holds, each record is masked as
it is made (logging.setLogRecordFactory), whatever logger and handler it goes to, uvicorn's too:
the message with its arguments (for uvicorn's access log, each argument on its own, as its
formatter reads them), and the traceback of an exception. Tags as in the contracts
(masking.mask_pii): [ТЕЛЕФОН], [IBAN], [EMAIL], [РНОКПП], [ПІБ] …

A log call must never raise or stall where it is made: a record is cut to MAX_LOG_CHARS before
it is masked (mask_pii is slow on long text), and a record that cannot be formatted or masked is
written as a notice, never as its raw text. A second masked_logs() inside the first (two
lifespans in one process) changes nothing; leaving restores the factory before only while ours
is still the one installed.
"""

import logging
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from src.documents.masking import mask_pii

MAX_LOG_CHARS = 4000  # of a message; a traceback keeps its last MAX_LOG_CHARS
CUT = "…"
NOT_MASKED = "[log record not masked: {error}]"
MASKING = "_garman_masking"  # the mark of our factory, so a nested call sees it
# Loggers whose formatter unpacks record.args itself: uvicorn's AccessFormatter reads five values
# (client, method, path, HTTP version, status). Their text arguments are masked one by one and the
# tuple stays; the message is uvicorn's own format, with no data in it (#68). uvicorn passes them
# as str and int. Any other record of these loggers (another number of args, an f-string) is
# masked whole, as every other record.
ARGS_READ_BY_FORMATTER = frozenset({"uvicorn.access"})
ACCESS_ARGS = 5


def masked_text(text: str) -> str:
    return mask_pii(text)[0]


@contextmanager
def masked_logs(mask: Callable[[str], str] = masked_text) -> Iterator[None]:
    """Every record made inside is masked; the factory before is back on leaving."""
    previous = logging.getLogRecordFactory()
    if getattr(previous, MASKING, False):
        yield  # masked already
        return

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        return _masked(previous(*args, **kwargs), mask)

    setattr(factory, MASKING, True)
    logging.setLogRecordFactory(factory)
    try:
        yield
    finally:
        if logging.getLogRecordFactory() is factory:  # one set later stays its owner's
            logging.setLogRecordFactory(previous)


def _masked(record: logging.LogRecord, mask: Callable[[str], str]) -> logging.LogRecord:
    # a LogRecord is made to be filled in place: the handlers read only these fields
    if (
        record.name in ARGS_READ_BY_FORMATTER
        and isinstance(record.args, tuple)
        and len(record.args) == ACCESS_ARGS
    ):
        record.args = tuple(_masked_arg(arg, mask) for arg in record.args)
    else:
        record.msg, record.args = _safe(lambda: mask(_head(record.getMessage()))), None
    exc_info = record.exc_info
    if exc_info and exc_info[0] is not None:
        # a formatter uses exc_text when set, so the masked one is what is written
        record.exc_text = _safe(
            lambda: mask(_tail("".join(traceback.format_exception(*exc_info)).rstrip()))
        )
    if record.stack_info:
        record.stack_info = _safe(lambda: mask(_tail(record.stack_info or "")))
    return record


def _masked_arg(arg: object, mask: Callable[[str], str]) -> object:
    """A text argument masked on its own; a number (the status code) stays a number."""
    return _safe(lambda: mask(_head(arg))) if isinstance(arg, str) else arg


def _safe(masked: Callable[[], str]) -> str:
    try:
        return masked()
    except Exception as error:  # noqa: BLE001 — a log call never raises where it is made
        return NOT_MASKED.format(error=type(error).__name__)


def _head(text: str) -> str:
    return text if len(text) <= MAX_LOG_CHARS else text[:MAX_LOG_CHARS] + CUT


def _tail(text: str) -> str:
    return text if len(text) <= MAX_LOG_CHARS else CUT + text[-MAX_LOG_CHARS:]
