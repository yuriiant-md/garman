"""The service's own log lines (#54), each with the trace id of the request it was made for.

uvicorn sets up only its own loggers: the "src" ones have no handler, so Python's last resort
shows their WARNING and above, bare, and drops INFO. While the service runs, traced_logs gives
"src" a handler of its own: INFO and above, with the time, the level, the logger and the trace
id, the one the farmer got in X-Trace-Id and the trace line keeps. Outside a request the id is
"-". The masking of personal data (guardrails/log_masking.py) is done when a record is made,
before any handler: these lines are masked as every other.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

from src.observability.stages import current_scope

SERVICE_LOGGER = "src"
HTTP_CLIENT_LOGGER = "httpx"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(trace_id)s] %(message)s"
NO_TRACE = "-"


class TraceIdFilter(logging.Filter):
    """Gives each record the trace id of its request; lets every record through."""

    def filter(self, record: logging.LogRecord) -> bool:
        scope = current_scope()
        record.trace_id = scope.trace_id if scope is not None else NO_TRACE
        return True


@contextmanager
def traced_logs(stream: TextIO | None = None) -> Iterator[None]:
    """The service's lines to `stream` (stderr by default) while inside; gone on leaving."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler.addFilter(TraceIdFilter())
    logger = logging.getLogger(SERVICE_LOGGER)
    level = logger.level
    if level == logging.NOTSET or level > logging.INFO:
        logger.setLevel(logging.INFO)
    # httpx writes each request's URL at INFO, and Telegram's URL holds the bot's token
    # (alert.py): its INFO lines stay out, whatever logging is set up later
    client_logger = logging.getLogger(HTTP_CLIENT_LOGGER)
    client_level = client_logger.level
    if client_level < logging.WARNING:
        client_logger.setLevel(logging.WARNING)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        client_logger.setLevel(client_level)
