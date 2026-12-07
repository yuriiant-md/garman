"""The service's one alert (#54): the main model fails again and again.

Condition: the main model failed (a step made by the fallback, or every model down, a 503) on
`failures` requests within `window_s` (configs/service.yaml `alert`). Then one message, and
none again for `cooldown_s`: an outage of an hour is one message, not sixty.

Recipient: Telegram, when TELEGRAM_BOT_TOKEN and TELEGRAM_ALERT_CHAT_ID are set (.env); else
the log, at ERROR. The message says what to check: it is an alert to act on, not a graph.

The token is in the URL of every Telegram call, and httpx puts the URL in its errors: a failed
send logs the error's class and status only, never the error's text nor its traceback.

A send never holds up the request that set it off: it runs in a task of its own, kept until it
ends (an asyncio task held by nobody may be collected mid-way), and drain() waits for them all.
"""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict, PositiveInt

from src.agents.limits import StopReason
from src.agents.trace import Trace
from src.observability.metrics import model_failures, provider_error_kind

TELEGRAM_API = "https://api.telegram.org"
TELEGRAM_TIMEOUT_S = 10
TOKEN_ENV, CHAT_ENV = "TELEGRAM_BOT_TOKEN", "TELEGRAM_ALERT_CHAT_ID"
SECONDS_IN_MINUTE = 60

logger = logging.getLogger(__name__)


class AlertRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    failures: PositiveInt = 3  # requests whose main model failed...
    window_s: PositiveInt = 600  # ...within this window
    cooldown_s: PositiveInt = 1800  # no second message sooner


def main_model_failed(trace: Trace) -> bool:
    """The run's own model was down: a step fell back, or no model answered at all."""
    return trace.stop_reason is StopReason.UNAVAILABLE or any(
        step.fallback_from for step in trace.own_steps
    )


class Notifier(Protocol):
    async def send(self, text: str) -> None:
        """Deliver `text`; never raises: a failed send goes to the log."""
        ...


class LogNotifier:
    async def send(self, text: str) -> None:
        logger.error("ALERT: %s", text)


@dataclass(frozen=True)
class TelegramNotifier:
    token: str = field(repr=False)  # in the URL of each call: never in a repr or the log
    chat_id: str
    transport: httpx.AsyncBaseTransport | None = None  # the tests' MockTransport

    async def send(self, text: str) -> None:
        try:
            async with httpx.AsyncClient(
                base_url=TELEGRAM_API, timeout=TELEGRAM_TIMEOUT_S, transport=self.transport
            ) as client:
                reply = await client.post(
                    f"/bot{self.token}/sendMessage", json={"chat_id": self.chat_id, "text": text}
                )
                reply.raise_for_status()
        except httpx.HTTPStatusError as error:  # its text holds the URL, so the token
            logger.error(
                "alert not sent to Telegram (status %s): %s", error.response.status_code, text
            )
        except (httpx.HTTPError, httpx.InvalidURL) as error:  # InvalidURL: a token or chat
            logger.error("alert not sent to Telegram (%s): %s", type(error).__name__, text)


def notifier_from_env(environ: Mapping[str, str]) -> Notifier:
    """Telegram when both its variables are set, else the log."""
    token, chat = environ.get(TOKEN_ENV, ""), environ.get(CHAT_ENV, "")
    if token and chat:
        return TelegramNotifier(token, chat)
    return LogNotifier()


class FailureAlert:
    """The rule over the runs as they end; mutable: the failures in the window, the last send."""

    def __init__(
        self, rule: AlertRule, notifier: Notifier, now: Callable[[], float] = time.monotonic
    ) -> None:
        self.rule = rule
        self.notifier = notifier
        self.now = now
        self._failures: deque[float] = deque()
        self._last_sent: float | None = None
        self._sending: set[asyncio.Task[None]] = set()

    def record(self, trace: Trace) -> None:
        """Count a run whose main model failed; past the rule, send the alert in a task."""
        if not main_model_failed(trace):
            return
        at = self.now()
        self._failures.append(at)
        while at - self._failures[0] >= self.rule.window_s:
            self._failures.popleft()
        if len(self._failures) < self.rule.failures:
            return
        if self._last_sent is not None and at - self._last_sent < self.rule.cooldown_s:
            return
        self._last_sent = at
        last = model_failures(trace)[-1:]  # what failed this time, for the message
        kind = provider_error_kind(last[0]) if last else "other"
        task = asyncio.get_running_loop().create_task(self.notifier.send(self._text(kind)))
        self._sending.add(task)
        task.add_done_callback(self._sent)

    async def drain(self) -> None:
        """Wait for the sends under way: the tests, and the service's stop."""
        await asyncio.gather(*self._sending, return_exceptions=True)

    def _sent(self, task: asyncio.Task[None]) -> None:
        self._sending.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("alert not sent: %s", type(error).__name__)

    def _text(self, kind: str) -> str:
        rule = self.rule
        return (
            f"Гарман: основна модель не відповіла в {len(self._failures)} запитах "
            f"за {rule.window_s // SECONDS_IN_MINUTE} хв (остання помилка: {kind}). "
            "Поки так, сервіс відповідає запасною моделлю, а без неї — 503. "
            "Перевірте status.anthropic.com, кредити й ліміти ключа API в консолі Anthropic "
            "і що змінна MODEL_FAULTS порожня (її задають лише для навчальної тревоги). "
            f"Наступне сповіщення — не раніше ніж за {rule.cooldown_s // SECONDS_IN_MINUTE} хв."
        )
