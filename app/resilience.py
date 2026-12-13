"""Graceful degradation when an external AI service is down.

`call_with_fallback` runs the AI version of a component and, if the provider is
unreachable, runs the local rule-based version instead, so users get a reduced
answer rather than an error.

`CircuitBreaker` stops calling a provider that keeps failing: after `threshold`
consecutive failures it "opens" for `cooldown` seconds and every call goes
straight to the fallback (no waiting on timeouts). After the cooldown the next
call is let through as a trial; one success closes the breaker again, one more
failure re-opens it.

Only provider/network errors trigger a fallback. Bugs in our own code still raise.
"""
import threading
import time
from typing import Callable, TypeVar

import anthropic
import httpx

from app import metrics
from app.logging import log

T = TypeVar("T")

# Connection errors, timeouts, rate limits, 5xx and auth errors from the Anthropic SDK;
# any transport or HTTP status error from httpx (used by the Voyage embedder).
SERVICE_ERRORS: tuple[type[Exception], ...] = (anthropic.APIError, httpx.HTTPError)


class CircuitBreaker:
    def __init__(self, name: str, threshold: int = 3, cooldown: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.name, self.threshold, self.cooldown, self._clock = name, threshold, cooldown, clock
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()   # endpoints run in a thread pool

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._clock() < self._open_until

    def allow(self) -> bool:
        return not self.is_open

    def record_success(self) -> None:
        with self._lock:
            self._failures, self._open_until = 0, 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.threshold:
                self._open_until = self._clock() + self.cooldown
                opened = True
            else:
                opened = False
        if opened:
            log.warning("circuit_opened", service=self.name, cooldown_s=self.cooldown)


def call_with_fallback(breaker: CircuitBreaker, primary: Callable[[], T], fallback: Callable[[], T],
                       *, component: str) -> tuple[T, bool]:
    """Run `primary`; on a service error, or while the breaker is open, run `fallback`.

    Returns (result, degraded) where degraded=True means the fallback produced it."""
    if breaker.allow():
        try:
            result = primary()
        except SERVICE_ERRORS as exc:
            breaker.record_failure()
            log.warning("ai_service_failed", service=breaker.name, component=component,
                        error=type(exc).__name__, detail=str(exc)[:200])
        else:
            breaker.record_success()
            return result, False
    metrics.AI_FALLBACKS.labels(breaker.name, component).inc()
    return fallback(), True
