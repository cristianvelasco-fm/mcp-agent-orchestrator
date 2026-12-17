"""Resilience primitives for tool execution.

Hard-won production rules:
- A hung tool is worse than a failed tool: every call gets a timeout.
- Retries are bounded (max 2) with exponential backoff + jitter, and only
  for retryable failures. Validation errors never retry the same arguments.
- A flapping dependency gets a circuit breaker: fail fast, probe later.
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

MAX_RETRIES = 2
BASE_BACKOFF_S = 0.5
DEFAULT_TIMEOUT_S = 10.0


class RetryableError(Exception):
    """Transient failure: timeout, 5xx, connection reset."""


class CircuitOpen(Exception):
    def __init__(self, name: str, retry_at: float):
        self.name = name
        self.retry_at = retry_at
        super().__init__(f"circuit '{name}' is open; failing fast")


class _State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int = 5
    cooldown_seconds: float = 30.0

    _state: _State = _State.CLOSED
    _failures: int = 0
    _opened_at: float = 0.0

    def _now(self) -> float:
        return time.monotonic()

    def before_call(self) -> None:
        if self._state is _State.OPEN:
            if self._now() - self._opened_at >= self.cooldown_seconds:
                self._state = _State.HALF_OPEN  # allow one probe
            else:
                raise CircuitOpen(self.name, self._opened_at + self.cooldown_seconds)

    def on_success(self) -> None:
        self._state = _State.CLOSED
        self._failures = 0

    def on_failure(self) -> None:
        self._failures += 1
        if self._state is _State.HALF_OPEN or self._failures >= self.failure_threshold:
            self._state = _State.OPEN
            self._opened_at = self._now()


async def call_with_resilience(
    fn: Callable[[], Awaitable[T]],
    breaker: CircuitBreaker,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = MAX_RETRIES,
) -> T:
    """Run an async call under timeout, bounded retries and a circuit breaker."""
    attempt = 0
    while True:
        breaker.before_call()
        try:
            result = await asyncio.wait_for(fn(), timeout=timeout_s)
        except (RetryableError, asyncio.TimeoutError) as exc:
            breaker.on_failure()
            if attempt >= max_retries:
                raise RetryableError(
                    f"gave up after {attempt + 1} attempts: {exc}"
                ) from exc
            delay = BASE_BACKOFF_S * (2**attempt) + random.uniform(0, 0.25)
            await asyncio.sleep(delay)
            attempt += 1
        except Exception:
            # Non-retryable: count it against the breaker and surface at once.
            breaker.on_failure()
            raise
        else:
            breaker.on_success()
            return result
