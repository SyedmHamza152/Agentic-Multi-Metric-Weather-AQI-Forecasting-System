"""Circuit breaker for remote backends (Hopsworks feature store / model registry).

After `failure_threshold` consecutive failures the breaker opens for `cooldown_seconds`,
so a frozen/unreachable backend is probed once per cooldown instead of on every call.
A single success closes it again. Time is injectable for tests.
"""
from __future__ import annotations

import time
from typing import Callable, Optional


class CircuitBreaker:
    def __init__(self, name: str = "backend", cooldown_seconds: float = 1800.0,
                 failure_threshold: int = 1,
                 clock: Callable[[], float] = time.time) -> None:
        self.name = name
        self.cooldown_seconds = cooldown_seconds
        self.failure_threshold = failure_threshold
        self._clock = clock
        self._failures = 0
        self._opened_at: Optional[float] = None
        self.last_error: str = ""
        self.last_success_at: Optional[float] = None

    @property
    def open(self) -> bool:
        """True while the breaker is cooling down after failures."""
        if self._opened_at is None:
            return False
        if self._clock() - self._opened_at >= self.cooldown_seconds:
            return False                      # cooldown elapsed: allow one probe
        return True

    @property
    def consecutive_failures(self) -> int:
        return self._failures

    def allow(self) -> bool:
        return not self.open

    def success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self.last_success_at = self._clock()
        self.last_error = ""

    def failure(self, error: str) -> None:
        self._failures += 1
        self.last_error = error
        if self._failures >= self.failure_threshold:
            self._opened_at = self._clock()

    def status(self) -> dict:
        return {"name": self.name, "open": self.open, "consecutive_failures": self._failures,
                "cooldown_seconds": self.cooldown_seconds, "last_error": self.last_error,
                "last_success_at": self.last_success_at}
