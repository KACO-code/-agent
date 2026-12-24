"""Small thread-safe circuit breaker with a single half-open probe."""
from __future__ import annotations

from threading import Lock
from time import monotonic


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 15):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.failures = 0
        self.opened_at: float | None = None
        self.probe_active = False
        self._lock = Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.opened_at is None:
                return True
            if monotonic() - self.opened_at < self.cooldown_seconds or self.probe_active:
                return False
            self.probe_active = True
            return True

    def success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None
            self.probe_active = False

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            self.probe_active = False
            if self.failures >= self.failure_threshold:
                self.opened_at = monotonic()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self.opened_at is not None
