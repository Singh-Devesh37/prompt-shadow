from __future__ import annotations

import threading
import time
from enum import Enum


class CircuitState(Enum):
    CLOSED = "closed"        # normal — calls pass through
    OPEN = "open"            # failing — calls rejected
    HALF_OPEN = "half_open"  # recovery probe — one trial call allowed


class CircuitBreaker:
    """Per-provider circuit breaker with exponential backoff recovery.

    State machine:
      CLOSED    --[failure_threshold failures]--> OPEN
      OPEN      --[recovery_timeout elapsed]  --> HALF_OPEN
      HALF_OPEN --[success]                   --> CLOSED  (resets backoff counter)
      HALF_OPEN --[failure]                   --> OPEN    (doubles recovery timeout)

    Recovery timeout doubles on each consecutive probe failure, up to max_timeout.
    This prevents probe-storm on long outages — a provider down for 5 minutes
    is probed every 5 minutes rather than every 30 seconds.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        base_timeout: float = 30.0,
        max_timeout: float = 300.0,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._base_timeout = base_timeout
        self._max_timeout = max_timeout
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = 0.0
        self._consecutive_open_count = 0
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition()
            return self._state

    def is_open(self) -> bool:
        """Return True if calls should be rejected (circuit is OPEN)."""
        with self._lock:
            self._maybe_transition()
            return self._state == CircuitState.OPEN

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._consecutive_open_count = 0
            self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                # Probe failed — increment backoff counter then reopen
                self._consecutive_open_count += 1
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
            else:
                self._failure_count += 1
                if self._failure_count >= self._failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = time.monotonic()

    def _current_recovery_timeout(self) -> float:
        """Exponential backoff: base * 2^consecutive_opens, capped at max."""
        return min(self._base_timeout * (2 ** self._consecutive_open_count), self._max_timeout)

    def _maybe_transition(self) -> None:
        """Called under lock. Transition OPEN → HALF_OPEN when timeout elapsed."""
        if (
            self._state == CircuitState.OPEN
            and time.monotonic() - self._opened_at >= self._current_recovery_timeout()
        ):
            self._state = CircuitState.HALF_OPEN


class CircuitBreakerRegistry:
    """Manages one CircuitBreaker per provider. Thread-safe."""

    def __init__(
        self,
        failure_threshold: int = 5,
        base_timeout: float = 30.0,
        max_timeout: float = 300.0,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._base_timeout = base_timeout
        self._max_timeout = max_timeout
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()

    def get(self, provider: str) -> CircuitBreaker:
        with self._lock:
            if provider not in self._breakers:
                self._breakers[provider] = CircuitBreaker(
                    failure_threshold=self._failure_threshold,
                    base_timeout=self._base_timeout,
                    max_timeout=self._max_timeout,
                )
            return self._breakers[provider]
