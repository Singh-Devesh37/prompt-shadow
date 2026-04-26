from __future__ import annotations

import threading
import time


class TokenBucket:
    """Thread-safe token bucket. One token = one API call."""

    def __init__(self, rate: float, capacity: float) -> None:
        self._rate = rate          # tokens refilled per second
        self._capacity = capacity  # max tokens
        self._tokens = capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        """Consume one token. Returns True if acquired, False if empty."""
        with self._lock:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now


class RateLimiter:
    """Per-provider token bucket rate limiter.

    Uses 30% of the configured RPM to leave headroom for production traffic.
    Bucket capacity is sized for a 10-second burst window.

    Pass num_processes when multiple dispatcher processes share the same API
    quota so each process enforces its proportional share of rate_limit_rpm.
    """

    _PRODUCTION_HEADROOM = 0.30

    def __init__(self, rate_limit_rpm: int = 60, num_processes: int = 1) -> None:
        if num_processes < 1:
            raise ValueError("num_processes must be >= 1")
        effective_rps = (rate_limit_rpm * self._PRODUCTION_HEADROOM) / 60.0 / num_processes
        self._rate = effective_rps
        self._capacity = max(1.0, effective_rps * 10)
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def acquire(self, provider: str) -> bool:
        return self._bucket(provider).acquire()

    def _bucket(self, provider: str) -> TokenBucket:
        with self._lock:
            if provider not in self._buckets:
                self._buckets[provider] = TokenBucket(self._rate, self._capacity)
            return self._buckets[provider]
