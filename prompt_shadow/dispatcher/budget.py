from __future__ import annotations

import threading
from datetime import date

# Input / output cost per 1M tokens (USD). Output costs more — models generate fewer tokens.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    # Anthropic
    "claude-opus-4-7": (15.00, 75.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (0.80, 4.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-haiku-20240307": (0.25, 1.25),
    # Fallback — conservative estimate uses gpt-4o pricing
    "_default": (2.50, 10.00),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return estimated USD cost for a single call."""
    pricing = MODEL_PRICING.get(model) or MODEL_PRICING["_default"]
    return (prompt_tokens / 1_000_000) * pricing[0] + (completion_tokens / 1_000_000) * pricing[1]


class BudgetGuard:
    """Thread-safe daily spend tracker. Resets automatically at UTC midnight.

    When multiple dispatcher processes share a config, pass num_processes so each
    process enforces its proportional share of the daily budget rather than letting
    N processes each think they own the full quota (which would allow N× overspend).
    """

    def __init__(self, daily_budget_usd: float, num_processes: int = 1) -> None:
        if num_processes < 1:
            raise ValueError("num_processes must be >= 1")
        self._budget = daily_budget_usd / num_processes
        self._spent = 0.0
        self._today = date.today()
        self._lock = threading.Lock()

    def check_and_reserve(self, estimated_cost: float) -> bool:
        """Reserve estimated_cost against the daily budget. Returns False if over budget."""
        with self._lock:
            self._maybe_reset()
            if self._spent + estimated_cost > self._budget:
                return False
            self._spent += estimated_cost
            return True

    def record_actual(self, actual_cost: float, reserved_cost: float) -> None:
        """Replace the reserved estimate with the real cost after the call completes."""
        with self._lock:
            self._maybe_reset()
            self._spent = max(0.0, self._spent - reserved_cost + actual_cost)

    @property
    def spent(self) -> float:
        with self._lock:
            self._maybe_reset()
            return self._spent

    @property
    def remaining(self) -> float:
        with self._lock:
            self._maybe_reset()
            return max(0.0, self._budget - self._spent)

    def _maybe_reset(self) -> None:
        today = date.today()
        if today != self._today:
            self._spent = 0.0
            self._today = today
