from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ShadowConfig:
    # Required
    candidate_prompt: str

    # Dispatch controls
    sample_rate: float = 1.0
    daily_budget_usd: float = 10.0
    rate_limit_rpm: int = 60

    # Storage
    store_url: str = ""  # falls back to Django DATABASE_URL when empty

    # Kafka
    kafka_bootstrap_servers: str = ""  # falls back to settings.KAFKA_BOOTSTRAP_SERVERS
    kafka_topic: str = ""              # falls back to settings.KAFKA_SHADOW_TOPIC

    # Model comparison — if set, shadow call uses a different model/provider
    # than production. When None, shadow uses the same model as production.
    candidate_model: str | None = None
    candidate_provider: str | None = None  # "openai" | "anthropic"

    # Session / multi-turn
    session_id: str | None = None
    enable_incremental_replay: bool = False
    replay_divergence_threshold: float = 0.80

    # Multi-process dispatcher awareness
    # Set to the total number of dispatcher processes sharing this config.
    # BudgetGuard and RateLimiter divide their limits by this number so that
    # N processes together respect the configured daily_budget_usd and
    # rate_limit_rpm rather than each independently consuming the full quota.
    num_dispatcher_processes: int = 1

    # Sanitization hook — called on request payload before storage
    sanitize_fn: object | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.candidate_prompt:
            raise ValueError("candidate_prompt must not be empty")
        if not 0.0 <= self.sample_rate <= 1.0:
            raise ValueError("sample_rate must be in [0.0, 1.0]")
        if self.daily_budget_usd < 0:
            raise ValueError("daily_budget_usd must be >= 0")
        if self.num_dispatcher_processes < 1:
            raise ValueError("num_dispatcher_processes must be >= 1")
