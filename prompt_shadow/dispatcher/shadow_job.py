from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class ShadowJob:
    """Payload published to Kafka by the interceptor, consumed by the dispatcher."""

    pair_id: str                     # pre-generated UUID string
    model: str
    provider: str                    # "openai" | "anthropic"
    messages: list[dict]             # original production messages
    candidate_prompt: str
    production_prompt_hash: str
    candidate_prompt_hash: str
    production_response: dict        # normalised: content, finish_reason, model, tokens
    production_latency_ms: int
    production_prompt_tokens: int | None
    production_completion_tokens: int | None
    candidate_model: str | None = None      # None → use production model
    candidate_provider: str | None = None   # None → use production provider
    extra_kwargs: dict = field(default_factory=dict)
    session_id: str | None = None
    turn_index: int | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "ShadowJob":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
