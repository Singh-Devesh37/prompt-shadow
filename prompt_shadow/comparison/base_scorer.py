from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ScorerTier(Enum):
    TIER_1 = 1  # always runs, $0
    TIER_2 = 2  # runs on routed pairs, $0
    TIER_3 = 3  # runs on flagged/sampled pairs, may cost $


@dataclass(slots=True)
class ScorerResult:
    scorer_name: str
    tier: ScorerTier
    score: float                    # primary scalar 0-1; use 0.0 when not applicable
    flags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    route_to_next_tier: bool = False
    route_reason: str | None = None


@dataclass(slots=True)
class ShadowPairDTO:
    """Provider-agnostic view of a shadow pair. All scorers receive this."""
    pair_id: str
    production_content: str
    candidate_content: str
    user_query: str                  # last user message — used by LLM judge
    model: str
    candidate_prompt_hash: str
    production_prompt_tokens: int | None = None
    production_completion_tokens: int | None = None
    shadow_prompt_tokens: int | None = None
    shadow_completion_tokens: int | None = None
    session_id: str | None = None
    provider: str = ""


class BaseScorer(ABC):
    @abstractmethod
    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def tier(self) -> ScorerTier:
        raise NotImplementedError

    def error_result(self) -> ScorerResult:
        """Return a safe fallback ScorerResult when score() raises unexpectedly.

        Tier 1/2 scorers route to the next tier on error (conservative escalation).
        Tier 3 scorers do not route further — there is nowhere left to go.
        """
        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=0.0,
            flags=["computation_error"],
            metadata={"error": True},
            route_to_next_tier=self.tier != ScorerTier.TIER_3,
            route_reason="computation_error" if self.tier != ScorerTier.TIER_3 else None,
        )
