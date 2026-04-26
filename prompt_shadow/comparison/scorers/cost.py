from __future__ import annotations

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO
from prompt_shadow.dispatcher.budget import MODEL_PRICING


class CostDeltaScorer(BaseScorer):
    """Pure-arithmetic cost comparison. <1 ms per pair."""

    @property
    def name(self) -> str:
        return "cost_delta"

    @property
    def tier(self) -> ScorerTier:
        return ScorerTier.TIER_1

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        pricing = MODEL_PRICING.get(pair.model) or MODEL_PRICING["_default"]

        prod_in = pair.production_prompt_tokens or 0
        prod_out = pair.production_completion_tokens or 0
        cand_in = pair.shadow_prompt_tokens or 0
        cand_out = pair.shadow_completion_tokens or 0

        prod_cost = (prod_in / 1_000_000) * pricing[0] + (prod_out / 1_000_000) * pricing[1]
        cand_cost = (cand_in / 1_000_000) * pricing[0] + (cand_out / 1_000_000) * pricing[1]

        delta_usd = cand_cost - prod_cost
        delta_pct = ((delta_usd / prod_cost) * 100) if prod_cost > 0 else 0.0

        flags: list[str] = []
        if delta_pct > 50:
            flags.append(f"cost_increase({delta_pct:.0f}%)")
        elif delta_pct < -50:
            flags.append(f"cost_decrease({abs(delta_pct):.0f}%)")

        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=1.0,  # cost is informational, not a quality signal
            flags=flags,
            metadata={
                "production_cost_usd": prod_cost,
                "candidate_cost_usd": cand_cost,
                "delta_usd": delta_usd,
                "delta_pct": delta_pct,
            },
            route_to_next_tier=False,
        )
