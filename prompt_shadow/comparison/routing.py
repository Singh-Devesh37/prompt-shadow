from __future__ import annotations

import random
from enum import Enum

from prompt_shadow.comparison.base_scorer import ScorerResult


class RoutingDecision(Enum):
    CLEAN = "clean"      # store Tier 1 scores only
    TIER_2 = "tier_2"   # run MiniCheck
    TIER_3 = "tier_3"   # run LLM judge


def route(tier1_results: list[ScorerResult], random_sample_rate: float = 0.05) -> tuple[RoutingDecision, str]:
    """Decide which tier a pair needs based on Tier 1 scorer signals.

    Priority order:
    1. Hard flags from any scorer  → TIER_3 (skip Tier 2 entirely)
    2. Soft flags from structural  → TIER_2
    3. Random baseline sample      → TIER_3
    4. No flags                    → CLEAN
    """
    structural = _get(tier1_results, "structural")
    bertscore = _get(tier1_results, "bertscore")

    # ------------------------------------------------------------------
    # Hard flags → Tier 3 direct
    # ------------------------------------------------------------------
    for result in tier1_results:
        if result.route_to_next_tier and result.route_reason in (
            "refusal_mismatch", "nli_contradiction", "format_break"
        ):
            return RoutingDecision.TIER_3, result.route_reason

    # ------------------------------------------------------------------
    # Soft flags → Tier 2
    # ------------------------------------------------------------------
    if bertscore and bertscore.route_to_next_tier:
        return RoutingDecision.TIER_2, bertscore.route_reason or "semantic_drift"

    if structural:
        meta = structural.metadata
        ratio = meta.get("length_ratio", 1.0)
        if ratio < 0.4 or ratio > 2.5:
            return RoutingDecision.TIER_2, "length_anomaly"

    # ------------------------------------------------------------------
    # Random baseline sample → Tier 3 (catches blind spots in Tier 1)
    # ------------------------------------------------------------------
    if random.random() < random_sample_rate:
        return RoutingDecision.TIER_3, "random_sample"

    return RoutingDecision.CLEAN, ""


def _get(results: list[ScorerResult], name: str) -> ScorerResult | None:
    for r in results:
        if r.scorer_name == name:
            return r
    return None
