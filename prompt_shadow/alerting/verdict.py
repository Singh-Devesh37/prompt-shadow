from __future__ import annotations

from datetime import timedelta

from django.db.models import Avg
from django.utils import timezone

from prompt_shadow.comparison.significance import (
    MIN_JUDGED_FOR_VERDICT,
    MIN_PAIRS_FOR_VERDICT,
    MIN_PAIRS_HIGH_CONFIDENCE,
    metric_significance,
)

# ---------------------------------------------------------------------------
# JSONB aggregation helpers — PostgreSQL-native with SQLite fallback
# ---------------------------------------------------------------------------

def _count_jsonb_flag(scores_qs, scorer_name: str, array_field: str, flag: str) -> int:
    """Count scores where metadata[array_field] contains flag.

    On PostgreSQL: single COUNT WHERE with JSONB containment operator.
    On SQLite (tests): loads only the relevant scorer rows and counts in Python.
    """
    from django.db import connection

    qs = scores_qs.filter(scorer_name=scorer_name)
    if connection.vendor == "postgresql":
        return qs.filter(**{f"metadata__{array_field}__contains": [flag]}).count()
    return sum(1 for m in qs.values_list("metadata", flat=True) if flag in (m.get(array_field) or []))


def _count_jsonb_bool(scores_qs, scorer_name: str, key: str) -> int:
    """Count scores where metadata[key] is True.

    On PostgreSQL: single COUNT WHERE with JSONB bool lookup.
    On SQLite (tests): loads only the relevant scorer rows and counts in Python.
    """
    from django.db import connection

    qs = scores_qs.filter(scorer_name=scorer_name)
    if connection.vendor == "postgresql":
        return qs.filter(**{f"metadata__{key}": True}).count()
    return sum(1 for m in qs.values_list("metadata", flat=True) if m.get(key))


# ---------------------------------------------------------------------------
# Thresholds — single source of truth shared by summary view and alert detector
# ---------------------------------------------------------------------------

SAFE_THRESHOLDS = {
    "contradiction_rate": 0.02,
    "format_regression_rate": 0.01,
    "refusal_mismatch_rate": 0.01,
    "judge_regression_rate": 0.03,
    "avg_bertscore_f1_min": 0.88,
}

UNSAFE_THRESHOLDS = {
    "contradiction_rate": 0.05,
    "format_regression_rate": 0.05,
    "refusal_mismatch_rate": 0.05,
    "judge_regression_rate": 0.10,
}

# Ordered set of all possible verdicts from best to worst.
VERDICT_ORDER = ["SAFE", "REVIEW_REQUIRED", "UNSAFE", "INSUFFICIENT_DATA"]


def _compute_readiness(pairs_qs, total_pairs: int) -> dict:
    """Return a confidence-countdown block for inclusion in the summary response.

    Traffic rate is estimated from pairs created in the last 6 hours.
    ETA is expressed in hours; None when rate is zero and target not yet reached.
    """
    window_start = timezone.now() - timedelta(hours=6)
    recent_count = pairs_qs.filter(created_at__gte=window_start).count()
    rate_per_hour = recent_count / 6.0  # pairs per hour

    def _eta(target: int) -> float | None:
        if total_pairs >= target:
            return 0.0
        if rate_per_hour <= 0:
            return None
        return round((target - total_pairs) / rate_per_hour, 1)

    return {
        "pairs_collected": total_pairs,
        "pairs_needed_for_verdict": MIN_PAIRS_FOR_VERDICT,
        "pairs_needed_for_confidence": MIN_PAIRS_HIGH_CONFIDENCE,
        "is_verdict_ready": total_pairs >= MIN_PAIRS_FOR_VERDICT,
        "is_high_confidence": total_pairs >= MIN_PAIRS_HIGH_CONFIDENCE,
        "traffic_rate_per_hour": round(rate_per_hour, 2),
        "eta_verdict_hours": _eta(MIN_PAIRS_FOR_VERDICT),
        "eta_confidence_hours": _eta(MIN_PAIRS_HIGH_CONFIDENCE),
    }


# ---------------------------------------------------------------------------
# Private helpers — extracted for testability and single responsibility
# ---------------------------------------------------------------------------

def _fetch_pair_scores(candidate_hash: str):
    """Perform all DB access for a candidate hash.

    Returns (pairs_qs, scores_qs, total_pairs, shadow_meta, scored_pairs).
    When no pairs exist, total_pairs is 0 and all other values are None/0.
    """
    from prompt_shadow.store.models import ComparisonScore, ShadowPair

    pairs = ShadowPair.objects.filter(candidate_prompt_hash=candidate_hash)
    total_pairs = pairs.count()
    if total_pairs == 0:
        return None, None, 0, None, 0

    shadow_meta = (
        pairs.filter(shadow_model__isnull=False)
        .values("shadow_model", "shadow_provider")
        .first()
    )

    pair_ids = list(pairs.values_list("id", flat=True))
    scores_qs = ComparisonScore.objects.filter(pair_id__in=pair_ids)
    scored_pairs = scores_qs.values("pair_id").distinct().count()

    return pairs, scores_qs, total_pairs, shadow_meta, scored_pairs


def _compute_rate_metrics(scores_qs, total_pairs: int) -> dict:
    """Compute all rate metrics from a scores queryset.

    Returns a dict with the six rate keys plus n_judge (used by significance
    and verdict but excluded from the public metrics payload).
    """
    avg_f1_raw = scores_qs.filter(scorer_name="bertscore").aggregate(avg=Avg("score"))["avg"] or 0.0

    format_regressions = _count_jsonb_flag(scores_qs, "structural", "flags", "format_break")
    refusal_mismatches = _count_jsonb_flag(scores_qs, "structural", "flags", "refusal_mismatch")
    contradictions = _count_jsonb_bool(scores_qs, "nli_contradiction", "has_contradiction")
    n_judge = scores_qs.filter(scorer_name="llm_judge").count()
    judge_regressions = _count_jsonb_bool(scores_qs, "llm_judge", "regression_detected")

    cost = list(scores_qs.filter(scorer_name="cost_delta").values_list("metadata", flat=True))
    avg_cost_delta_pct = (sum(m.get("delta_pct", 0.0) for m in cost) / len(cost)) if cost else 0.0

    return {
        "avg_bertscore_f1": round(float(avg_f1_raw), 4),
        "contradiction_rate": round(contradictions / total_pairs, 4) if total_pairs else 0.0,
        "format_regression_rate": round(format_regressions / total_pairs, 4) if total_pairs else 0.0,
        "refusal_mismatch_rate": round(refusal_mismatches / total_pairs, 4) if total_pairs else 0.0,
        "judge_regression_rate": round(judge_regressions / n_judge, 4) if n_judge else 0.0,
        "avg_cost_delta_pct": round(avg_cost_delta_pct, 2),
        "n_judge": n_judge,
    }


def _build_significance(metrics: dict, total_pairs: int, n_judge: int) -> dict:
    """Compute per-metric significance blocks from rate metrics."""
    return {
        "contradiction_rate": metric_significance(
            "contradiction_rate", metrics["contradiction_rate"],
            UNSAFE_THRESHOLDS["contradiction_rate"], total_pairs
        ),
        "format_regression_rate": metric_significance(
            "format_regression_rate", metrics["format_regression_rate"],
            UNSAFE_THRESHOLDS["format_regression_rate"], total_pairs
        ),
        "refusal_mismatch_rate": metric_significance(
            "refusal_mismatch_rate", metrics["refusal_mismatch_rate"],
            UNSAFE_THRESHOLDS["refusal_mismatch_rate"], total_pairs
        ),
        "judge_regression_rate": metric_significance(
            "judge_regression_rate", metrics["judge_regression_rate"],
            UNSAFE_THRESHOLDS["judge_regression_rate"], n_judge
        ),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_verdict_for_hash(candidate_hash: str) -> dict | None:
    """Compute the current verdict and metrics for a candidate prompt hash.

    Returns a dict with keys: verdict, total_pairs, scored_pairs, metrics,
    significance_note. Returns None when no pairs exist for the hash.
    """
    pairs, scores_qs, total_pairs, shadow_meta, scored_pairs = _fetch_pair_scores(candidate_hash)
    if total_pairs == 0:
        return None

    shadow_model = shadow_meta["shadow_model"] if shadow_meta else None
    shadow_provider = shadow_meta["shadow_provider"] if shadow_meta else None

    rate_data = _compute_rate_metrics(scores_qs, total_pairs)
    n_judge = rate_data["n_judge"]
    significance = _build_significance(rate_data, total_pairs, n_judge)

    metrics = {k: v for k, v in rate_data.items() if k != "n_judge"}
    metrics["significance"] = significance

    verdict, significance_note = compute_verdict(metrics, total_pairs, n_judge, significance)
    readiness = _compute_readiness(pairs, total_pairs)

    return {
        "candidate_prompt_hash": candidate_hash,
        "verdict": verdict,
        "total_pairs": total_pairs,
        "scored_pairs": scored_pairs,
        "metrics": metrics,
        "significance_note": significance_note,
        "shadow_model": shadow_model,
        "shadow_provider": shadow_provider,
        "readiness": readiness,
    }


def compute_verdict(
    metrics: dict,
    total_pairs: int,
    n_judge: int,
    significance: dict,
) -> tuple[str, str]:
    """Return (verdict, significance_note).

    Verdict states:
      INSUFFICIENT_DATA  — fewer than MIN_PAIRS_FOR_VERDICT pairs.
      UNSAFE             — a rate exceeds UNSAFE threshold AND is significant.
      REVIEW_REQUIRED    — breach exists but not yet significant, or grey zone.
      SAFE               — all metrics within SAFE thresholds.
    """
    if total_pairs < MIN_PAIRS_FOR_VERDICT:
        return (
            "INSUFFICIENT_DATA",
            f"Only {total_pairs} pairs collected. Minimum {MIN_PAIRS_FOR_VERDICT} required for a reliable verdict.",
        )

    cr = metrics["contradiction_rate"]
    fr = metrics["format_regression_rate"]
    rm = metrics["refusal_mismatch_rate"]
    jr = metrics["judge_regression_rate"]
    f1 = metrics["avg_bertscore_f1"]

    rate_checks = [
        ("contradiction_rate",     cr, UNSAFE_THRESHOLDS["contradiction_rate"]),
        ("format_regression_rate", fr, UNSAFE_THRESHOLDS["format_regression_rate"]),
        ("refusal_mismatch_rate",  rm, UNSAFE_THRESHOLDS["refusal_mismatch_rate"]),
        ("judge_regression_rate",  jr, UNSAFE_THRESHOLDS["judge_regression_rate"]),
    ]

    unsafe_breaches = [
        (name, rate) for name, rate, threshold in rate_checks if rate > threshold
    ]

    if unsafe_breaches:
        significant_breaches = [
            name for name, _ in unsafe_breaches if significance[name]["is_significant"]
        ]
        if significant_breaches:
            return ("UNSAFE", "")
        names = ", ".join(name for name, _ in unsafe_breaches)
        return (
            "REVIEW_REQUIRED",
            f"Metrics {names} exceed UNSAFE threshold but are not yet statistically significant "
            f"(p >= 0.05). Collect more pairs before acting.",
        )

    if (
        cr < SAFE_THRESHOLDS["contradiction_rate"]
        and fr < SAFE_THRESHOLDS["format_regression_rate"]
        and rm < SAFE_THRESHOLDS["refusal_mismatch_rate"]
        and jr < SAFE_THRESHOLDS["judge_regression_rate"]
        and f1 > SAFE_THRESHOLDS["avg_bertscore_f1_min"]
    ):
        if n_judge > 0 and n_judge < MIN_JUDGED_FOR_VERDICT:
            return (
                "REVIEW_REQUIRED",
                f"All rates within SAFE thresholds but only {n_judge} pairs judged "
                f"(minimum {MIN_JUDGED_FOR_VERDICT}). Judge regression rate may not be reliable.",
            )
        return ("SAFE", "")

    return ("REVIEW_REQUIRED", "")
