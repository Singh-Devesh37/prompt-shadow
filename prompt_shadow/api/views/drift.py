from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.alerting.verdict import SAFE_THRESHOLDS, UNSAFE_THRESHOLDS
from prompt_shadow.api.serializers import DriftSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash

_WINDOW_UNITS = {"h": "hours", "d": "days", "m": "minutes"}


def _count_jsonb_flag(scores_qs, scorer_name: str, array_field: str, flag: str) -> int:
    from django.db import connection

    qs = scores_qs.filter(scorer_name=scorer_name)
    if connection.vendor == "postgresql":
        return qs.filter(**{f"metadata__{array_field}__contains": [flag]}).count()
    return sum(1 for m in qs.values_list("metadata", flat=True) if flag in (m.get(array_field) or []))


def _count_jsonb_bool(scores_qs, scorer_name: str, key: str) -> int:
    from django.db import connection

    qs = scores_qs.filter(scorer_name=scorer_name)
    if connection.vendor == "postgresql":
        return qs.filter(**{f"metadata__{key}": True}).count()
    return sum(1 for m in qs.values_list("metadata", flat=True) if m.get(key))
_MIN_BUCKETS = 2
_MAX_BUCKETS = 100
_MIN_PAIRS_PER_BUCKET_FOR_VERDICT = 5


def _parse_window(window_str: str) -> timedelta:
    for suffix, unit in _WINDOW_UNITS.items():
        if window_str.endswith(suffix):
            try:
                value = int(window_str[:-1])
            except ValueError:
                raise ValueError(f"invalid window: {window_str!r}")
            if value <= 0:
                raise ValueError(f"window must be positive: {window_str!r}")
            return timedelta(**{unit: value})
    raise ValueError(f"window must end with h/d/m: {window_str!r}")


def _bucket_verdict(contradiction_rate, format_regression_rate, avg_f1, pair_count):
    """Simplified per-bucket verdict — no significance testing (low N expected)."""
    if pair_count < _MIN_PAIRS_PER_BUCKET_FOR_VERDICT:
        return "INSUFFICIENT_DATA"
    if (
        contradiction_rate > UNSAFE_THRESHOLDS["contradiction_rate"]
        or format_regression_rate > UNSAFE_THRESHOLDS["format_regression_rate"]
    ):
        return "UNSAFE"
    if (
        contradiction_rate < SAFE_THRESHOLDS["contradiction_rate"]
        and format_regression_rate < SAFE_THRESHOLDS["format_regression_rate"]
        and avg_f1 > SAFE_THRESHOLDS["avg_bertscore_f1_min"]
    ):
        return "SAFE"
    return "REVIEW_REQUIRED"


def _linear_trend(values: list[float]) -> str:
    """Return 'degrading' / 'improving' / 'stable' from a sequence of F1 values.

    Uses OLS slope. Threshold of 0.005 per bucket to distinguish noise from drift.
    """
    non_null = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(non_null) < 2:
        return "stable"

    n = len(non_null)
    xs = [i for i, _ in non_null]
    ys = [v for _, v in non_null]
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    den = sum((x - x_mean) ** 2 for x in xs)
    if den == 0:
        return "stable"
    slope = num / den
    if slope < -0.005:
        return "degrading"
    if slope > 0.005:
        return "improving"
    return "stable"


@api_view(["GET"])
def drift(request: Request) -> Response:
    """GET /drift?candidate_hash=<hash>&window=24h&buckets=12

    Returns time-bucketed metrics over the requested window so callers can
    detect metric drift that cumulative averages would hide.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    window_str = request.query_params.get("window", "24h").strip()
    try:
        window = _parse_window(window_str)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

    try:
        n_buckets = int(request.query_params.get("buckets", 12))
    except (TypeError, ValueError):
        return Response({"error": "buckets must be an integer"}, status=status.HTTP_400_BAD_REQUEST)
    n_buckets = max(_MIN_BUCKETS, min(_MAX_BUCKETS, n_buckets))

    data = _compute_drift(candidate_hash, window, n_buckets)
    return Response(DriftSerializer(data).data)


def _compute_drift(candidate_hash: str, window: timedelta, n_buckets: int) -> dict:
    from django.db.models import Avg

    now = datetime.now(tz=timezone.utc)
    window_start = now - window
    bucket_duration = window / n_buckets

    bucket_data = [
        _aggregate_bucket_db(
            candidate_hash=candidate_hash,
            b_start=window_start + bucket_duration * i,
            b_end=window_start + bucket_duration * (i + 1),
        )
        for i in range(n_buckets)
    ]

    f1_values = [b["avg_bertscore_f1"] for b in bucket_data]
    trend = _linear_trend(f1_values)

    return {
        "candidate_prompt_hash": candidate_hash,
        "window": str(window),
        "buckets": n_buckets,
        "trend": trend,
        "data": bucket_data,
    }


def _aggregate_bucket_db(
    candidate_hash: str,
    b_start: datetime,
    b_end: datetime,
) -> dict:
    """Compute per-bucket aggregates entirely in the database.

    Uses per-bucket range-filtered subqueries rather than loading all pairs and
    scores into Python. Data transfer is O(1) per bucket regardless of pair count.
    """
    from django.db.models import Avg
    from prompt_shadow.store.models import ComparisonScore, ShadowPair

    bucket_pairs = ShadowPair.objects.filter(
        candidate_prompt_hash=candidate_hash,
        created_at__gte=b_start,
        created_at__lt=b_end,
    )
    pair_count = bucket_pairs.count()

    if pair_count == 0:
        return {
            "bucket_start": b_start.isoformat(),
            "bucket_end": b_end.isoformat(),
            "pair_count": 0,
            "avg_bertscore_f1": None,
            "contradiction_rate": 0.0,
            "format_regression_rate": 0.0,
            "verdict": "INSUFFICIENT_DATA",
        }

    bucket_scores = ComparisonScore.objects.filter(pair__in=bucket_pairs)

    avg_f1_raw = bucket_scores.filter(scorer_name="bertscore").aggregate(avg=Avg("score"))["avg"]
    avg_f1 = round(float(avg_f1_raw), 4) if avg_f1_raw is not None else None

    contradictions = _count_jsonb_bool(bucket_scores, "nli_contradiction", "has_contradiction")
    format_regressions = _count_jsonb_flag(bucket_scores, "structural", "flags", "format_break")

    contradiction_rate = round(contradictions / pair_count, 4)
    format_regression_rate = round(format_regressions / pair_count, 4)

    verdict = _bucket_verdict(
        contradiction_rate,
        format_regression_rate,
        avg_f1 if avg_f1 is not None else 0.0,
        pair_count,
    )

    return {
        "bucket_start": b_start.isoformat(),
        "bucket_end": b_end.isoformat(),
        "pair_count": pair_count,
        "avg_bertscore_f1": avg_f1,
        "contradiction_rate": contradiction_rate,
        "format_regression_rate": format_regression_rate,
        "verdict": verdict,
    }
