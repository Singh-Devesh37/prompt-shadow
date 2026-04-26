from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.alerting.verdict import SAFE_THRESHOLDS, UNSAFE_THRESHOLDS, compute_verdict_for_hash
from prompt_shadow.api.serializers import RegressionSummarySerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash


def _metric_status(rate: float, safe_threshold: float, unsafe_threshold: float) -> str:
    if rate <= safe_threshold:
        return "safe"
    if rate > unsafe_threshold:
        return "unsafe"
    return "review"


@api_view(["GET"])
def regression_summary(request: Request) -> Response:
    """GET /regression-summary?candidate_hash=<hash>

    Returns a breakdown of which metrics are failing and concrete example pairs
    for each failing metric — the actionable list for a developer deciding what
    to fix in their candidate prompt.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    verdict_data = compute_verdict_for_hash(candidate_hash)
    if verdict_data is None:
        return Response(
            {"error": "No pairs found for this candidate_hash"},
            status=status.HTTP_404_NOT_FOUND,
        )

    metrics = verdict_data["metrics"]

    rate_metrics = [
        ("contradiction_rate",    metrics["contradiction_rate"],    SAFE_THRESHOLDS["contradiction_rate"],    UNSAFE_THRESHOLDS["contradiction_rate"]),
        ("format_regression_rate", metrics["format_regression_rate"], SAFE_THRESHOLDS["format_regression_rate"], UNSAFE_THRESHOLDS["format_regression_rate"]),
        ("refusal_mismatch_rate", metrics["refusal_mismatch_rate"],  SAFE_THRESHOLDS["refusal_mismatch_rate"],  UNSAFE_THRESHOLDS["refusal_mismatch_rate"]),
        ("judge_regression_rate", metrics["judge_regression_rate"],  SAFE_THRESHOLDS["judge_regression_rate"],  UNSAFE_THRESHOLDS["judge_regression_rate"]),
    ]

    failing_metrics = []
    for name, rate, safe_t, unsafe_t in rate_metrics:
        st = _metric_status(rate, safe_t, unsafe_t)
        if st != "safe":
            failing_metrics.append({
                "metric": name,
                "rate": rate,
                "threshold_safe": safe_t,
                "threshold_unsafe": unsafe_t,
                "status": st,
            })

    # Collect up to 3 example pairs per failing metric (total cap 10 examples).
    examples = _collect_examples(candidate_hash, failing_metrics)

    payload = {
        "candidate_prompt_hash": candidate_hash,
        "verdict": verdict_data["verdict"],
        "failing_metrics": failing_metrics,
        "examples": examples,
    }
    return Response(RegressionSummarySerializer(payload).data)


def _collect_examples(candidate_hash: str, failing_metrics: list[dict]) -> list[dict]:
    from prompt_shadow.store.models import ComparisonScore, ShadowPair

    examples: list[dict] = []
    seen_pairs: set = set()
    max_examples = 10
    per_metric_cap = 3

    metric_to_scorer = {
        "contradiction_rate": ("nli_contradiction", lambda m: m.get("has_contradiction")),
        "format_regression_rate": ("structural", lambda m: "format_break" in (m.get("flags") or [])),
        "refusal_mismatch_rate": ("structural", lambda m: "refusal_mismatch" in (m.get("flags") or [])),
        "judge_regression_rate": ("llm_judge", lambda m: m.get("regression_detected")),
    }

    for failing in failing_metrics:
        metric_name = failing["metric"]
        if metric_name not in metric_to_scorer:
            continue
        scorer_name, predicate = metric_to_scorer[metric_name]

        count = 0
        scores = (
            ComparisonScore.objects
            .filter(scorer_name=scorer_name, pair__candidate_prompt_hash=candidate_hash)
            .select_related("pair")
            .order_by("-pair__created_at")
        )
        for score in scores:
            if len(examples) >= max_examples:
                break
            if count >= per_metric_cap:
                break
            if score.pair_id in seen_pairs:
                continue
            if not predicate(score.metadata or {}):
                continue

            seen_pairs.add(score.pair_id)
            count += 1
            pair = score.pair
            detail = ""
            if scorer_name == "nli_contradiction":
                detail = score.metadata.get("sentence", "")
            elif scorer_name == "structural":
                detail = ", ".join(score.metadata.get("flags") or [])
            elif scorer_name == "llm_judge":
                detail = score.metadata.get("reason", "")

            examples.append({
                "pair_id": str(pair.id),
                "metric": metric_name,
                "production_content": (pair.production_response or {}).get("content", ""),
                "candidate_content": (pair.shadow_response or {}).get("content", ""),
                "detail": detail,
                "created_at": pair.created_at,
            })

    return examples
