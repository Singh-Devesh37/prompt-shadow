from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import CostProjectionSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash

_ASSUMED_MONTHLY_CALLS = 10_000


@api_view(["GET"])
def cost_projection(request: Request) -> Response:
    """GET /cost-projection?candidate_hash=<hash>

    Projects monthly cost delta based on observed per-call cost deltas.
    Uses a default of 10,000 calls/month unless overridden via ?monthly_calls=N.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    try:
        monthly_calls = int(request.query_params.get("monthly_calls", _ASSUMED_MONTHLY_CALLS))
    except ValueError:
        return Response({"error": "monthly_calls must be an integer"}, status=status.HTTP_400_BAD_REQUEST)

    from prompt_shadow.store.models import ComparisonScore

    cost_scores = list(
        ComparisonScore.objects
        .filter(scorer_name="cost_delta", pair__candidate_prompt_hash=candidate_hash)
        .values_list("metadata", flat=True)
    )

    if not cost_scores:
        return Response({"error": "No cost scores found for this candidate_hash"}, status=status.HTTP_404_NOT_FOUND)

    deltas_usd = [m.get("delta_usd", 0.0) for m in cost_scores]
    deltas_pct = [m.get("delta_pct", 0.0) for m in cost_scores]

    avg_delta_usd = sum(deltas_usd) / len(deltas_usd)
    avg_delta_pct = sum(deltas_pct) / len(deltas_pct)
    projected_monthly = avg_delta_usd * monthly_calls * 30  # daily calls × 30 days

    payload = {
        "candidate_prompt_hash": candidate_hash,
        "observed_pairs": len(cost_scores),
        "avg_delta_pct": round(avg_delta_pct, 2),
        "avg_delta_usd_per_call": round(avg_delta_usd, 8),
        "projected_monthly_delta_usd": round(projected_monthly, 2),
        "note": f"Projection assumes {monthly_calls:,} calls/day × 30 days",
    }
    return Response(CostProjectionSerializer(payload).data)
