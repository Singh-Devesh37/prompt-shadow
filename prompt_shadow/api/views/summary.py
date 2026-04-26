from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.alerting.verdict import compute_verdict_for_hash
from prompt_shadow.api.serializers import SummarySerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash


@api_view(["GET"])
def summary(request: Request) -> Response:
    """GET /summary?candidate_hash=<hash>

    Returns SAFE / REVIEW_REQUIRED / UNSAFE / INSUFFICIENT_DATA verdict with
    aggregate metrics and per-metric 95% Wilson confidence intervals.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    data = compute_verdict_for_hash(candidate_hash)
    if data is None:
        return Response(
            {"error": "No pairs found for this candidate_hash"},
            status=status.HTTP_404_NOT_FOUND,
        )

    return Response(SummarySerializer(data).data)
