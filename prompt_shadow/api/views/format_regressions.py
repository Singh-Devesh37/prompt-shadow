from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import FormatRegressionSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash


@api_view(["GET"])
def format_regressions(request: Request) -> Response:
    """GET /format-regressions?candidate_hash=<hash>

    Pairs where the structural scorer detected a format break (JSON ↔ text,
    markdown table mismatch, etc.) — downstream parsers are likely affected.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    from prompt_shadow.store.models import ComparisonScore, ShadowPair

    flagged_pair_ids = []
    flagged_metadata: dict[str, list] = {}

    structural_scores = (
        ComparisonScore.objects
        .filter(scorer_name="structural", pair__candidate_prompt_hash=candidate_hash)
        .values("pair_id", "metadata")
    )
    for row in structural_scores:
        flags = row["metadata"].get("flags") or []
        if "format_break" in flags:
            pid = str(row["pair_id"])
            flagged_pair_ids.append(pid)
            flagged_metadata[pid] = flags

    pairs = ShadowPair.objects.filter(id__in=flagged_pair_ids).order_by("created_at")
    result_pairs = [
        {
            "pair_id": str(p.id),
            "production_content": (p.production_response or {}).get("content", ""),
            "candidate_content": (p.shadow_response or {}).get("content", ""),
            "flags": flagged_metadata.get(str(p.id), []),
            "created_at": p.created_at,
        }
        for p in pairs
    ]

    payload = {
        "candidate_prompt_hash": candidate_hash,
        "count": len(result_pairs),
        "pairs": result_pairs,
    }
    return Response(FormatRegressionSerializer(payload).data)
