from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import DivergenceSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash


@api_view(["GET"])
def divergence(request: Request) -> Response:
    """GET /divergence?candidate_hash=<hash>&threshold=<float>

    Returns pairs where BERTScore F1 is below the threshold — the human review list.
    Default threshold: 0.85.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    try:
        threshold = float(request.query_params.get("threshold", "0.85"))
    except ValueError:
        return Response({"error": "threshold must be a float"}, status=status.HTTP_400_BAD_REQUEST)

    from prompt_shadow.store.models import ComparisonScore, ShadowPair

    pair_ids_with_low_f1 = (
        ComparisonScore.objects
        .filter(
            scorer_name="bertscore",
            pair__candidate_prompt_hash=candidate_hash,
            score__lt=threshold,
        )
        .values_list("pair_id", flat=True)
    )

    pairs = ShadowPair.objects.filter(id__in=pair_ids_with_low_f1).order_by("created_at")
    scores_map = {
        cs.pair_id: cs
        for cs in ComparisonScore.objects.filter(
            pair_id__in=pair_ids_with_low_f1, scorer_name__in=["bertscore", "structural"]
        )
    }

    result_pairs = []
    seen_pairs: dict = {}
    for pair in pairs:
        bs = ComparisonScore.objects.filter(pair_id=pair.id, scorer_name="bertscore").first()
        st = ComparisonScore.objects.filter(pair_id=pair.id, scorer_name="structural").first()
        result_pairs.append({
            "pair_id": str(pair.id),
            "bertscore_f1": float(bs.score) if bs and bs.score else 0.0,
            "production_content": (pair.production_response or {}).get("content", ""),
            "candidate_content": (pair.shadow_response or {}).get("content", ""),
            "flags": (st.metadata.get("flags") or []) if st else [],
            "created_at": pair.created_at,
        })

    payload = {
        "candidate_prompt_hash": candidate_hash,
        "threshold": threshold,
        "count": len(result_pairs),
        "pairs": result_pairs,
    }
    return Response(DivergenceSerializer(payload).data)
