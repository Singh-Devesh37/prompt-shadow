from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.pagination import LimitOffsetPagination
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import ShadowPairListSerializer, ShadowPairSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash


@api_view(["GET"])
def pairs_list(request: Request) -> Response:
    """GET /pairs?candidate_hash=<hash>

    Paginated list of shadow pairs for a candidate prompt hash.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    from prompt_shadow.store.models import ShadowPair

    qs = ShadowPair.objects.filter(candidate_prompt_hash=candidate_hash).order_by("-created_at")

    paginator = LimitOffsetPagination()
    paginator.default_limit = 50
    page = paginator.paginate_queryset(qs, request)
    serializer = ShadowPairListSerializer(page, many=True)
    return paginator.get_paginated_response(serializer.data)


@api_view(["GET"])
def pair_detail(request: Request, pair_id: str) -> Response:
    """GET /pairs/<pair_id>

    Full pair detail including all scorer results.
    """
    from prompt_shadow.store.models import ShadowPair

    try:
        pair = ShadowPair.objects.prefetch_related("scores").get(id=pair_id)
    except (ShadowPair.DoesNotExist, Exception):
        return Response({"error": "Pair not found"}, status=status.HTTP_404_NOT_FOUND)

    return Response(ShadowPairSerializer(pair).data)
