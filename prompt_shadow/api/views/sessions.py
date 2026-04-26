from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import ShadowPairSerializer


@api_view(["GET"])
def session_pairs(request: Request, session_id: str) -> Response:
    """GET /sessions/<session_id>/pairs

    All pairs for a multi-turn session, ordered by turn_index ascending.
    Also surfaces incremental-replay metadata when Phase 1.5 replay has run.
    """
    from prompt_shadow.store.models import ShadowPair

    canonical_pairs = (
        ShadowPair.objects
        .filter(session_id=session_id, is_replay=False)
        .prefetch_related("scores")
        .order_by("turn_index", "created_at")
    )

    if not canonical_pairs.exists():
        return Response(
            {"error": "No pairs found for this session_id"},
            status=status.HTTP_404_NOT_FOUND,
        )

    replay_pairs_qs = (
        ShadowPair.objects
        .filter(session_id=session_id, is_replay=True)
        .prefetch_related("scores")
        .order_by("turn_index", "created_at")
    )
    has_replay = replay_pairs_qs.exists()

    first_divergence_turn: int | None = None
    if has_replay:
        first_replay = replay_pairs_qs.order_by("turn_index").first()
        if first_replay and first_replay.turn_index is not None:
            first_divergence_turn = first_replay.replay_trigger_pair.turn_index if first_replay.replay_trigger_pair else first_replay.turn_index

    return Response({
        "session_id": session_id,
        "turn_count": canonical_pairs.count(),
        "pairs": ShadowPairSerializer(canonical_pairs, many=True).data,
        "has_replay": has_replay,
        "first_divergence_turn": first_divergence_turn,
        "replay_pairs": ShadowPairSerializer(replay_pairs_qs, many=True).data if has_replay else [],
    })
