from __future__ import annotations

import logging
from typing import Any

from django.db import transaction

from prompt_shadow.comparison.base_scorer import ScorerResult, ShadowPairDTO

logger = logging.getLogger(__name__)


def get_pair_dto(pair_id: str) -> ShadowPairDTO:
    from prompt_shadow.store.models import ShadowPair
    pair = ShadowPair.objects.get(id=pair_id)
    return _to_dto(pair)


def get_unscored_pairs(
    candidate_prompt_hash: str,
    limit: int = 100,
) -> list[ShadowPairDTO]:
    """Atomically claim a batch of unscored pairs for this worker.

    Uses SELECT FOR UPDATE SKIP LOCKED inside a transaction so concurrent scoring
    workers never pick up the same pairs. Claimed pairs are immediately transitioned
    to 'claimed' status, preventing duplicate scoring work.

    Call mark_scored() after write_scores() to transition claimed → scored.
    """
    from prompt_shadow.store.models import ShadowPair

    with transaction.atomic():
        pairs = list(
            ShadowPair.objects.filter(
                candidate_prompt_hash=candidate_prompt_hash,
                shadow_response__isnull=False,
                scoring_status=ShadowPair.SCORING_PENDING,
            )
            .select_for_update(skip_locked=True)
            .order_by("created_at")[:limit]
        )
        ids = [p.id for p in pairs]
        if ids:
            ShadowPair.objects.filter(id__in=ids).update(
                scoring_status=ShadowPair.SCORING_CLAIMED
            )

    return [_to_dto(p) for p in pairs]


def mark_scored(pair_ids: list) -> None:
    """Transition claimed pairs to scored after scores have been written."""
    from prompt_shadow.store.models import ShadowPair

    if pair_ids:
        ShadowPair.objects.filter(id__in=pair_ids).update(
            scoring_status=ShadowPair.SCORING_SCORED
        )


def write_scores(pair_id: str, results: list[ScorerResult]) -> None:
    """Bulk-write scorer results to ComparisonScore. Skips on ORM error."""
    from prompt_shadow.store.models import ComparisonScore

    rows = [
        ComparisonScore(
            pair_id=pair_id,
            scorer_name=r.scorer_name,
            score=round(r.score, 6) if r.score is not None else None,
            tier=r.tier.value,
            metadata={
                "flags": r.flags,
                "route_to_next_tier": r.route_to_next_tier,
                "route_reason": r.route_reason,
                **r.metadata,
            },
        )
        for r in results
    ]
    try:
        ComparisonScore.objects.bulk_create(rows, ignore_conflicts=True)
    except Exception as exc:
        logger.warning("write_scores failed pair_id=%s: %s", pair_id, exc)


# ---------------------------------------------------------------------------
# ORM → DTO
# ---------------------------------------------------------------------------

def _to_dto(pair: Any) -> ShadowPairDTO:
    prod_resp: dict = pair.production_response or {}
    shadow_resp: dict = pair.shadow_response or {}
    messages: list[dict] = (pair.request_payload or {}).get("messages", [])
    user_query = _last_user_message(messages)

    return ShadowPairDTO(
        pair_id=str(pair.id),
        production_content=prod_resp.get("content", ""),
        candidate_content=shadow_resp.get("content", ""),
        user_query=user_query,
        model=(pair.request_payload or {}).get("model", ""),
        candidate_prompt_hash=pair.candidate_prompt_hash,
        production_prompt_tokens=pair.production_prompt_tokens,
        production_completion_tokens=pair.production_completion_tokens,
        shadow_prompt_tokens=pair.shadow_prompt_tokens,
        shadow_completion_tokens=pair.shadow_completion_tokens,
        session_id=pair.session_id,
        provider=prod_resp.get("provider", ""),
    )


def get_session_turns(session_id: str) -> list[Any]:
    """Return all non-replay ShadowPair ORM objects for a session, ordered by turn."""
    from prompt_shadow.store.models import ShadowPair

    return list(
        ShadowPair.objects.filter(session_id=session_id, is_replay=False)
        .order_by("turn_index", "created_at")
    )


def store_replay_pair(
    *,
    session_id: str,
    turn_index: int,
    trigger_pair_id: str,
    candidate_prompt_hash: str,
    production_prompt_hash: str,
    request_payload: dict,
    production_response: dict,
    shadow_response: dict,
    shadow_latency_ms: int,
    shadow_prompt_tokens: int | None,
    shadow_completion_tokens: int | None,
) -> Any:
    """Persist a replay-generated shadow pair."""
    from prompt_shadow.store.models import ShadowPair

    return ShadowPair.objects.create(
        session_id=session_id,
        turn_index=turn_index,
        is_replay=True,
        replay_trigger_pair_id=trigger_pair_id,
        candidate_prompt_hash=candidate_prompt_hash,
        production_prompt_hash=production_prompt_hash,
        request_payload=request_payload,
        production_response=production_response,
        shadow_response=shadow_response,
        shadow_latency_ms=shadow_latency_ms,
        shadow_prompt_tokens=shadow_prompt_tokens,
        shadow_completion_tokens=shadow_completion_tokens,
    )


def _last_user_message(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""
