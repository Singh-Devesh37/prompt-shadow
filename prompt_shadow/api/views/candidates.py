from __future__ import annotations

from django.utils import timezone
from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import CandidateConfigSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash


def _get_or_create_config(candidate_hash: str):
    from prompt_shadow.store.models import CandidateConfig

    config, _ = CandidateConfig.objects.get_or_create(
        candidate_prompt_hash=candidate_hash,
        defaults={"is_paused": False},
    )
    return config


@api_view(["GET"])
def candidate_status(request: Request, candidate_hash: str) -> Response:
    """GET /candidates/<hash>/status

    Returns pause state for the candidate. If no config row exists the candidate
    is active (never explicitly paused).
    """
    resolved_hash, alias_err = resolve_candidate_hash(candidate_hash)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    from prompt_shadow.store.models import CandidateConfig

    try:
        config = CandidateConfig.objects.get(candidate_prompt_hash=resolved_hash)
    except CandidateConfig.DoesNotExist:
        payload = {
            "candidate_prompt_hash": resolved_hash,
            "is_paused": False,
            "paused_at": None,
            "pause_reason": "",
            "updated_at": timezone.now(),
        }
        return Response(CandidateConfigSerializer(payload).data)

    payload = {
        "candidate_prompt_hash": config.candidate_prompt_hash,
        "is_paused": config.is_paused,
        "paused_at": config.paused_at,
        "pause_reason": config.pause_reason,
        "updated_at": config.updated_at,
    }
    return Response(CandidateConfigSerializer(payload).data)


@api_view(["POST"])
def candidate_pause(request: Request, candidate_hash: str) -> Response:
    """POST /candidates/<hash>/pause

    Body (optional JSON): {"reason": "..."}
    Idempotent — pausing an already-paused candidate is a no-op.
    """
    resolved_hash, alias_err = resolve_candidate_hash(candidate_hash)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    reason = ""
    if request.data:
        reason = request.data.get("reason", "") or ""

    config = _get_or_create_config(resolved_hash)
    if not config.is_paused:
        config.is_paused = True
        config.paused_at = timezone.now()
        config.pause_reason = reason
        config.save()

    payload = {
        "candidate_prompt_hash": config.candidate_prompt_hash,
        "is_paused": config.is_paused,
        "paused_at": config.paused_at,
        "pause_reason": config.pause_reason,
        "updated_at": config.updated_at,
    }
    return Response(CandidateConfigSerializer(payload).data)


@api_view(["POST"])
def candidate_resume(request: Request, candidate_hash: str) -> Response:
    """POST /candidates/<hash>/resume

    Idempotent — resuming an active candidate is a no-op.
    """
    resolved_hash, alias_err = resolve_candidate_hash(candidate_hash)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    config = _get_or_create_config(resolved_hash)
    if config.is_paused:
        config.is_paused = False
        config.paused_at = None
        config.pause_reason = ""
        config.save()

    payload = {
        "candidate_prompt_hash": config.candidate_prompt_hash,
        "is_paused": config.is_paused,
        "paused_at": config.paused_at,
        "pause_reason": config.pause_reason,
        "updated_at": config.updated_at,
    }
    return Response(CandidateConfigSerializer(payload).data)
