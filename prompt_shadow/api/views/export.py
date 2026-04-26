from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import ExportResultSerializer
from prompt_shadow.store.alias_resolver import resolve_candidate_hash

_PLATFORMS = ("braintrust", "langsmith")
_MAX_LIMIT = 500
_MIN_LIMIT = 1


@api_view(["POST"])
def export_view(request: Request) -> Response:
    """POST /export

    Body:
        candidate_hash  — raw SHA-256 hash or registered alias
        platform        — "braintrust" or "langsmith"
        dataset_id      — target dataset ID on the platform
        limit           — max pairs to export (1–500, default 200)
    """
    candidate_hash_raw = (request.data.get("candidate_hash") or "").strip()
    platform = (request.data.get("platform") or "").strip().lower()
    dataset_id = (request.data.get("dataset_id") or "").strip()
    limit_raw = request.data.get("limit", 200)

    if not candidate_hash_raw:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)
    if platform not in _PLATFORMS:
        return Response(
            {"error": f"platform must be one of: {', '.join(_PLATFORMS)}"},
            status=status.HTTP_400_BAD_REQUEST,
        )
    if not dataset_id:
        return Response({"error": "dataset_id is required"}, status=status.HTTP_400_BAD_REQUEST)

    try:
        limit = int(limit_raw)
    except (TypeError, ValueError):
        return Response({"error": "limit must be an integer"}, status=status.HTTP_400_BAD_REQUEST)
    limit = max(_MIN_LIMIT, min(_MAX_LIMIT, limit))

    candidate_hash, alias_err = resolve_candidate_hash(candidate_hash_raw)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    exporter = _build_exporter(platform)
    result = exporter.run(candidate_hash, dataset_id, limit)
    return Response(ExportResultSerializer(result).data)


def _build_exporter(platform: str):
    if platform == "braintrust":
        from prompt_shadow.export.braintrust import BraintrustExporter
        return BraintrustExporter()
    from prompt_shadow.export.langsmith import LangSmithExporter
    return LangSmithExporter()
