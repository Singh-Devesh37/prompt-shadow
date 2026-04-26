from __future__ import annotations

import logging
import os

import httpx

from prompt_shadow.export.base_exporter import BaseExporter, ExportResult

logger = logging.getLogger(__name__)

_API_BASE = "https://api.braintrustdata.com"
_DASHBOARD_BASE = "https://www.braintrustdata.com/app/datasets"
_TIMEOUT = 30.0


def _extract_user_query(request_payload: dict) -> str:
    for msg in reversed(request_payload.get("messages") or []):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def _extract_content(response: dict | None) -> str:
    return (response or {}).get("content", "")


class BraintrustExporter(BaseExporter):
    """Exports shadow pairs to a Braintrust Dataset via REST API.

    Requires BRAINTRUST_API_KEY env var (or pass api_key directly).
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("BRAINTRUST_API_KEY", "")

    def format_row(self, pair, scores: list) -> dict:
        scorer_scores = {
            s.scorer_name: float(s.score) if s.score is not None else None
            for s in scores
        }
        return {
            "input": {"user_query": _extract_user_query(pair.request_payload)},
            "expected": _extract_content(pair.production_response),
            "output": _extract_content(pair.shadow_response),
            "scores": scorer_scores,
            "metadata": {
                "pair_id": str(pair.id),
                "candidate_prompt_hash": pair.candidate_prompt_hash,
                "session_id": pair.session_id,
                "created_at": pair.created_at.isoformat() if pair.created_at else None,
            },
        }

    def push(self, rows: list[dict], dataset_id: str) -> ExportResult:
        url = f"{_API_BASE}/v1/dataset/{dataset_id}/insert"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = httpx.post(url, json={"events": rows}, headers=headers, timeout=_TIMEOUT)
            resp.raise_for_status()
            return ExportResult(
                pushed_count=len(rows),
                failed_count=0,
                export_url=f"{_DASHBOARD_BASE}/{dataset_id}",
            )
        except Exception as exc:
            logger.warning("braintrust export failed dataset_id=%s: %s", dataset_id, exc)
            return ExportResult(pushed_count=0, failed_count=len(rows), export_url=None)
