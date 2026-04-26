from __future__ import annotations

import logging
import os

import httpx

from prompt_shadow.export.base_exporter import BaseExporter, ExportResult

logger = logging.getLogger(__name__)

_DEFAULT_ENDPOINT = "https://api.smith.langchain.com"
_TIMEOUT = 30.0


def _extract_content(response: dict | None) -> str:
    return (response or {}).get("content", "")


class LangSmithExporter(BaseExporter):
    """Exports shadow pairs to a LangSmith Dataset via REST API.

    Requires LANGCHAIN_API_KEY env var. Endpoint defaults to
    https://api.smith.langchain.com but can be overridden via
    LANGCHAIN_ENDPOINT env var (for self-hosted instances).
    """

    def __init__(self, api_key: str | None = None, endpoint: str | None = None):
        self.api_key = api_key or os.environ.get("LANGCHAIN_API_KEY", "")
        self.endpoint = (
            endpoint or os.environ.get("LANGCHAIN_ENDPOINT", _DEFAULT_ENDPOINT)
        ).rstrip("/")

    def format_row(self, pair, scores: list) -> dict:
        scorer_metadata = {
            s.scorer_name: {
                "score": float(s.score) if s.score is not None else None,
                "metadata": s.metadata,
            }
            for s in scores
        }
        return {
            "input": {"messages": (pair.request_payload or {}).get("messages", [])},
            "output": {"response": _extract_content(pair.shadow_response)},
            "expected_output": {"response": _extract_content(pair.production_response)},
            "metadata": {
                "pair_id": str(pair.id),
                "candidate_prompt_hash": pair.candidate_prompt_hash,
                "session_id": pair.session_id,
                "scorers": scorer_metadata,
            },
        }

    def push(self, rows: list[dict], dataset_id: str) -> ExportResult:
        url = f"{self.endpoint}/api/v1/examples/bulk"
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        examples = [{**row, "dataset_id": dataset_id} for row in rows]
        try:
            resp = httpx.post(url, json=examples, headers=headers, timeout=_TIMEOUT)
            resp.raise_for_status()
            return ExportResult(
                pushed_count=len(rows),
                failed_count=0,
                export_url=f"{self.endpoint}/datasets/{dataset_id}",
            )
        except Exception as exc:
            logger.warning("langsmith export failed dataset_id=%s: %s", dataset_id, exc)
            return ExportResult(pushed_count=0, failed_count=len(rows), export_url=None)
