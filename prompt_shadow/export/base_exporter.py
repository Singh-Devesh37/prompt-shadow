from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ExportResult:
    pushed_count: int
    failed_count: int
    export_url: str | None


class BaseExporter(ABC):
    """Fetch shadow pairs from the DB, format them, and push to an external platform."""

    def fetch_rows(self, candidate_hash: str, limit: int) -> list[dict]:
        """Query ShadowPair + ComparisonScore and return platform-agnostic rows."""
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        pairs = list(
            ShadowPair.objects.filter(candidate_prompt_hash=candidate_hash)
            .order_by("-created_at")[:limit]
        )
        if not pairs:
            return []

        pair_ids = [p.id for p in pairs]
        scores_qs = ComparisonScore.objects.filter(pair_id__in=pair_ids)

        scores_by_pair: dict = {}
        for score in scores_qs:
            scores_by_pair.setdefault(score.pair_id, []).append(score)

        return [self.format_row(pair, scores_by_pair.get(pair.id, [])) for pair in pairs]

    @abstractmethod
    def format_row(self, pair, scores: list) -> dict:
        """Convert one ShadowPair + its ComparisonScores into a platform row."""

    @abstractmethod
    def push(self, rows: list[dict], dataset_id: str) -> ExportResult:
        """Upload rows to the platform. Must not raise — return failed_count on error."""

    def run(self, candidate_hash: str, dataset_id: str, limit: int) -> ExportResult:
        rows = self.fetch_rows(candidate_hash, limit)
        if not rows:
            return ExportResult(pushed_count=0, failed_count=0, export_url=None)
        return self.push(rows, dataset_id)
