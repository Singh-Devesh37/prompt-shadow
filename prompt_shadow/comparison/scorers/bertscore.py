from __future__ import annotations

import asyncio
import logging
import threading

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "microsoft/deberta-large-mnli"

# F1 thresholds from the design doc
_F1_TIER2_THRESHOLD = 0.85
_RECALL_TIER2_THRESHOLD = 0.80

# Singleton scorer — loaded once per model name, shared across all threads.
_scorer_cache: dict[str, object] = {}
_scorer_lock = threading.Lock()


class BERTScoreScorer(BaseScorer):
    """Semantic similarity via BERTScore using DeBERTa-large.

    Model is loaded lazily on the first call (~800 MB, loaded once and cached).
    CPU inference: ~200-500 ms per pair. Run in a thread-pool executor so the
    async event loop is not blocked.
    """

    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self._model = model

    @property
    def name(self) -> str:
        return "bertscore"

    @property
    def tier(self) -> ScorerTier:
        return ScorerTier.TIER_1

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._compute, pair)

    def _compute(self, pair: ShadowPairDTO) -> ScorerResult:
        try:
            scorer = _get_scorer(self._model)
            P, R, F1 = scorer.score(
                cands=[pair.candidate_content],
                refs=[pair.production_content],
                verbose=False,
            )
            precision = float(P[0])
            recall = float(R[0])
            f1 = float(F1[0])
        except Exception as exc:
            logger.warning("bertscore computation failed pair_id=%s: %s", pair.pair_id, exc)
            return _error_result()

        flags: list[str] = []
        if f1 < _F1_TIER2_THRESHOLD:
            flags.append(f"semantic_drift(f1={f1:.3f})")
        if recall < _RECALL_TIER2_THRESHOLD:
            flags.append(f"missing_content(recall={recall:.3f})")

        route = f1 < _F1_TIER2_THRESHOLD or recall < _RECALL_TIER2_THRESHOLD

        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=f1,
            flags=flags,
            metadata={
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "model": self._model,
                "f1_threshold": _F1_TIER2_THRESHOLD,
            },
            route_to_next_tier=route,
            route_reason="semantic_drift" if route else None,
        )


def _get_scorer(model: str) -> object:
    """Return a cached BERTScorer — load once, share across all threads."""
    if model in _scorer_cache:  # fast path — no lock after first load
        return _scorer_cache[model]
    with _scorer_lock:
        if model in _scorer_cache:  # double-check: another thread may have loaded
            return _scorer_cache[model]
        from bert_score import BERTScorer
        logger.info("loading BERTScore model %s (first call)", model)
        s = BERTScorer(model_type=model, rescale_with_baseline=True)
        _scorer_cache[model] = s
    return _scorer_cache[model]


def _error_result() -> ScorerResult:
    return ScorerResult(
        scorer_name="bertscore",
        tier=ScorerTier.TIER_1,
        score=0.0,
        flags=["computation_error"],
        metadata={"error": True},
        route_to_next_tier=True,
        route_reason="computation_error",
    )
