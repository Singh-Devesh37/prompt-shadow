from __future__ import annotations

import asyncio
import logging
import threading

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "lytang/MiniCheck-Flan-T5-Large"
_SUPPORT_RATE_THRESHOLD = 0.70  # below this → route to Tier 3

# Singleton model — loaded once per model name, shared across threads.
_model_cache: dict[str, object] = {}
_model_lock = threading.Lock()


class MiniCheckScorer(BaseScorer):
    """Bidirectional factual consistency via MiniCheck-Flan-T5-Large.

    Forward check: candidate claims vs production document (catches hallucinations).
    Backward check: production claims vs candidate document (catches missing content).

    Model: 770M parameters, ~1.5 GB. Run in thread-pool executor.
    """

    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self._model = model

    @property
    def name(self) -> str:
        return "minicheck"

    @property
    def tier(self) -> ScorerTier:
        return ScorerTier.TIER_2

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._compute, pair)

    def _compute(self, pair: ShadowPairDTO) -> ScorerResult:
        try:
            scorer = _load_model(self._model)
            prod_sents = _split_sentences(pair.production_content)
            cand_sents = _split_sentences(pair.candidate_content)

            if not prod_sents or not cand_sents:
                return _clean_result()

            forward_results = _check_claims(scorer, pair.production_content, cand_sents)
            backward_results = _check_claims(scorer, pair.candidate_content, prod_sents)

            fwd_supported = sum(1 for _, p in forward_results if p >= 0.5)
            bwd_supported = sum(1 for _, p in backward_results if p >= 0.5)

            fwd_rate = fwd_supported / len(cand_sents) if cand_sents else 1.0
            bwd_rate = bwd_supported / len(prod_sents) if prod_sents else 1.0

            unsupported = [
                {"claim": c, "confidence": 1 - p}
                for c, p in forward_results if p < 0.5
            ]
            missing = [
                {"claim": c, "confidence": 1 - p}
                for c, p in backward_results if p < 0.5
            ]

        except Exception as exc:
            logger.warning("minicheck failed pair_id=%s: %s", pair.pair_id, exc)
            return _error_result()

        flags: list[str] = []
        if fwd_rate < _SUPPORT_RATE_THRESHOLD:
            flags.append(f"hallucination_risk(fwd_support={fwd_rate:.2f})")
        if bwd_rate < _SUPPORT_RATE_THRESHOLD:
            flags.append(f"missing_content(bwd_support={bwd_rate:.2f})")

        route = fwd_rate < _SUPPORT_RATE_THRESHOLD or bwd_rate < _SUPPORT_RATE_THRESHOLD

        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=min(fwd_rate, bwd_rate),
            flags=flags,
            metadata={
                "forward_support_rate": fwd_rate,
                "backward_support_rate": bwd_rate,
                "unsupported_claims": unsupported[:5],
                "missing_claims": missing[:5],
                "total_candidate_claims": len(cand_sents),
                "total_production_claims": len(prod_sents),
            },
            route_to_next_tier=route,
            route_reason="factual_inconsistency" if route else None,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_model(model_name: str):
    if model_name in _model_cache:  # fast path — no lock after first load
        return _model_cache[model_name]
    with _model_lock:
        if model_name in _model_cache:  # double-check: another thread may have loaded
            return _model_cache[model_name]

        logger.info("loading MiniCheck model %s (first call)", model_name)
        # Try the official minicheck package first
        try:
            from minicheck.minicheck import MiniCheck  # type: ignore
            scorer = MiniCheck(model_name="flan-t5-large", enable_cache=False)
            _model_cache[model_name] = scorer
            return scorer
        except ImportError:
            pass

        # Fall back to a thin HuggingFace wrapper
        scorer = _HFMiniCheckWrapper(model_name)
        _model_cache[model_name] = scorer
    return _model_cache[model_name]


def _check_claims(scorer, document: str, claims: list[str]) -> list[tuple[str, float]]:
    """Returns list of (claim, support_probability)."""
    try:
        # Official MiniCheck API
        _, probs, _, _ = scorer.score(docs=[document] * len(claims), claims=claims)
        return list(zip(claims, probs))
    except AttributeError:
        # HF wrapper API
        return scorer.check(document, claims)


def _split_sentences(text: str) -> list[str]:
    try:
        import nltk
        try:
            sents = nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            sents = nltk.sent_tokenize(text)
        return [s.strip() for s in sents if len(s.split()) > 3]
    except Exception:
        return [s.strip() for s in text.split(".") if len(s.split()) > 3]


class _HFMiniCheckWrapper:
    """Minimal HuggingFace fallback when the minicheck package is not installed."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        import torch

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = T5ForConditionalGeneration.from_pretrained(model_name)
        self._model.eval()

        yes_ids = self._tokenizer.encode("Yes", add_special_tokens=False)
        no_ids = self._tokenizer.encode("No", add_special_tokens=False)
        self._yes_id = yes_ids[0]
        self._no_id = no_ids[0]

    def check(self, document: str, claims: list[str]) -> list[tuple[str, float]]:
        import torch

        results: list[tuple[str, float]] = []
        for claim in claims:
            prompt = (
                f"Is the claim supported by the document?\n"
                f"Document: {document[:1000]}\n"
                f"Claim: {claim}"
            )
            inputs = self._tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=2048
            )
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    output_scores=True,
                    return_dict_in_generate=True,
                    max_new_tokens=3,
                )
            logits = out.scores[0][0]
            yn_logits = logits[[self._yes_id, self._no_id]]
            probs = torch.softmax(yn_logits, dim=-1)
            yes_prob = float(probs[0])
            results.append((claim, yes_prob))
        return results


def _clean_result() -> ScorerResult:
    return ScorerResult(
        scorer_name="minicheck",
        tier=ScorerTier.TIER_2,
        score=1.0,
        flags=[],
        metadata={"forward_support_rate": 1.0, "backward_support_rate": 1.0},
        route_to_next_tier=False,
    )


def _error_result() -> ScorerResult:
    return ScorerResult(
        scorer_name="minicheck",
        tier=ScorerTier.TIER_2,
        score=0.0,
        flags=["computation_error"],
        metadata={"error": True},
        route_to_next_tier=True,
        route_reason="computation_error",
    )
