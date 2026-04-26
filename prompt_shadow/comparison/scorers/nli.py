from __future__ import annotations

import asyncio
import logging
import threading

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
_CONTRADICTION_TIER3_THRESHOLD = 0.80  # hard flag → Tier 3 direct
_MAX_SENTENCE_PAIRS = 200

# Singleton model + tokenizer — loaded once per model name, shared across threads.
_model_cache: dict[str, tuple] = {}
_model_lock = threading.Lock()


class NLIContradictionScorer(BaseScorer):
    """Sentence-level NLI contradiction detection.

    Catches negation and factual flips that BERTScore misses ("can" → "cannot").
    Model: ~400 MB. CPU inference: ~5 ms per sentence pair.
    Run in thread-pool executor to avoid blocking the event loop.
    """

    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self._model = model

    @property
    def name(self) -> str:
        return "nli_contradiction"

    @property
    def tier(self) -> ScorerTier:
        return ScorerTier.TIER_1

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._compute, pair)

    def _compute(self, pair: ShadowPairDTO) -> ScorerResult:
        try:
            tokenizer, model, id2label = _load_model(self._model)
            prod_sents = _split_sentences(pair.production_content)
            cand_sents = _split_sentences(pair.candidate_content)

            if not prod_sents or not cand_sents:
                return _clean_result()

            pairs = [(p, c) for p in prod_sents for c in cand_sents]
            if len(pairs) > _MAX_SENTENCE_PAIRS:
                logger.debug("capping NLI pairs from %d to %d", len(pairs), _MAX_SENTENCE_PAIRS)
                pairs = pairs[:_MAX_SENTENCE_PAIRS]

            contradiction_label = _find_contradiction_label(id2label)
            contradicting: list[dict] = []
            max_score = 0.0

            for premise, hypothesis in pairs:
                probs = _infer(tokenizer, model, premise, hypothesis)
                c_score = probs.get(contradiction_label, 0.0)
                if c_score > max_score:
                    max_score = c_score
                if c_score > _CONTRADICTION_TIER3_THRESHOLD:
                    contradicting.append({
                        "production_sentence": premise,
                        "candidate_sentence": hypothesis,
                        "contradiction_score": c_score,
                    })

        except Exception as exc:
            logger.warning("NLI computation failed pair_id=%s: %s", pair.pair_id, exc)
            return _error_result()

        has_contradiction = len(contradicting) > 0
        flags = [f"contradiction(max={max_score:.3f})"] if has_contradiction else []

        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=1.0 - max_score,
            flags=flags,
            metadata={
                "has_contradiction": has_contradiction,
                "max_contradiction_score": max_score,
                "contradiction_count": len(contradicting),
                "contradicting_pairs": contradicting[:5],  # cap stored pairs
                "sentence_pair_count": len(pairs),
                "threshold": _CONTRADICTION_TIER3_THRESHOLD,
            },
            route_to_next_tier=has_contradiction,
            route_reason="nli_contradiction" if has_contradiction else None,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_model(model_name: str) -> tuple:
    if model_name in _model_cache:  # fast path — no lock after first load
        return _model_cache[model_name]
    with _model_lock:
        if model_name in _model_cache:  # double-check: another thread may have loaded
            return _model_cache[model_name]
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info("loading NLI model %s (first call)", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()
        id2label = model.config.id2label
        _model_cache[model_name] = (tokenizer, model, id2label)
    return _model_cache[model_name]


def _infer(tokenizer, model, premise: str, hypothesis: str) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    inputs = tokenizer(
        premise, hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = F.softmax(logits, dim=-1).squeeze().tolist()
    id2label = model.config.id2label
    return {id2label[i].lower(): float(p) for i, p in enumerate(probs)}


def _find_contradiction_label(id2label: dict) -> str:
    for v in id2label.values():
        if "contradict" in v.lower():
            return v.lower()
    return "contradiction"


def _split_sentences(text: str) -> list[str]:
    try:
        import nltk
        try:
            return nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            return nltk.sent_tokenize(text)
    except Exception:
        # Naive fallback
        return [s.strip() for s in text.split(".") if s.strip()]


def _clean_result() -> ScorerResult:
    return ScorerResult(
        scorer_name="nli_contradiction",
        tier=ScorerTier.TIER_1,
        score=1.0,
        flags=[],
        metadata={"has_contradiction": False, "max_contradiction_score": 0.0,
                  "contradiction_count": 0, "sentence_pair_count": 0},
        route_to_next_tier=False,
    )


def _error_result() -> ScorerResult:
    return ScorerResult(
        scorer_name="nli_contradiction",
        tier=ScorerTier.TIER_1,
        score=0.0,
        flags=["computation_error"],
        metadata={"error": True},
        route_to_next_tier=True,
        route_reason="computation_error",
    )
