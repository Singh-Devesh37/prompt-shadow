from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ShadowPairDTO
from prompt_shadow.comparison.routing import RoutingDecision, route
from prompt_shadow.comparison.scorers.bertscore import BERTScoreScorer
from prompt_shadow.comparison.scorers.cost import CostDeltaScorer
from prompt_shadow.comparison.scorers.llm_judge import LLMJudgeScorer
from prompt_shadow.comparison.scorers.minicheck import MiniCheckScorer
from prompt_shadow.comparison.scorers.nli import NLIContradictionScorer
from prompt_shadow.comparison.scorers.structural import StructuralScorer

if TYPE_CHECKING:
    from prompt_shadow.comparison.replay import IncrementalReplayEngine, ReplayResult

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    bertscore_model: str = "microsoft/deberta-large-mnli"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    minicheck_model: str = "lytang/MiniCheck-Flan-T5-Large"
    judge_model: str = "llama3.2"
    judge_backend: str = "ollama"         # "ollama" | "openai"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    random_sample_rate: float = 0.05
    judge_double_pass: bool = True


@dataclass
class PipelineResult:
    pair_id: str
    tier1_results: list[ScorerResult] = field(default_factory=list)
    tier2_results: list[ScorerResult] = field(default_factory=list)
    tier3_results: list[ScorerResult] = field(default_factory=list)
    routing_decision: RoutingDecision = RoutingDecision.CLEAN
    routing_reason: str = ""
    highest_tier_run: int = 1
    replay_result: ReplayResult | None = None

    def all_results(self) -> list[ScorerResult]:
        return self.tier1_results + self.tier2_results + self.tier3_results


class ComparisonPipeline:
    """Orchestrates the adaptive tiered comparison pipeline.

    Tier 1 scorers always run in parallel. Tier 2 and 3 run only where routed.
    All exceptions in individual scorers are swallowed and return error results.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        replay_engine: IncrementalReplayEngine | None = None,
        replay_provider_call: object | None = None,
    ) -> None:
        cfg = config or PipelineConfig()
        self._random_sample_rate = cfg.random_sample_rate
        self._replay_engine = replay_engine
        self._replay_provider_call = replay_provider_call

        self._tier1: list[BaseScorer] = [
            StructuralScorer(),
            BERTScoreScorer(model=cfg.bertscore_model),
            NLIContradictionScorer(model=cfg.nli_model),
            CostDeltaScorer(),
        ]
        self._tier2: list[BaseScorer] = [
            MiniCheckScorer(model=cfg.minicheck_model),
        ]
        self._tier3: list[BaseScorer] = [
            LLMJudgeScorer(
                model=cfg.judge_model,
                backend=cfg.judge_backend,
                ollama_base_url=cfg.ollama_base_url,
                openai_api_key=cfg.openai_api_key,
                double_pass=cfg.judge_double_pass,
            ),
        ]

    async def score_pair(self, pair: ShadowPairDTO) -> PipelineResult:
        # Tier 1 — always, all in parallel
        tier1_results = await self._gather_tier(self._tier1, pair)

        decision, reason = route(tier1_results, self._random_sample_rate)
        logger.debug("pair_id=%s routing=%s reason=%s", pair.pair_id, decision.value, reason)

        result = PipelineResult(
            pair_id=pair.pair_id,
            tier1_results=tier1_results,
            routing_decision=decision,
            routing_reason=reason,
        )

        if decision == RoutingDecision.CLEAN:
            result.replay_result = await self._maybe_replay(pair, tier1_results)
            return result

        if decision == RoutingDecision.TIER_2:
            result.tier2_results = await self._gather_tier(self._tier2, pair)
            result.highest_tier_run = 2

            # Re-route to Tier 3 if Tier 2 flagged anything
            if any(r.route_to_next_tier for r in result.tier2_results):
                result.tier3_results = await self._gather_tier(self._tier3, pair)
                result.highest_tier_run = 3
            result.replay_result = await self._maybe_replay(pair, tier1_results)
            return result

        # TIER_3 direct (hard flags or random sample)
        result.tier3_results = await self._gather_tier(self._tier3, pair)
        result.highest_tier_run = 3
        result.replay_result = await self._maybe_replay(pair, tier1_results)
        return result

    async def _gather_tier(
        self, scorers: list[BaseScorer], pair: ShadowPairDTO
    ) -> list[ScorerResult]:
        """Run all scorers in a tier in parallel.

        Any scorer that raises an exception gets replaced with its error_result()
        so a single bad scorer never silently drops the entire pair's scores.
        """
        raw = await asyncio.gather(*[s.score(pair) for s in scorers], return_exceptions=True)
        results: list[ScorerResult] = []
        for scorer, outcome in zip(scorers, raw):
            if isinstance(outcome, BaseException):
                logger.warning(
                    "scorer=%s pair_id=%s raised unexpectedly: %s",
                    scorer.name, pair.pair_id, outcome,
                )
                results.append(scorer.error_result())
            else:
                results.append(outcome)
        return results

    async def _maybe_replay(
        self,
        pair: ShadowPairDTO,
        tier1_results: list[ScorerResult],
    ) -> ReplayResult | None:
        """Trigger incremental replay when conditions are met.

        Conditions: replay engine configured, pair belongs to a session,
        and BERTScore F1 fell below the replay_divergence_threshold
        (which the engine itself enforces per-turn).
        """
        if not self._replay_engine or not pair.session_id or not self._replay_provider_call:
            return None

        bertscore_result = next(
            (r for r in tier1_results if r.scorer_name == "bertscore"), None
        )
        if bertscore_result is None:
            return None

        f1: float = bertscore_result.metadata.get("f1", bertscore_result.score)
        if f1 >= self._replay_engine._threshold:
            return None

        try:
            return await self._replay_engine.run(pair.session_id, self._replay_provider_call)
        except Exception as exc:
            logger.warning("replay engine failed session=%s: %s", pair.session_id, exc)
            return None

    async def warm_up(self) -> None:
        """Pre-warm all scorer models by running a dummy pair through the pipeline.

        Call this once after creating the pipeline, before processing live pairs.
        Moves the model load cost (5-10 s per scorer) to service startup rather
        than the first production pair. All exceptions are suppressed — warm-up
        failure is non-fatal.
        """
        logger.info("pre-warming scorer models (this may take 10-30 s on first run)...")
        dummy = ShadowPairDTO(
            pair_id="__warm_up__",
            production_content="warm up",
            candidate_content="warm up",
            user_query="warm up",
            model="gpt-4o",
            candidate_prompt_hash="__warm_up__",
        )
        try:
            await self.score_pair(dummy)
            logger.info("scorer models ready")
        except Exception as exc:
            logger.warning("scorer warm-up encountered an error (non-fatal): %s", exc)

    def replace_scorers(
        self,
        tier1: list[BaseScorer] | None = None,
        tier2: list[BaseScorer] | None = None,
        tier3: list[BaseScorer] | None = None,
    ) -> None:
        """Swap scorer lists — used in tests and for custom scorer injection."""
        if tier1 is not None:
            self._tier1 = tier1
        if tier2 is not None:
            self._tier2 = tier2
        if tier3 is not None:
            self._tier3 = tier3
