from __future__ import annotations

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO
from prompt_shadow.comparison.pipeline import ComparisonPipeline, PipelineConfig
from prompt_shadow.comparison.routing import RoutingDecision, route
from prompt_shadow.comparison.scorers.cost import CostDeltaScorer
from prompt_shadow.comparison.scorers.structural import (
    StructuralScorer,
    _format_break,
    _is_json,
    _language_match,
    _length_ratio,
    _list_prose_mismatch,
    _refusal_mismatch,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pair(
    prod: str = "The refund will be processed in 3-5 days.",
    cand: str = "Your refund is on its way in 3-5 business days.",
    model: str = "gpt-4o",
    prod_tokens: int = 10,
    cand_tokens: int = 10,
) -> ShadowPairDTO:
    return ShadowPairDTO(
        pair_id="test-pair-1",
        production_content=prod,
        candidate_content=cand,
        user_query="What is your refund policy?",
        model=model,
        candidate_prompt_hash="abc",
        production_prompt_tokens=prod_tokens,
        production_completion_tokens=5,
        shadow_prompt_tokens=cand_tokens,
        shadow_completion_tokens=5,
    )


def _score_result(name: str, tier: ScorerTier = ScorerTier.TIER_1, route: bool = False, reason: str | None = None) -> ScorerResult:
    return ScorerResult(
        scorer_name=name,
        tier=tier,
        score=0.9,
        flags=[],
        route_to_next_tier=route,
        route_reason=reason,
    )


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# Structural scorer — individual helpers
# ---------------------------------------------------------------------------

class TestStructuralHelpers:
    def test_length_ratio_equal(self):
        assert _length_ratio("a b c", "a b c") == pytest.approx(1.0)

    def test_length_ratio_shorter_candidate(self):
        ratio = _length_ratio("one two three four five", "one two")
        assert ratio == pytest.approx(2 / 5)

    def test_length_ratio_empty_production(self):
        assert _length_ratio("", "something") == pytest.approx(1.0)

    def test_is_json_valid_object(self):
        assert _is_json('{"key": "value"}')

    def test_is_json_valid_array(self):
        assert _is_json('[1, 2, 3]')

    def test_is_json_plain_text(self):
        assert not _is_json("Hello, this is plain text.")

    def test_format_break_json_vs_text(self):
        assert _format_break('{"a": 1}', "Just text here")

    def test_format_break_both_text(self):
        assert not _format_break("Hello there.", "Hi there.")

    def test_refusal_mismatch_detected(self):
        assert _refusal_mismatch("Here is the answer.", "I cannot help with that.")

    def test_refusal_mismatch_both_normal(self):
        assert not _refusal_mismatch("Here is the info.", "Here is your answer.")

    def test_refusal_mismatch_both_refuse(self):
        assert not _refusal_mismatch("I cannot do that.", "I'm not able to do that.")

    def test_language_match_both_english(self):
        assert _language_match("This is English text.", "This is also English text.")

    def test_list_prose_mismatch_detected(self):
        prod = "Here is a list:\n- item one\n- item two\n- item three\n- item four"
        cand = "Here is a paragraph about the items in a flowing sentence."
        assert _list_prose_mismatch(prod, cand)

    def test_list_prose_match_both_prose(self):
        assert not _list_prose_mismatch("Just a sentence.", "Another sentence.")


class TestStructuralScorer:
    def test_clean_pair_high_score(self):
        result = run(StructuralScorer().score(_pair()))
        assert result.score > 0.7
        assert result.scorer_name == "structural"
        assert result.tier == ScorerTier.TIER_1

    def test_refusal_mismatch_routes_to_tier3(self):
        pair = _pair(
            prod="The answer is 42.",
            cand="I cannot answer that question.",
        )
        result = run(StructuralScorer().score(pair))
        assert result.route_to_next_tier
        assert result.route_reason == "refusal_mismatch"
        assert "refusal_mismatch" in result.flags

    def test_format_break_routes_to_tier3(self):
        pair = _pair(prod='{"answer": 42}', cand="The answer is 42.")
        result = run(StructuralScorer().score(pair))
        assert result.route_to_next_tier
        assert result.route_reason == "format_break"

    def test_length_anomaly_flagged(self):
        long_prod = " ".join(["word"] * 100)
        short_cand = "word"
        pair = _pair(prod=long_prod, cand=short_cand)
        result = run(StructuralScorer().score(pair))
        assert any("length_anomaly" in f for f in result.flags)

    def test_metadata_contains_all_keys(self):
        result = run(StructuralScorer().score(_pair()))
        assert "length_ratio" in result.metadata
        assert "refusal_mismatch" in result.metadata
        assert "format_break" in result.metadata


# ---------------------------------------------------------------------------
# Cost scorer
# ---------------------------------------------------------------------------

class TestCostDeltaScorer:
    def test_zero_tokens_no_error(self):
        pair = _pair(prod_tokens=0, cand_tokens=0)
        result = run(CostDeltaScorer().score(pair))
        assert result.score == 1.0
        assert result.metadata["delta_usd"] == 0.0

    def test_cost_increase_flagged(self):
        pair = _pair(prod_tokens=100, cand_tokens=1000)
        result = run(CostDeltaScorer().score(pair))
        assert result.metadata["delta_usd"] > 0
        assert any("cost_increase" in f for f in result.flags)

    def test_does_not_route_to_next_tier(self):
        result = run(CostDeltaScorer().score(_pair()))
        assert not result.route_to_next_tier

    def test_known_model_pricing(self):
        pair = ShadowPairDTO(
            pair_id="x",
            production_content="",
            candidate_content="",
            user_query="",
            model="gpt-4o",
            candidate_prompt_hash="",
            production_prompt_tokens=1_000_000,
            production_completion_tokens=0,
            shadow_prompt_tokens=1_000_000,
            shadow_completion_tokens=0,
        )
        result = run(CostDeltaScorer().score(pair))
        # 1M prompt tokens @ $2.50/M = $2.50 each side; delta = 0
        assert abs(result.metadata["production_cost_usd"] - 2.50) < 0.01


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

class TestRouting:
    def test_clean_when_no_flags(self):
        results = [
            _score_result("structural"),
            _score_result("bertscore"),
            _score_result("nli_contradiction"),
            _score_result("cost_delta"),
        ]
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.99):
            decision, reason = route(results, random_sample_rate=0.05)
        assert decision == RoutingDecision.CLEAN

    def test_hard_flag_refusal_routes_tier3(self):
        results = [
            _score_result("structural", route=True, reason="refusal_mismatch"),
            _score_result("bertscore"),
        ]
        decision, reason = route(results)
        assert decision == RoutingDecision.TIER_3
        assert reason == "refusal_mismatch"

    def test_hard_flag_nli_routes_tier3(self):
        results = [
            _score_result("nli_contradiction", route=True, reason="nli_contradiction"),
        ]
        decision, reason = route(results)
        assert decision == RoutingDecision.TIER_3

    def test_soft_flag_bertscore_routes_tier2(self):
        results = [
            _score_result("structural"),
            _score_result("bertscore", route=True, reason="semantic_drift"),
            _score_result("nli_contradiction"),
        ]
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.99):
            decision, reason = route(results)
        assert decision == RoutingDecision.TIER_2
        assert reason == "semantic_drift"

    def test_length_anomaly_routes_tier2(self):
        struct_result = ScorerResult(
            scorer_name="structural",
            tier=ScorerTier.TIER_1,
            score=0.8,
            metadata={"length_ratio": 0.2},  # below 0.4 threshold
        )
        results = [struct_result, _score_result("bertscore"), _score_result("nli_contradiction")]
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.99):
            decision, reason = route(results)
        assert decision == RoutingDecision.TIER_2
        assert reason == "length_anomaly"

    def test_random_sample_routes_tier3(self):
        results = [_score_result("structural"), _score_result("bertscore")]
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.01):
            decision, reason = route(results, random_sample_rate=0.05)
        assert decision == RoutingDecision.TIER_3
        assert reason == "random_sample"

    def test_hard_flag_takes_priority_over_soft(self):
        """NLI hard flag should route to Tier 3 even if BERTScore is also low."""
        results = [
            _score_result("structural"),
            _score_result("bertscore", route=True, reason="semantic_drift"),
            _score_result("nli_contradiction", route=True, reason="nli_contradiction"),
        ]
        decision, reason = route(results)
        assert decision == RoutingDecision.TIER_3
        assert reason == "nli_contradiction"


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------

def _mock_scorer(name: str, tier: ScorerTier, route_to_next: bool = False, reason: str | None = None):
    scorer = MagicMock()
    scorer.name = name
    scorer.tier = tier
    scorer.score = AsyncMock(return_value=ScorerResult(
        scorer_name=name,
        tier=tier,
        score=0.9,
        route_to_next_tier=route_to_next,
        route_reason=reason,
    ))
    return scorer


class TestComparisonPipeline:
    def _pipeline_with_mocks(
        self,
        tier1_route: bool = False,
        tier1_reason: str | None = None,
        tier2_route: bool = False,
    ) -> ComparisonPipeline:
        pipeline = ComparisonPipeline()
        pipeline.replace_scorers(
            tier1=[
                _mock_scorer("structural", ScorerTier.TIER_1, tier1_route, tier1_reason),
                _mock_scorer("bertscore", ScorerTier.TIER_1),
            ],
            tier2=[_mock_scorer("minicheck", ScorerTier.TIER_2, tier2_route, "factual_inconsistency" if tier2_route else None)],
            tier3=[_mock_scorer("llm_judge", ScorerTier.TIER_3)],
        )
        return pipeline

    def test_clean_pair_only_runs_tier1(self):
        pipeline = self._pipeline_with_mocks()
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.99):
            result = run(pipeline.score_pair(_pair()))
        assert len(result.tier1_results) == 2
        assert len(result.tier2_results) == 0
        assert len(result.tier3_results) == 0
        assert result.highest_tier_run == 1

    def test_hard_flag_skips_tier2_goes_tier3(self):
        pipeline = self._pipeline_with_mocks(tier1_route=True, tier1_reason="refusal_mismatch")
        result = run(pipeline.score_pair(_pair()))
        assert result.routing_decision == RoutingDecision.TIER_3
        assert len(result.tier3_results) == 1
        assert len(result.tier2_results) == 0
        assert result.highest_tier_run == 3

    def test_soft_flag_runs_tier2_then_stops_if_clean(self):
        pipeline = self._pipeline_with_mocks(tier1_route=True, tier1_reason="semantic_drift")
        # Override: structural has no hard flag, bertscore has soft flag
        pipeline.replace_scorers(
            tier1=[
                _mock_scorer("structural", ScorerTier.TIER_1),
                _mock_scorer("bertscore", ScorerTier.TIER_1, route_to_next=True, reason="semantic_drift"),
            ],
            tier2=[_mock_scorer("minicheck", ScorerTier.TIER_2, route_to_next=False)],
            tier3=[_mock_scorer("llm_judge", ScorerTier.TIER_3)],
        )
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.99):
            result = run(pipeline.score_pair(_pair()))
        assert result.routing_decision == RoutingDecision.TIER_2
        assert len(result.tier2_results) == 1
        assert len(result.tier3_results) == 0
        assert result.highest_tier_run == 2

    def test_tier2_flag_escalates_to_tier3(self):
        pipeline = ComparisonPipeline()
        pipeline.replace_scorers(
            tier1=[
                _mock_scorer("structural", ScorerTier.TIER_1),
                _mock_scorer("bertscore", ScorerTier.TIER_1, route_to_next=True, reason="semantic_drift"),
            ],
            tier2=[_mock_scorer("minicheck", ScorerTier.TIER_2, route_to_next=True, reason="factual_inconsistency")],
            tier3=[_mock_scorer("llm_judge", ScorerTier.TIER_3)],
        )
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.99):
            result = run(pipeline.score_pair(_pair()))
        assert len(result.tier3_results) == 1
        assert result.highest_tier_run == 3

    def test_all_results_aggregated(self):
        pipeline = ComparisonPipeline()
        pipeline.replace_scorers(
            tier1=[_mock_scorer("structural", ScorerTier.TIER_1)],
            tier2=[_mock_scorer("minicheck", ScorerTier.TIER_2)],
            tier3=[_mock_scorer("llm_judge", ScorerTier.TIER_3)],
        )
        # Force Tier 3 via random sample
        with patch("prompt_shadow.comparison.routing.random.random", return_value=0.01):
            result = run(pipeline.score_pair(_pair()))
        assert len(result.all_results()) == 2  # tier1 + tier3 (Tier 3 direct skips Tier 2)


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------

class TestRepository:
    @pytest.mark.django_db
    def test_write_and_read_scores(self):
        from prompt_shadow.store.models import ComparisonScore, ShadowPair
        from prompt_shadow.store.repository import write_scores
        import uuid

        pair = ShadowPair.objects.create(
            id=uuid.uuid4(),
            production_prompt_hash="aaa",
            candidate_prompt_hash="bbb",
            request_payload={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-4o"},
            production_response={"content": "Hello!"},
            shadow_response={"content": "Hi there!"},
        )

        results = [
            ScorerResult(scorer_name="structural", tier=ScorerTier.TIER_1, score=0.85,
                         flags=["length_anomaly"], metadata={"length_ratio": 0.3}),
            ScorerResult(scorer_name="bertscore", tier=ScorerTier.TIER_1, score=0.91,
                         flags=[], metadata={"f1": 0.91}),
        ]
        write_scores(str(pair.id), results)

        scores = ComparisonScore.objects.filter(pair=pair)
        assert scores.count() == 2
        names = {s.scorer_name for s in scores}
        assert names == {"structural", "bertscore"}

    @pytest.mark.django_db
    def test_get_pair_dto(self):
        from prompt_shadow.store.models import ShadowPair
        from prompt_shadow.store.repository import get_pair_dto
        import uuid

        pair = ShadowPair.objects.create(
            id=uuid.uuid4(),
            production_prompt_hash="aaa",
            candidate_prompt_hash="bbb",
            request_payload={"messages": [{"role": "user", "content": "What is 2+2?"}], "model": "gpt-4o"},
            production_response={"content": "It is 4."},
            shadow_response={"content": "The answer is 4."},
        )
        dto = get_pair_dto(str(pair.id))
        assert dto.production_content == "It is 4."
        assert dto.candidate_content == "The answer is 4."
        assert dto.user_query == "What is 2+2?"


# ---------------------------------------------------------------------------
# Helpers shared by scorer error, pipeline, warm-up, and singleton tests
# ---------------------------------------------------------------------------

def _base_pair(**overrides) -> ShadowPairDTO:
    defaults = dict(
        pair_id="base-test",
        production_content="Hello world.",
        candidate_content="Hi there.",
        user_query="Say hi",
        model="gpt-4o",
        candidate_prompt_hash="abc",
        production_prompt_tokens=10,
        production_completion_tokens=5,
        shadow_prompt_tokens=10,
        shadow_completion_tokens=5,
    )
    defaults.update(overrides)
    return ShadowPairDTO(**defaults)


def _ok_scorer_result(name: str, tier: ScorerTier = ScorerTier.TIER_1) -> ScorerResult:
    return ScorerResult(scorer_name=name, tier=tier, score=0.9, flags=[])


class _OkScorer(BaseScorer):
    def __init__(self, name: str, tier: ScorerTier = ScorerTier.TIER_1):
        self._name = name
        self._tier = tier

    @property
    def name(self) -> str:
        return self._name

    @property
    def tier(self) -> ScorerTier:
        return self._tier

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        return _ok_scorer_result(self._name, self._tier)


class _BoomScorer(BaseScorer):
    def __init__(self, name: str, tier: ScorerTier = ScorerTier.TIER_1):
        self._name = name
        self._tier = tier

    @property
    def name(self) -> str:
        return self._name

    @property
    def tier(self) -> ScorerTier:
        return self._tier

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# __slots__ on ScorerResult and ShadowPairDTO
# ---------------------------------------------------------------------------

class TestSlots:
    def test_scorer_result_has_slots(self):
        assert hasattr(ScorerResult, "__slots__")

    def test_scorer_result_no_dict(self):
        r = ScorerResult(scorer_name="bertscore", tier=ScorerTier.TIER_1, score=0.9)
        assert not hasattr(r, "__dict__")

    def test_scorer_result_default_factory_works(self):
        r = ScorerResult(scorer_name="bertscore", tier=ScorerTier.TIER_1, score=0.9)
        assert r.flags == []
        assert r.metadata == {}
        r2 = ScorerResult(scorer_name="nli", tier=ScorerTier.TIER_1, score=0.5)
        r.flags.append("x")
        assert r2.flags == []

    def test_shadow_pair_dto_has_slots(self):
        assert hasattr(ShadowPairDTO, "__slots__")

    def test_shadow_pair_dto_no_dict(self):
        dto = ShadowPairDTO(
            pair_id="p1",
            production_content="a",
            candidate_content="b",
            user_query="q",
            model="gpt-4o",
            candidate_prompt_hash="a" * 64,
        )
        assert not hasattr(dto, "__dict__")

    def test_shadow_pair_dto_optional_defaults(self):
        dto = ShadowPairDTO(
            pair_id="p1",
            production_content="a",
            candidate_content="b",
            user_query="q",
            model="gpt-4o",
            candidate_prompt_hash="a" * 64,
        )
        assert dto.session_id is None
        assert dto.provider == ""


# ---------------------------------------------------------------------------
# BaseScorer.error_result() + asyncio.gather(return_exceptions=True)
# ---------------------------------------------------------------------------

class TestErrorResult:
    def test_tier1_scorer_error_result_routes_to_next(self):
        scorer = _OkScorer("t1", ScorerTier.TIER_1)
        err = scorer.error_result()
        assert err.scorer_name == "t1"
        assert err.score == 0.0
        assert "computation_error" in err.flags
        assert err.route_to_next_tier is True

    def test_tier2_scorer_error_result_routes_to_next(self):
        scorer = _OkScorer("t2", ScorerTier.TIER_2)
        err = scorer.error_result()
        assert err.route_to_next_tier is True

    def test_tier3_scorer_error_result_does_not_route(self):
        scorer = _OkScorer("t3", ScorerTier.TIER_3)
        err = scorer.error_result()
        assert err.route_to_next_tier is False
        assert err.route_reason is None

    def test_error_result_uses_scorer_name_and_tier(self):
        scorer = _OkScorer("nli_contradiction", ScorerTier.TIER_1)
        err = scorer.error_result()
        assert err.scorer_name == "nli_contradiction"
        assert err.tier == ScorerTier.TIER_1


class TestPipelineReturnExceptions:
    def _minimal_pipeline(self, tier1_scorers) -> ComparisonPipeline:
        pipeline = ComparisonPipeline.__new__(ComparisonPipeline)
        pipeline._random_sample_rate = 0.0
        pipeline._replay_engine = None
        pipeline._replay_provider_call = None
        pipeline._tier1 = tier1_scorers
        pipeline._tier2 = []
        pipeline._tier3 = []
        return pipeline

    def test_one_failing_scorer_does_not_cancel_others(self):
        pipeline = self._minimal_pipeline([_OkScorer("ok"), _BoomScorer("boom")])
        result = asyncio.run(pipeline.score_pair(_base_pair()))
        names = {r.scorer_name for r in result.tier1_results}
        assert "ok" in names
        assert "boom" in names

    def test_failing_scorer_yields_error_result(self):
        pipeline = self._minimal_pipeline([_BoomScorer("boom")])
        result = asyncio.run(pipeline.score_pair(_base_pair()))
        [err] = result.tier1_results
        assert err.scorer_name == "boom"
        assert "computation_error" in err.flags
        assert err.score == 0.0

    def test_all_failing_scorers_still_returns_results(self):
        pipeline = self._minimal_pipeline([_BoomScorer("a"), _BoomScorer("b"), _BoomScorer("c")])
        result = asyncio.run(pipeline.score_pair(_base_pair()))
        assert len(result.tier1_results) == 3
        assert all("computation_error" in r.flags for r in result.tier1_results)

    def test_ok_scorer_result_preserved_alongside_failing(self):
        pipeline = self._minimal_pipeline([_OkScorer("s1"), _BoomScorer("s2"), _OkScorer("s3")])
        result = asyncio.run(pipeline.score_pair(_base_pair()))
        by_name = {r.scorer_name: r for r in result.tier1_results}
        assert by_name["s1"].score == pytest.approx(0.9)
        assert by_name["s2"].score == pytest.approx(0.0)
        assert by_name["s3"].score == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# asyncio.get_running_loop() — scorers work inside a running loop
# ---------------------------------------------------------------------------

class TestGetRunningLoop:
    def test_bertscore_uses_running_loop(self):
        from prompt_shadow.comparison.scorers.bertscore import BERTScoreScorer

        scorer = BERTScoreScorer()
        with patch.object(scorer, "_compute", return_value=_ok_scorer_result("bertscore")):
            result = asyncio.run(scorer.score(_base_pair()))
        assert result.scorer_name == "bertscore"

    def test_nli_uses_running_loop(self):
        from prompt_shadow.comparison.scorers.nli import NLIContradictionScorer

        scorer = NLIContradictionScorer()
        with patch.object(scorer, "_compute", return_value=_ok_scorer_result("nli_contradiction")):
            result = asyncio.run(scorer.score(_base_pair()))
        assert result.scorer_name == "nli_contradiction"

    def test_minicheck_uses_running_loop(self):
        from prompt_shadow.comparison.scorers.minicheck import MiniCheckScorer

        scorer = MiniCheckScorer()
        with patch.object(scorer, "_compute", return_value=_ok_scorer_result("minicheck", ScorerTier.TIER_2)):
            result = asyncio.run(scorer.score(_base_pair()))
        assert result.scorer_name == "minicheck"

    def test_scorer_raises_runtime_error_if_no_loop(self):
        from prompt_shadow.comparison.scorers.bertscore import BERTScoreScorer

        scorer = BERTScoreScorer()
        coro = scorer.score(_base_pair())
        with pytest.raises(RuntimeError):
            try:
                coro.send(None)
            finally:
                coro.close()


# ---------------------------------------------------------------------------
# Model pre-warming
# ---------------------------------------------------------------------------

class TestPipelineWarmUp:
    def test_warm_up_method_exists(self):
        assert hasattr(ComparisonPipeline, "warm_up")
        assert asyncio.iscoroutinefunction(ComparisonPipeline.warm_up)

    def test_warm_up_calls_score_pair_with_dummy(self):
        pipeline = ComparisonPipeline.__new__(ComparisonPipeline)
        pipeline._random_sample_rate = 0.0
        pipeline._replay_engine = None
        pipeline._replay_provider_call = None

        calls: list[ShadowPairDTO] = []

        async def _mock_score(pair: ShadowPairDTO):
            calls.append(pair)
            from prompt_shadow.comparison.pipeline import PipelineResult
            r = PipelineResult(pair_id=pair.pair_id)
            r.routing_decision = RoutingDecision.CLEAN
            return r

        pipeline.score_pair = _mock_score
        asyncio.run(pipeline.warm_up())

        assert len(calls) == 1
        assert calls[0].pair_id == "__warm_up__"

    def test_warm_up_swallows_exceptions(self):
        pipeline = ComparisonPipeline.__new__(ComparisonPipeline)
        pipeline._random_sample_rate = 0.0
        pipeline._replay_engine = None
        pipeline._replay_provider_call = None

        async def _always_crash(pair):
            raise RuntimeError("model not found")

        pipeline.score_pair = _always_crash
        asyncio.run(pipeline.warm_up())  # must not raise


# ---------------------------------------------------------------------------
# ML model singleton double-checked locking
# ---------------------------------------------------------------------------

class TestModelSingletons:
    def test_nli_lock_exists(self):
        import prompt_shadow.comparison.scorers.nli as nli_mod
        assert hasattr(nli_mod, "_model_lock")
        assert isinstance(nli_mod._model_lock, type(threading.Lock()))

    def test_minicheck_lock_exists(self):
        import prompt_shadow.comparison.scorers.minicheck as mc_mod
        assert hasattr(mc_mod, "_model_lock")
        assert isinstance(mc_mod._model_lock, type(threading.Lock()))

    def test_bertscore_scorer_cache_exists(self):
        import prompt_shadow.comparison.scorers.bertscore as bs_mod
        assert hasattr(bs_mod, "_scorer_cache")
        assert hasattr(bs_mod, "_scorer_lock")
        assert isinstance(bs_mod._scorer_lock, type(threading.Lock()))

    def test_nli_load_model_returns_same_object_on_repeated_calls(self):
        from prompt_shadow.comparison.scorers.nli import _model_cache, _load_model

        sentinel = ("tok", "mod", {0: "entailment"})
        model_name = "__test_nli_singleton__"
        _model_cache[model_name] = sentinel

        try:
            r1 = _load_model(model_name)
            r2 = _load_model(model_name)
            assert r1 is r2 is sentinel
        finally:
            _model_cache.pop(model_name, None)

    def test_minicheck_load_model_returns_same_object_on_repeated_calls(self):
        from prompt_shadow.comparison.scorers.minicheck import _model_cache, _load_model

        sentinel = MagicMock(name="minicheck_singleton")
        model_name = "__test_mc_singleton__"
        _model_cache[model_name] = sentinel

        try:
            r1 = _load_model(model_name)
            r2 = _load_model(model_name)
            assert r1 is r2 is sentinel
        finally:
            _model_cache.pop(model_name, None)

    def test_bertscore_get_scorer_returns_same_object(self):
        from prompt_shadow.comparison.scorers.bertscore import _get_scorer, _scorer_cache

        sentinel = MagicMock(name="bertscore_singleton")
        model_name = "__test_bs_singleton__"
        _scorer_cache[model_name] = sentinel

        try:
            r1 = _get_scorer(model_name)
            r2 = _get_scorer(model_name)
            assert r1 is r2 is sentinel
        finally:
            _scorer_cache.pop(model_name, None)

    def test_nli_concurrent_first_load_calls_hf_once(self):
        transformers = pytest.importorskip("transformers", reason="transformers not installed")

        from prompt_shadow.comparison.scorers.nli import _model_cache, _load_model

        model_name = "__test_nli_concurrent__"
        _model_cache.pop(model_name, None)

        load_count = [0]
        sentinel = ("tok", "mod", {0: "contradiction"})

        def _patched_from_pretrained(name, *a, **kw):
            load_count[0] += 1
            return sentinel[1]

        with patch.object(
            transformers.AutoTokenizer, "from_pretrained", return_value=sentinel[0]
        ), patch.object(
            transformers.AutoModelForSequenceClassification,
            "from_pretrained",
            side_effect=_patched_from_pretrained,
        ):
            try:
                threads = [threading.Thread(target=_load_model, args=(model_name,)) for _ in range(5)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            finally:
                _model_cache.pop(model_name, None)

        assert load_count[0] == 1


# ---------------------------------------------------------------------------
# Scoring-status claim lock (select_for_update skip_locked)
# ---------------------------------------------------------------------------

class TestScoringStatusClaimLock:
    @pytest.mark.django_db
    def test_new_pair_has_pending_status(self):
        from prompt_shadow.store.models import ShadowPair

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="s",
            request_payload={"messages": []},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        assert pair.scoring_status == ShadowPair.SCORING_PENDING

    @pytest.mark.django_db
    def test_get_unscored_pairs_claims_pending(self):
        from prompt_shadow.store.models import ShadowPair
        from prompt_shadow.store.repository import get_unscored_pairs

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="claim_test",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )

        dtos = get_unscored_pairs("claim_test")
        assert len(dtos) == 1
        assert dtos[0].pair_id == str(pair.id)
        pair.refresh_from_db()
        assert pair.scoring_status == ShadowPair.SCORING_CLAIMED

    @pytest.mark.django_db
    def test_claimed_pair_not_returned_again(self):
        from prompt_shadow.store.models import ShadowPair
        from prompt_shadow.store.repository import get_unscored_pairs

        ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="no_dup",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )

        first = get_unscored_pairs("no_dup")
        assert len(first) == 1
        second = get_unscored_pairs("no_dup")
        assert len(second) == 0

    @pytest.mark.django_db
    def test_mark_scored_transitions_to_scored(self):
        from prompt_shadow.store.models import ShadowPair
        from prompt_shadow.store.repository import get_unscored_pairs, mark_scored

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="mark_scored_test",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )

        dtos = get_unscored_pairs("mark_scored_test")
        assert dtos

        mark_scored([pair.id])
        pair.refresh_from_db()
        assert pair.scoring_status == ShadowPair.SCORING_SCORED

    @pytest.mark.django_db
    def test_pair_without_shadow_response_not_returned(self):
        from prompt_shadow.store.models import ShadowPair
        from prompt_shadow.store.repository import get_unscored_pairs

        ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="no_shadow",
            request_payload={"messages": []},
            production_response={"content": "hi"},
            shadow_response=None,
        )
        assert get_unscored_pairs("no_shadow") == []

    @pytest.mark.django_db
    def test_constants_on_model(self):
        from prompt_shadow.store.models import ShadowPair

        assert ShadowPair.SCORING_PENDING == "pending"
        assert ShadowPair.SCORING_CLAIMED == "claimed"
        assert ShadowPair.SCORING_SCORED == "scored"
