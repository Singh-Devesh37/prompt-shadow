from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

CANDIDATE_PROMPT = "You are a concise support agent. Answer in 2-3 sentences."
SESSION_ID = "session-replay-test"


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make(turn_index, session_id=SESSION_ID, **overrides):
        defaults = dict(
            id=uuid.uuid4(),
            session_id=session_id,
            turn_index=turn_index,
            production_prompt_hash="prod-hash",
            candidate_prompt_hash="cand-hash",
            request_payload={
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": f"Turn {turn_index} question"},
                ],
            },
            production_response={"content": f"Production answer {turn_index}", "finish_reason": "stop"},
            shadow_response={"content": f"Shadow answer {turn_index}", "finish_reason": "stop"},
            production_latency_ms=100,
            shadow_latency_ms=120,
            production_prompt_tokens=50,
            production_completion_tokens=20,
            shadow_prompt_tokens=52,
            shadow_completion_tokens=22,
            production_cost_usd=Decimal("0.0001"),
            shadow_cost_usd=Decimal("0.0001"),
            is_replay=False,
        )
        defaults.update(overrides)
        return ShadowPair.objects.create(**defaults)

    return _make


def _mock_bertscore(f1_value: float):
    """Return a BERTScoreScorer mock that always reports the given F1."""
    scorer = AsyncMock()
    result = MagicMock()
    result.score = f1_value
    result.metadata = {"f1": f1_value, "precision": f1_value, "recall": f1_value}
    scorer.score.return_value = result
    return scorer


async def _provider_call(messages, model, **kwargs):
    return {
        "content": "Replayed response",
        "prompt_tokens": 60,
        "completion_tokens": 15,
    }


# ---------------------------------------------------------------------------
# Unit: IncrementalReplayEngine
# ---------------------------------------------------------------------------

@pytest.mark.django_db
@pytest.mark.asyncio
async def test_replay_no_divergence_runs_all_turns(pair_factory):
    """High BERTScore (above threshold) on every turn → all turns replayed, no early stop."""
    from prompt_shadow.comparison.replay import IncrementalReplayEngine

    pair_factory(turn_index=0)
    pair_factory(turn_index=1)
    pair_factory(turn_index=2)

    engine = IncrementalReplayEngine(
        candidate_prompt=CANDIDATE_PROMPT,
        divergence_threshold=0.80,
        bertscore_scorer=_mock_bertscore(0.95),  # above threshold → no divergence
    )

    result = await engine.run(SESSION_ID, _provider_call)

    assert len(result.replayed_pairs) == 3
    assert result.first_divergence_turn is None
    assert not result.stopped_early


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_replay_stops_at_first_divergence(pair_factory):
    """BERTScore drops below threshold on turn 1 → stops after turn 1, turn 2 not replayed."""
    from prompt_shadow.comparison.replay import IncrementalReplayEngine

    pair_factory(turn_index=0)
    pair_factory(turn_index=1)
    pair_factory(turn_index=2)

    # First turn passes, second diverges.
    scores = [0.95, 0.65, 0.95]
    call_idx = [-1]

    async def _bertscore_side_effect(dto):
        call_idx[0] += 1
        f1 = scores[min(call_idx[0], len(scores) - 1)]
        result = MagicMock()
        result.score = f1
        result.metadata = {"f1": f1}
        return result

    scorer = AsyncMock()
    scorer.score.side_effect = _bertscore_side_effect

    engine = IncrementalReplayEngine(
        candidate_prompt=CANDIDATE_PROMPT,
        divergence_threshold=0.80,
        bertscore_scorer=scorer,
    )

    result = await engine.run(SESSION_ID, _provider_call)

    assert len(result.replayed_pairs) == 2          # turn 0 and turn 1 replayed
    assert result.first_divergence_turn == 1
    assert result.stopped_early


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_replay_diverges_on_first_turn(pair_factory):
    """Divergence on turn 0 → only one pair replayed."""
    from prompt_shadow.comparison.replay import IncrementalReplayEngine

    pair_factory(turn_index=0)
    pair_factory(turn_index=1)

    engine = IncrementalReplayEngine(
        candidate_prompt=CANDIDATE_PROMPT,
        divergence_threshold=0.80,
        bertscore_scorer=_mock_bertscore(0.60),  # always diverges
    )

    result = await engine.run(SESSION_ID, _provider_call)

    assert len(result.replayed_pairs) == 1
    assert result.first_divergence_turn == 0
    assert result.stopped_early


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_replay_empty_session_returns_empty(db):
    """No turns for session → no replay pairs, no divergence."""
    from prompt_shadow.comparison.replay import IncrementalReplayEngine

    engine = IncrementalReplayEngine(
        candidate_prompt=CANDIDATE_PROMPT,
        divergence_threshold=0.80,
        bertscore_scorer=_mock_bertscore(0.95),
    )
    result = await engine.run("nonexistent-session", _provider_call)

    assert result.replayed_pairs == []
    assert result.first_divergence_turn is None
    assert not result.stopped_early


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_replay_builds_history_with_replayed_responses(pair_factory, db):
    """Each subsequent turn receives the replayed (not original) assistant response."""
    from prompt_shadow.comparison.replay import IncrementalReplayEngine

    pair_factory(
        turn_index=0,
        request_payload={
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Original assistant turn 0"},
                {"role": "user", "content": "Follow-up"},
            ],
        },
    )

    received_messages: list[list[dict]] = []

    async def _capturing_provider(messages, model, **kwargs):
        received_messages.append(messages)
        return {"content": "Replayed turn response", "prompt_tokens": 50, "completion_tokens": 10}

    engine = IncrementalReplayEngine(
        candidate_prompt=CANDIDATE_PROMPT,
        divergence_threshold=0.80,
        bertscore_scorer=_mock_bertscore(0.95),
    )
    await engine.run(SESSION_ID, _capturing_provider)

    assert len(received_messages) == 1
    messages = received_messages[0]
    # System message replaced with candidate prompt.
    system_msg = next(m for m in messages if m["role"] == "system")
    assert system_msg["content"] == CANDIDATE_PROMPT
    # Anthropic cache_control set on system message.
    assert "cache_control" in system_msg


@pytest.mark.django_db
@pytest.mark.asyncio
async def test_replay_provider_failure_stops_loop(pair_factory):
    """Provider call raises → engine logs warning and stops without crashing."""
    from prompt_shadow.comparison.replay import IncrementalReplayEngine

    pair_factory(turn_index=0)
    pair_factory(turn_index=1)

    async def _failing_provider(messages, model, **kwargs):
        raise RuntimeError("provider down")

    engine = IncrementalReplayEngine(
        candidate_prompt=CANDIDATE_PROMPT,
        divergence_threshold=0.80,
        bertscore_scorer=_mock_bertscore(0.95),
    )
    result = await engine.run(SESSION_ID, _failing_provider)

    assert result.replayed_pairs == []
    assert not result.stopped_early


# ---------------------------------------------------------------------------
# Integration: pipeline triggers replay
# ---------------------------------------------------------------------------

@pytest.mark.django_db
@pytest.mark.asyncio
async def test_pipeline_triggers_replay_on_low_bertscore(pair_factory):
    """ComparisonPipeline triggers replay when BERTScore F1 < threshold."""
    from prompt_shadow.comparison.base_scorer import ScorerResult, ScorerTier, ShadowPairDTO
    from prompt_shadow.comparison.pipeline import ComparisonPipeline
    from prompt_shadow.comparison.replay import IncrementalReplayEngine, ReplayResult

    pair_factory(turn_index=0)

    mock_replay_result = ReplayResult()
    mock_replay_result.replayed_pairs = ["fake-pair-id"]

    replay_engine = AsyncMock(spec=IncrementalReplayEngine)
    replay_engine.run.return_value = mock_replay_result
    replay_engine._threshold = 0.80

    # BERTScore scorer returns low F1
    low_bertscore = AsyncMock()
    low_bertscore.name = "bertscore"
    low_bertscore.tier = ScorerTier.TIER_1
    low_bertscore.score.return_value = ScorerResult(
        scorer_name="bertscore",
        tier=ScorerTier.TIER_1,
        score=0.70,
        metadata={"f1": 0.70},
        route_to_next_tier=True,
        route_reason="low_bertscore",
    )

    noop_scorer = AsyncMock()
    noop_scorer.name = "noop"
    noop_scorer.tier = ScorerTier.TIER_1
    noop_scorer.score.return_value = ScorerResult(
        scorer_name="noop", tier=ScorerTier.TIER_1, score=1.0
    )

    pipeline = ComparisonPipeline(
        replay_engine=replay_engine,
        replay_provider_call=_provider_call,
    )
    pipeline.replace_scorers(
        tier1=[low_bertscore, noop_scorer],
        tier2=[],
        tier3=[],
    )

    pair_dto = ShadowPairDTO(
        pair_id="test-pair",
        production_content="prod",
        candidate_content="cand",
        user_query="Q",
        model="gpt-4o",
        candidate_prompt_hash="abc",
        session_id=SESSION_ID,
    )

    result = await pipeline.score_pair(pair_dto)

    replay_engine.run.assert_called_once_with(SESSION_ID, _provider_call)
    assert result.replay_result is not None
    assert result.replay_result.replayed_pairs == ["fake-pair-id"]


@pytest.mark.asyncio
async def test_pipeline_skips_replay_without_session_id():
    """No session_id → replay engine never called."""
    from prompt_shadow.comparison.base_scorer import ScorerResult, ScorerTier, ShadowPairDTO
    from prompt_shadow.comparison.pipeline import ComparisonPipeline

    replay_engine = AsyncMock()
    replay_engine._threshold = 0.80

    low_bertscore = AsyncMock()
    low_bertscore.name = "bertscore"
    low_bertscore.tier = ScorerTier.TIER_1
    low_bertscore.score.return_value = ScorerResult(
        scorer_name="bertscore",
        tier=ScorerTier.TIER_1,
        score=0.60,
        metadata={"f1": 0.60},
    )

    pipeline = ComparisonPipeline(
        replay_engine=replay_engine,
        replay_provider_call=_provider_call,
    )
    pipeline.replace_scorers(tier1=[low_bertscore], tier2=[], tier3=[])

    pair_dto = ShadowPairDTO(
        pair_id="test-pair",
        production_content="prod",
        candidate_content="cand",
        user_query="Q",
        model="gpt-4o",
        candidate_prompt_hash="abc",
        session_id=None,  # no session
    )

    result = await pipeline.score_pair(pair_dto)

    replay_engine.run.assert_not_called()
    assert result.replay_result is None


# ---------------------------------------------------------------------------
# API: sessions view with replay data
# ---------------------------------------------------------------------------

@pytest.fixture
def api_client():
    from django.test import Client
    return Client()


@pytest.mark.django_db
def test_session_view_shows_replay_fields(api_client, pair_factory):
    """GET /sessions/{id}/pairs includes has_replay and replay_pairs in response."""
    from prompt_shadow.store.models import ShadowPair

    canonical = pair_factory(turn_index=0)

    # Manually create a replay pair pointing at the canonical.
    ShadowPair.objects.create(
        session_id=SESSION_ID,
        turn_index=0,
        is_replay=True,
        replay_trigger_pair=canonical,
        production_prompt_hash="prod-hash",
        candidate_prompt_hash="cand-hash",
        request_payload={"model": "gpt-4o", "messages": []},
        production_response={"content": "prod"},
        shadow_response={"content": "replayed"},
    )

    resp = api_client.get(f"/sessions/{SESSION_ID}/pairs")
    assert resp.status_code == 200
    data = resp.json()

    assert data["has_replay"] is True
    assert data["first_divergence_turn"] == 0
    assert len(data["replay_pairs"]) == 1
    assert data["turn_count"] == 1   # only canonical pairs counted


@pytest.mark.django_db
def test_session_view_no_replay_flag_false(api_client, pair_factory):
    """Session with no replay pairs shows has_replay=False and empty replay_pairs."""
    pair_factory(turn_index=0)

    resp = api_client.get(f"/sessions/{SESSION_ID}/pairs")
    assert resp.status_code == 200
    data = resp.json()

    assert data["has_replay"] is False
    assert data["replay_pairs"] == []
    assert data["first_divergence_turn"] is None


@pytest.mark.django_db
def test_session_view_orders_turns(api_client, pair_factory):
    """Canonical pairs are still ordered by turn_index regardless of insertion order."""
    for t in [2, 0, 1]:
        pair_factory(turn_index=t)

    resp = api_client.get(f"/sessions/{SESSION_ID}/pairs")
    assert resp.status_code == 200
    turns = [p["turn_index"] for p in resp.json()["pairs"]]
    assert turns == [0, 1, 2]
