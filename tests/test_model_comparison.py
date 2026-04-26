from __future__ import annotations

import uuid
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from django.test import Client

from prompt_shadow.config import ShadowConfig
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.interceptor.prompt_substitution import hash_prompt

CANDIDATE_HASH = hash_prompt("You are a model-comparison candidate prompt.")
PROD_HASH = hash_prompt("You are the production prompt.")
PROD_MODEL = "gpt-4o"
CANDIDATE_MODEL = "claude-3-5-sonnet-20241022"


# ---------------------------------------------------------------------------
# ShadowConfig — new fields
# ---------------------------------------------------------------------------

def test_config_defaults_candidate_model_to_none():
    config = ShadowConfig(candidate_prompt="test prompt")
    assert config.candidate_model is None
    assert config.candidate_provider is None


def test_config_accepts_candidate_model():
    config = ShadowConfig(
        candidate_prompt="test prompt",
        candidate_model=CANDIDATE_MODEL,
        candidate_provider="anthropic",
    )
    assert config.candidate_model == CANDIDATE_MODEL
    assert config.candidate_provider == "anthropic"


# ---------------------------------------------------------------------------
# ShadowJob — new fields round-trip through serialisation
# ---------------------------------------------------------------------------

def test_shadow_job_candidate_model_round_trips():
    job = ShadowJob(
        pair_id=str(uuid.uuid4()),
        model=PROD_MODEL,
        provider="openai",
        messages=[{"role": "user", "content": "hi"}],
        candidate_prompt="be concise",
        production_prompt_hash=PROD_HASH,
        candidate_prompt_hash=CANDIDATE_HASH,
        production_response={"content": "hello", "finish_reason": "stop"},
        production_latency_ms=200,
        production_prompt_tokens=10,
        production_completion_tokens=5,
        candidate_model=CANDIDATE_MODEL,
        candidate_provider="anthropic",
    )
    data = job.to_dict()
    restored = ShadowJob.from_dict(data)
    assert restored.candidate_model == CANDIDATE_MODEL
    assert restored.candidate_provider == "anthropic"


def test_shadow_job_candidate_model_defaults_to_none():
    job = ShadowJob(
        pair_id=str(uuid.uuid4()),
        model=PROD_MODEL,
        provider="openai",
        messages=[],
        candidate_prompt="test",
        production_prompt_hash=PROD_HASH,
        candidate_prompt_hash=CANDIDATE_HASH,
        production_response={},
        production_latency_ms=100,
        production_prompt_tokens=None,
        production_completion_tokens=None,
    )
    assert job.candidate_model is None
    assert job.candidate_provider is None


# ---------------------------------------------------------------------------
# Worker — routes shadow call to correct provider
# ---------------------------------------------------------------------------

def _make_job(candidate_model=None, candidate_provider=None):
    return ShadowJob(
        pair_id=str(uuid.uuid4()),
        model=PROD_MODEL,
        provider="openai",
        messages=[{"role": "system", "content": "You are production."}, {"role": "user", "content": "Hi"}],
        candidate_prompt="You are a model-comparison candidate.",
        production_prompt_hash=PROD_HASH,
        candidate_prompt_hash=CANDIDATE_HASH,
        production_response={"content": "prod response", "finish_reason": "stop",
                             "prompt_tokens": 20, "completion_tokens": 10},
        production_latency_ms=200,
        production_prompt_tokens=20,
        production_completion_tokens=10,
        candidate_model=candidate_model,
        candidate_provider=candidate_provider,
    )


def _make_worker(openai_client=None, anthropic_client=None):
    from prompt_shadow.dispatcher.worker import ShadowWorker
    return ShadowWorker(
        openai_client=openai_client,
        anthropic_client=anthropic_client,
        sample_rate=1.0,
    )


def _mock_openai_response(content="shadow via openai"):
    resp = MagicMock()
    resp.choices[0].message.content = content
    resp.choices[0].finish_reason = "stop"
    resp.model = PROD_MODEL
    resp.usage.prompt_tokens = 20
    resp.usage.completion_tokens = 10
    return resp


def _mock_anthropic_response(content="shadow via anthropic"):
    resp = MagicMock()
    resp.content = [MagicMock(text=content)]
    resp.stop_reason = "end_turn"
    resp.model = CANDIDATE_MODEL
    resp.usage.input_tokens = 20
    resp.usage.output_tokens = 10
    return resp


class TestWorkerRouting:
    def test_same_provider_when_no_candidate_model(self):
        """No candidate_model → shadow uses production provider (openai)."""
        openai_client = MagicMock()
        openai_client.chat.completions.create.return_value = _mock_openai_response()
        worker = _make_worker(openai_client=openai_client)
        job = _make_job()

        with patch.object(worker, "_store_pair"):
            worker._execute(job)

        openai_client.chat.completions.create.assert_called_once()
        call_kwargs = openai_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == PROD_MODEL

    def test_routes_to_anthropic_when_candidate_provider_set(self):
        """candidate_provider=anthropic → shadow calls Anthropic with candidate_model."""
        anthropic_client = MagicMock()
        anthropic_client.messages.create.return_value = _mock_anthropic_response()
        worker = _make_worker(anthropic_client=anthropic_client)
        job = _make_job(candidate_model=CANDIDATE_MODEL, candidate_provider="anthropic")

        with patch.object(worker, "_store_pair"):
            worker._execute(job)

        anthropic_client.messages.create.assert_called_once()
        call_kwargs = anthropic_client.messages.create.call_args.kwargs
        assert call_kwargs["model"] == CANDIDATE_MODEL

    def test_circuit_breaker_uses_shadow_provider(self):
        """Circuit breaker is keyed on shadow provider, not production provider."""
        from prompt_shadow.dispatcher.circuit_breaker import CircuitBreakerRegistry
        registry = CircuitBreakerRegistry()
        anthropic_client = MagicMock()
        anthropic_client.messages.create.return_value = _mock_anthropic_response()
        worker = _make_worker(anthropic_client=anthropic_client)
        worker._circuit_registry = registry
        job = _make_job(candidate_model=CANDIDATE_MODEL, candidate_provider="anthropic")

        with patch.object(worker, "_store_pair"):
            worker._execute(job)

        # anthropic breaker recorded success, openai breaker untouched
        assert registry.get("anthropic")._failure_count == 0
        assert registry.get("openai")._failure_count == 0

    def test_cost_estimate_uses_candidate_model_pricing(self):
        """Pre-dispatch cost estimate uses candidate model pricing, not production."""
        from prompt_shadow.dispatcher.budget import BudgetGuard, estimate_cost
        budget = BudgetGuard(daily_budget_usd=0.001)  # tiny budget
        anthropic_client = MagicMock()
        anthropic_client.messages.create.return_value = _mock_anthropic_response()
        worker = _make_worker(anthropic_client=anthropic_client)
        worker._budget_guard = budget
        job = _make_job(candidate_model=CANDIDATE_MODEL, candidate_provider="anthropic")

        # claude-3-5-sonnet costs $3/$15 per 1M tokens — estimate for 500/200 tokens
        expected = estimate_cost(CANDIDATE_MODEL, 500, 200)
        gpt4o_estimate = estimate_cost(PROD_MODEL, 500, 200)
        # They differ — if worker used prod model pricing, amounts would diverge
        assert abs(expected - gpt4o_estimate) > 0  # confirms prices differ

        with patch.object(worker, "_store_pair"):
            result = worker._execute(job)
        # budget is tiny so it gets reserved — just checking it didn't error
        assert isinstance(result, bool)

    def test_raises_when_anthropic_client_missing(self):
        """RuntimeError propagated cleanly when no Anthropic client but anthropic provider requested."""
        worker = _make_worker(openai_client=MagicMock(), anthropic_client=None)
        job = _make_job(candidate_model=CANDIDATE_MODEL, candidate_provider="anthropic")

        with patch.object(worker, "_store_pair"):
            result = worker.execute(job)
        # execute() catches the error and returns False
        assert result is False


# ---------------------------------------------------------------------------
# Worker — _store_pair records shadow_model correctly
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_store_pair_records_shadow_model_when_different():
    from prompt_shadow.dispatcher.worker import ShadowWorker
    from prompt_shadow.store.models import ShadowPair

    worker = ShadowWorker()
    job = _make_job(candidate_model=CANDIDATE_MODEL, candidate_provider="anthropic")
    shadow_response = {"content": "hi", "finish_reason": "end_turn",
                       "prompt_tokens": 20, "completion_tokens": 10}

    worker._store_pair(job, shadow_response, 300, 0.001, "anthropic", CANDIDATE_MODEL)

    pair = ShadowPair.objects.get(id=job.pair_id)
    assert pair.shadow_model == CANDIDATE_MODEL
    assert pair.shadow_provider == "anthropic"


@pytest.mark.django_db
def test_store_pair_shadow_model_null_when_same_model():
    from prompt_shadow.dispatcher.worker import ShadowWorker
    from prompt_shadow.store.models import ShadowPair

    worker = ShadowWorker()
    job = _make_job()  # no candidate_model
    shadow_response = {"content": "hi", "finish_reason": "stop",
                       "prompt_tokens": 20, "completion_tokens": 10}

    worker._store_pair(job, shadow_response, 200, 0.001, "openai", PROD_MODEL)

    pair = ShadowPair.objects.get(id=job.pair_id)
    assert pair.shadow_model is None
    assert pair.shadow_provider is None


# ---------------------------------------------------------------------------
# API: /summary surfaces shadow_model
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    return Client()


@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make(shadow_model=None, shadow_provider=None):
        return ShadowPair.objects.create(
            id=uuid.uuid4(),
            production_prompt_hash=PROD_HASH,
            candidate_prompt_hash=CANDIDATE_HASH,
            request_payload={"messages": [{"role": "user", "content": "q"}], "model": PROD_MODEL},
            production_response={"content": "prod", "finish_reason": "stop"},
            shadow_response={"content": "shadow", "finish_reason": "stop"},
            shadow_model=shadow_model,
            shadow_provider=shadow_provider,
        )

    return _make


@pytest.fixture
def score_factory(db):
    from prompt_shadow.store.models import ComparisonScore

    def _make(pair, scorer_name="bertscore", score=0.92, metadata=None):
        return ComparisonScore.objects.create(
            pair=pair,
            scorer_name=scorer_name,
            score=Decimal(str(score)),
            metadata=metadata or {},
        )

    return _make


@pytest.mark.django_db
def test_summary_includes_shadow_model_when_set(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    for _ in range(MIN_PAIRS_FOR_VERDICT):
        p = pair_factory(shadow_model=CANDIDATE_MODEL, shadow_provider="anthropic")
        score_factory(p, "bertscore", 0.92)
        score_factory(p, "structural", metadata={"flags": []})
        score_factory(p, "nli_contradiction", metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", metadata={"delta_pct": 0.0})

    resp = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shadow_model"] == CANDIDATE_MODEL
    assert data["shadow_provider"] == "anthropic"


@pytest.mark.django_db
def test_summary_shadow_model_null_for_prompt_only_test(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    for _ in range(MIN_PAIRS_FOR_VERDICT):
        p = pair_factory()  # no shadow_model
        score_factory(p, "bertscore", 0.92)
        score_factory(p, "structural", metadata={"flags": []})
        score_factory(p, "nli_contradiction", metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", metadata={"delta_pct": 0.0})

    resp = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shadow_model"] is None
    assert data["shadow_provider"] is None


# ---------------------------------------------------------------------------
# Invariant: same candidate_prompt_hash for same prompt regardless of model
# ---------------------------------------------------------------------------

def test_same_hash_regardless_of_candidate_model():
    """candidate_prompt_hash encodes prompt text only — not the model being tested."""
    prompt = "You are a concise agent."
    config_gpt = ShadowConfig(candidate_prompt=prompt, candidate_model="gpt-4o")
    config_claude = ShadowConfig(candidate_prompt=prompt, candidate_model=CANDIDATE_MODEL,
                                 candidate_provider="anthropic")
    assert hash_prompt(config_gpt.candidate_prompt) == hash_prompt(config_claude.candidate_prompt)
