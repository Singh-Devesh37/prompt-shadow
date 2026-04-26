from __future__ import annotations

import uuid
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from django.test import Client
from django.utils import timezone

from prompt_shadow.interceptor.prompt_substitution import hash_prompt

CANDIDATE_HASH = hash_prompt("You are the deploy-decision candidate.")
PROD_HASH = hash_prompt("You are the production prompt.")
PROD_MODEL = "gpt-4o"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    return Client()


@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make():
        return ShadowPair.objects.create(
            id=uuid.uuid4(),
            production_prompt_hash=PROD_HASH,
            candidate_prompt_hash=CANDIDATE_HASH,
            request_payload={"messages": [], "model": PROD_MODEL},
            production_response={"content": "prod", "finish_reason": "stop"},
            shadow_response={"content": "shadow", "finish_reason": "stop"},
        )

    return _make


@pytest.fixture
def score_factory(db):
    from prompt_shadow.store.models import ComparisonScore

    def _make(pair, scorer_name="bertscore", score=0.92, metadata=None):
        return ComparisonScore.objects.create(
            pair=pair,
            scorer_name=scorer_name,
            score=Decimal(str(score)) if score is not None else None,
            metadata=metadata or {},
        )

    return _make


def _populate(pair_factory, score_factory, n, f1=0.92, contradiction=False, format_break=False):
    """Create n pairs with consistent scores."""
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    total = max(n, MIN_PAIRS_FOR_VERDICT)
    for _ in range(total):
        p = pair_factory()
        score_factory(p, "bertscore", f1)
        score_factory(p, "structural", metadata={"flags": ["format_break"] if format_break else []})
        score_factory(p, "nli_contradiction", metadata={"has_contradiction": contradiction})
        score_factory(p, "cost_delta", metadata={"delta_pct": 5.0})
    return total


# ---------------------------------------------------------------------------
# Readiness block in /summary
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_summary_includes_readiness_block(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    _populate(pair_factory, score_factory, MIN_PAIRS_FOR_VERDICT)

    resp = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()

    assert "readiness" in data
    r = data["readiness"]
    assert r["pairs_collected"] >= MIN_PAIRS_FOR_VERDICT
    assert r["pairs_needed_for_verdict"] == MIN_PAIRS_FOR_VERDICT
    assert r["is_verdict_ready"] is True
    assert isinstance(r["traffic_rate_per_hour"], float)
    assert r["eta_verdict_hours"] == 0.0  # already past threshold


@pytest.mark.django_db
def test_readiness_eta_zero_when_target_reached(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_HIGH_CONFIDENCE
    _populate(pair_factory, score_factory, MIN_PAIRS_HIGH_CONFIDENCE)

    resp = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    data = resp.json()
    assert data["readiness"]["eta_confidence_hours"] == 0.0


# ---------------------------------------------------------------------------
# GET /deploy-ready
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_deploy_ready_returns_ready_for_safe_data(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_HIGH_CONFIDENCE
    _populate(pair_factory, score_factory, MIN_PAIRS_HIGH_CONFIDENCE, f1=0.95)

    resp = client.get(f"/deploy-ready?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"] == "READY"
    assert all(item["passed"] for item in data["checklist"])


@pytest.mark.django_db
def test_deploy_ready_not_ready_when_format_regression(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_HIGH_CONFIDENCE
    _populate(pair_factory, score_factory, MIN_PAIRS_HIGH_CONFIDENCE, f1=0.95, format_break=True)

    resp = client.get(f"/deploy-ready?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall"] == "NOT_READY"
    fr_check = next(c for c in data["checklist"] if c["check"] == "no_format_regressions")
    assert fr_check["passed"] is False


@pytest.mark.django_db
def test_deploy_ready_needs_more_data_when_few_pairs(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    # Only enough for verdict, not for high confidence
    for _ in range(MIN_PAIRS_FOR_VERDICT):
        p = pair_factory()
        score_factory(p, "bertscore", 0.95)
        score_factory(p, "structural", metadata={"flags": []})
        score_factory(p, "nli_contradiction", metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", metadata={"delta_pct": 0.0})

    resp = client.get(f"/deploy-ready?candidate_hash={CANDIDATE_HASH}")
    data = resp.json()
    # verdict is ready but not high confidence → NEEDS_MORE_DATA
    assert data["overall"] == "NEEDS_MORE_DATA"
    sufficient_check = next(c for c in data["checklist"] if c["check"] == "sufficient_data")
    assert sufficient_check["passed"] is False


@pytest.mark.django_db
def test_deploy_ready_missing_hash():
    c = Client()
    resp = c.get("/deploy-ready")
    assert resp.status_code == 400


@pytest.mark.django_db
def test_deploy_ready_unknown_hash():
    c = Client()
    resp = c.get(f"/deploy-ready?candidate_hash={hash_prompt('no pairs ever')}")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /regression-summary
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_regression_summary_no_failures(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    _populate(pair_factory, score_factory, MIN_PAIRS_FOR_VERDICT, f1=0.95)

    resp = client.get(f"/regression-summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["failing_metrics"] == []
    assert data["examples"] == []


@pytest.mark.django_db
def test_regression_summary_shows_format_regressions(client, pair_factory, score_factory):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    _populate(pair_factory, score_factory, MIN_PAIRS_FOR_VERDICT, f1=0.95, format_break=True)

    resp = client.get(f"/regression-summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()

    metrics_names = [m["metric"] for m in data["failing_metrics"]]
    assert "format_regression_rate" in metrics_names

    for ex in data["examples"]:
        assert "pair_id" in ex
        assert "metric" in ex
        assert "production_content" in ex
        assert "candidate_content" in ex


@pytest.mark.django_db
def test_regression_summary_missing_hash():
    c = Client()
    resp = c.get("/regression-summary")
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Candidates: pause / resume / status
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_candidate_status_returns_active_by_default():
    c = Client()
    resp = c.get(f"/candidates/{CANDIDATE_HASH}/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_paused"] is False
    assert data["paused_at"] is None


@pytest.mark.django_db
def test_candidate_pause_sets_is_paused():
    c = Client()
    resp = c.post(
        f"/candidates/{CANDIDATE_HASH}/pause",
        data='{"reason": "high contradiction rate"}',
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_paused"] is True
    assert data["pause_reason"] == "high contradiction rate"
    assert data["paused_at"] is not None


@pytest.mark.django_db
def test_candidate_pause_is_idempotent():
    c = Client()
    c.post(f"/candidates/{CANDIDATE_HASH}/pause", content_type="application/json")
    c.post(f"/candidates/{CANDIDATE_HASH}/pause", content_type="application/json")
    resp = c.get(f"/candidates/{CANDIDATE_HASH}/status")
    assert resp.json()["is_paused"] is True


@pytest.mark.django_db
def test_candidate_resume_clears_pause():
    c = Client()
    c.post(f"/candidates/{CANDIDATE_HASH}/pause", content_type="application/json")
    resp = c.post(f"/candidates/{CANDIDATE_HASH}/resume", content_type="application/json")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_paused"] is False
    assert data["paused_at"] is None


@pytest.mark.django_db
def test_candidate_resume_is_idempotent():
    c = Client()
    # Never paused — resume should still return 200
    resp = c.post(f"/candidates/{CANDIDATE_HASH}/resume", content_type="application/json")
    assert resp.status_code == 200
    assert resp.json()["is_paused"] is False


# ---------------------------------------------------------------------------
# Worker pause gate
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_worker_skips_paused_candidate():
    import uuid as _uuid
    from unittest.mock import MagicMock, patch

    from prompt_shadow.dispatcher.shadow_job import ShadowJob
    from prompt_shadow.dispatcher.worker import ShadowWorker
    from prompt_shadow.store.models import CandidateConfig

    CandidateConfig.objects.update_or_create(
        candidate_prompt_hash=CANDIDATE_HASH,
        defaults={"is_paused": True},
    )

    job = ShadowJob(
        pair_id=str(_uuid.uuid4()),
        model=PROD_MODEL,
        provider="openai",
        messages=[{"role": "user", "content": "hi"}],
        candidate_prompt="be concise",
        production_prompt_hash=PROD_HASH,
        candidate_prompt_hash=CANDIDATE_HASH,
        production_response={"content": "ok", "finish_reason": "stop"},
        production_latency_ms=100,
        production_prompt_tokens=10,
        production_completion_tokens=5,
    )

    openai_client = MagicMock()
    worker = ShadowWorker(openai_client=openai_client, sample_rate=1.0)
    result = worker.execute(job)

    assert result is False
    openai_client.chat.completions.create.assert_not_called()


@pytest.mark.django_db
def test_worker_runs_when_candidate_not_paused():
    import uuid as _uuid

    from prompt_shadow.dispatcher.shadow_job import ShadowJob
    from prompt_shadow.dispatcher.worker import ShadowWorker
    from prompt_shadow.store.models import CandidateConfig

    CandidateConfig.objects.update_or_create(
        candidate_prompt_hash=CANDIDATE_HASH,
        defaults={"is_paused": False},
    )

    openai_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = "shadow"
    mock_resp.choices[0].finish_reason = "stop"
    mock_resp.model = PROD_MODEL
    mock_resp.usage.prompt_tokens = 10
    mock_resp.usage.completion_tokens = 5
    openai_client.chat.completions.create.return_value = mock_resp

    job = ShadowJob(
        pair_id=str(_uuid.uuid4()),
        model=PROD_MODEL,
        provider="openai",
        messages=[{"role": "user", "content": "hi"}],
        candidate_prompt="be concise",
        production_prompt_hash=PROD_HASH,
        candidate_prompt_hash=CANDIDATE_HASH,
        production_response={"content": "ok", "finish_reason": "stop"},
        production_latency_ms=100,
        production_prompt_tokens=10,
        production_completion_tokens=5,
    )

    worker = ShadowWorker(openai_client=openai_client, sample_rate=1.0)
    with patch.object(worker, "_store_pair"):
        result = worker.execute(job)

    assert result is True
    openai_client.chat.completions.create.assert_called_once()


# ---------------------------------------------------------------------------
# MIN_PAIRS_HIGH_CONFIDENCE constant
# ---------------------------------------------------------------------------

def test_min_pairs_high_confidence_is_200():
    from prompt_shadow.comparison.significance import MIN_PAIRS_HIGH_CONFIDENCE
    assert MIN_PAIRS_HIGH_CONFIDENCE == 200
