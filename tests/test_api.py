from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from django.test import Client

from prompt_shadow.interceptor.prompt_substitution import hash_prompt


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CANDIDATE_HASH = hash_prompt("You are a concise support agent. Answer in 2-3 sentences.")
OTHER_HASH = hash_prompt("You are a different candidate prompt.")



@pytest.fixture
def client():
    return Client()


@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make(**overrides):
        defaults = dict(
            id=uuid.uuid4(),
            production_prompt_hash="prod-hash",
            candidate_prompt_hash=CANDIDATE_HASH,
            request_payload={
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "What is your refund policy?"},
                ],
                "model": "gpt-4o",
            },
            production_response={"content": "Refunds take 3-5 days.", "finish_reason": "stop"},
            shadow_response={"content": "Your refund arrives in 3-5 business days.", "finish_reason": "stop"},
            production_latency_ms=200,
            shadow_latency_ms=250,
            production_prompt_tokens=50,
            production_completion_tokens=10,
            shadow_prompt_tokens=52,
            shadow_completion_tokens=12,
            production_cost_usd=Decimal("0.000150"),
            shadow_cost_usd=Decimal("0.000160"),
        )
        defaults.update(overrides)
        return ShadowPair.objects.create(**defaults)

    return _make


@pytest.fixture
def score_factory(db):
    from prompt_shadow.store.models import ComparisonScore

    def _make(pair, scorer_name, score=0.92, tier=1, metadata=None):
        return ComparisonScore.objects.create(
            pair=pair,
            scorer_name=scorer_name,
            score=Decimal(str(score)),
            tier=tier,
            metadata=metadata or {},
        )

    return _make


@pytest.fixture
def populated_db(pair_factory, score_factory):
    """Create 50 pairs (MIN_PAIRS_FOR_VERDICT) with full scores for CANDIDATE_HASH.

    50 is the minimum required for a verdict other than INSUFFICIENT_DATA.
    """
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    pairs = [pair_factory() for _ in range(MIN_PAIRS_FOR_VERDICT)]
    for pair in pairs:
        score_factory(pair, "structural", 1.0, metadata={
            "flags": [], "length_ratio": 1.1, "format_break": False,
            "refusal_mismatch": False, "language_match": True,
        })
        score_factory(pair, "bertscore", 0.93, metadata={
            "flags": [], "f1": 0.93, "precision": 0.94, "recall": 0.92,
        })
        score_factory(pair, "nli_contradiction", 0.95, metadata={
            "flags": [], "has_contradiction": False, "max_contradiction_score": 0.05,
        })
        score_factory(pair, "cost_delta", 1.0, metadata={
            "flags": [], "delta_usd": 0.00001, "delta_pct": 6.7,
        })
    return pairs


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_summary_missing_param(client):
    resp = client.get("/summary")
    assert resp.status_code == 400

@pytest.mark.django_db
def test_summary_not_found(client):
    resp = client.get("/summary?candidate_hash=nonexistent")
    assert resp.status_code == 404

@pytest.mark.django_db
def test_summary_safe_verdict(client, populated_db):
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    resp = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "SAFE"
    assert data["total_pairs"] == MIN_PAIRS_FOR_VERDICT
    assert "metrics" in data
    assert data["metrics"]["avg_bertscore_f1"] > 0.88

@pytest.mark.django_db
def test_summary_unsafe_verdict(client, pair_factory, score_factory):
    """200 pairs, 100% refusal mismatch rate → highly significant → UNSAFE."""
    for _ in range(200):
        pair = pair_factory()
        score_factory(pair, "structural", 0.5, metadata={
            "flags": ["refusal_mismatch"],
            "refusal_mismatch": True,
            "format_break": False,
        })
        score_factory(pair, "bertscore", 0.5, metadata={"flags": [], "f1": 0.5})
        score_factory(pair, "nli_contradiction", 0.5, metadata={"has_contradiction": False})
        score_factory(pair, "cost_delta", 1.0, metadata={"delta_usd": 0.0, "delta_pct": 0.0})

    resp = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    assert resp.json()["verdict"] == "UNSAFE"

@pytest.mark.django_db
def test_summary_fields_present(client, populated_db):
    data = client.get(f"/summary?candidate_hash={CANDIDATE_HASH}").json()
    assert "candidate_prompt_hash" in data
    assert "verdict" in data
    assert "total_pairs" in data
    assert "scored_pairs" in data
    assert "significance_note" in data
    assert "metrics" in data
    for key in ["avg_bertscore_f1", "contradiction_rate", "format_regression_rate",
                "refusal_mismatch_rate", "judge_regression_rate", "avg_cost_delta_pct"]:
        assert key in data["metrics"]
    # Significance block present for all rate metrics
    sig = data["metrics"]["significance"]
    for metric in ["contradiction_rate", "format_regression_rate",
                   "refusal_mismatch_rate", "judge_regression_rate"]:
        assert metric in sig
        assert "ci_lower" in sig[metric]
        assert "is_significant" in sig[metric]


# ---------------------------------------------------------------------------
# Divergence
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_divergence_missing_param(client):
    assert client.get("/divergence").status_code == 400

@pytest.mark.django_db
def test_divergence_returns_low_bertscore_pairs(client, pair_factory, score_factory):
    low_pair = pair_factory()
    high_pair = pair_factory()
    score_factory(low_pair, "bertscore", 0.70, metadata={"f1": 0.70, "flags": ["semantic_drift"]})
    score_factory(high_pair, "bertscore", 0.95, metadata={"f1": 0.95, "flags": []})

    resp = client.get(f"/divergence?candidate_hash={CANDIDATE_HASH}&threshold=0.85")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["pairs"][0]["bertscore_f1"] == pytest.approx(0.70, abs=0.01)

@pytest.mark.django_db
def test_divergence_default_threshold(client, pair_factory, score_factory):
    pair = pair_factory()
    score_factory(pair, "bertscore", 0.80, metadata={"f1": 0.80, "flags": []})
    resp = client.get(f"/divergence?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    assert resp.json()["threshold"] == 0.85


# ---------------------------------------------------------------------------
# Cost projection
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_cost_projection_missing_param(client):
    assert client.get("/cost-projection").status_code == 400

@pytest.mark.django_db
def test_cost_projection_not_found(client):
    assert client.get("/cost-projection?candidate_hash=no-data").status_code == 404

@pytest.mark.django_db
def test_cost_projection_returns_delta(client, pair_factory, score_factory):
    for _ in range(3):
        p = pair_factory()
        score_factory(p, "cost_delta", 1.0, metadata={"delta_usd": -0.0001, "delta_pct": -5.0})

    resp = client.get(f"/cost-projection?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["avg_delta_pct"] == pytest.approx(-5.0)
    assert data["projected_monthly_delta_usd"] < 0  # candidate is cheaper


# ---------------------------------------------------------------------------
# Pairs list and detail
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_pairs_list_missing_param(client):
    assert client.get("/pairs").status_code == 400

@pytest.mark.django_db
def test_pairs_list_paginated(client, populated_db):
    resp = client.get(f"/pairs?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    from prompt_shadow.comparison.significance import MIN_PAIRS_FOR_VERDICT
    assert data["count"] == MIN_PAIRS_FOR_VERDICT
    assert len(data["results"]) == min(MIN_PAIRS_FOR_VERDICT, 50)  # default page size

@pytest.mark.django_db
def test_pair_detail(client, populated_db):
    pair_id = str(populated_db[0].id)
    resp = client.get(f"/pairs/{pair_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == pair_id
    assert "scores" in data
    assert len(data["scores"]) == 4  # structural + bertscore + nli + cost

@pytest.mark.django_db
def test_pair_detail_not_found(client):
    assert client.get(f"/pairs/{uuid.uuid4()}").status_code == 404


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_session_pairs_not_found(client):
    assert client.get("/sessions/nonexistent-session/pairs").status_code == 404

@pytest.mark.django_db
def test_session_pairs_ordered_by_turn(client, pair_factory):
    sid = "session-xyz"
    for turn in [2, 0, 1]:
        pair_factory(session_id=sid, turn_index=turn)

    resp = client.get(f"/sessions/{sid}/pairs")
    assert resp.status_code == 200
    data = resp.json()
    assert data["turn_count"] == 3
    turns = [p["turn_index"] for p in data["pairs"]]
    assert turns == [0, 1, 2]


# ---------------------------------------------------------------------------
# Format regressions
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_format_regressions_missing_param(client):
    assert client.get("/format-regressions").status_code == 400

@pytest.mark.django_db
def test_format_regressions_returns_flagged_pairs(client, pair_factory, score_factory):
    broken = pair_factory()
    clean = pair_factory()
    score_factory(broken, "structural", 0.5, metadata={"flags": ["format_break"], "format_break": True})
    score_factory(clean, "structural", 1.0, metadata={"flags": [], "format_break": False})

    resp = client.get(f"/format-regressions?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert "format_break" in data["pairs"][0]["flags"]


# ---------------------------------------------------------------------------
# Prometheus metrics endpoint
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_metrics_endpoint_returns_text(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp["Content-Type"]


# ---------------------------------------------------------------------------
# Drift view per-bucket DB queries
# ---------------------------------------------------------------------------

class TestDriftDbBucketing:
    @pytest.mark.django_db
    def test_drift_returns_n_buckets(self):
        from prompt_shadow.api.views.drift import _compute_drift

        result = _compute_drift("no-pairs-hash", timedelta(hours=24), n_buckets=6)
        assert len(result["data"]) == 6

    @pytest.mark.django_db
    def test_drift_empty_bucket_has_none_f1(self):
        from prompt_shadow.api.views.drift import _compute_drift

        result = _compute_drift("empty-hash", timedelta(hours=1), n_buckets=2)
        for bucket in result["data"]:
            assert bucket["avg_bertscore_f1"] is None
            assert bucket["pair_count"] == 0
            assert bucket["verdict"] == "INSUFFICIENT_DATA"

    @pytest.mark.django_db
    def test_drift_counts_pairs_in_correct_bucket(self):
        from prompt_shadow.api.views.drift import _compute_drift
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        now = datetime.now(tz=timezone.utc)
        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="drift_test",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        ShadowPair.objects.filter(id=pair.id).update(created_at=now - timedelta(minutes=30))
        ComparisonScore.objects.create(pair=pair, scorer_name="bertscore", score=0.95, metadata={"f1": 0.95})

        result = _compute_drift("drift_test", timedelta(hours=1), n_buckets=2)
        total_pairs = sum(b["pair_count"] for b in result["data"])
        assert total_pairs == 1

    @pytest.mark.django_db
    def test_drift_aggregates_contradiction_rate_in_db(self):
        from prompt_shadow.api.views.drift import _compute_drift
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        now = datetime.now(tz=timezone.utc)
        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="drift_contra",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        ShadowPair.objects.filter(id=pair.id).update(created_at=now - timedelta(minutes=5))
        ComparisonScore.objects.create(
            pair=pair, scorer_name="nli_contradiction", score=0.1,
            metadata={"has_contradiction": True},
        )

        result = _compute_drift("drift_contra", timedelta(hours=1), n_buckets=1)
        assert result["data"][0]["contradiction_rate"] == pytest.approx(1.0)
