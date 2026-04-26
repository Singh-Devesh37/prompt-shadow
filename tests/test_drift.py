from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from django.test import Client

from prompt_shadow.interceptor.prompt_substitution import hash_prompt

CANDIDATE_HASH = hash_prompt("You are a drift-test candidate prompt.")
PROD_HASH = hash_prompt("You are the production prompt for drift tests.")

NOW = datetime(2026, 4, 25, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def client():
    return Client()


@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make(created_at=None, candidate_hash=CANDIDATE_HASH, **overrides):
        defaults = dict(
            id=uuid.uuid4(),
            production_prompt_hash=PROD_HASH,
            candidate_prompt_hash=candidate_hash,
            request_payload={"messages": [{"role": "user", "content": "q"}], "model": "gpt-4o"},
            production_response={"content": "prod", "finish_reason": "stop"},
            shadow_response={"content": "shadow", "finish_reason": "stop"},
        )
        defaults.update(overrides)
        pair = ShadowPair(**defaults)
        pair.save()
        if created_at is not None:
            ShadowPair.objects.filter(pk=pair.pk).update(created_at=created_at)
            pair.created_at = created_at
        return pair

    return _make


@pytest.fixture
def score_factory(db):
    from prompt_shadow.store.models import ComparisonScore

    def _make(pair, scorer_name, score=0.92, metadata=None):
        return ComparisonScore.objects.create(
            pair=pair,
            scorer_name=scorer_name,
            score=Decimal(str(score)),
            metadata=metadata or {},
        )

    return _make


# ---------------------------------------------------------------------------
# Unit: _parse_window
# ---------------------------------------------------------------------------

def test_parse_window_hours():
    from prompt_shadow.api.views.drift import _parse_window
    assert _parse_window("24h") == timedelta(hours=24)


def test_parse_window_days():
    from prompt_shadow.api.views.drift import _parse_window
    assert _parse_window("7d") == timedelta(days=7)


def test_parse_window_minutes():
    from prompt_shadow.api.views.drift import _parse_window
    assert _parse_window("30m") == timedelta(minutes=30)


def test_parse_window_invalid_unit():
    from prompt_shadow.api.views.drift import _parse_window
    import pytest
    with pytest.raises(ValueError, match="window must end with"):
        _parse_window("24w")


def test_parse_window_non_numeric():
    from prompt_shadow.api.views.drift import _parse_window
    import pytest
    with pytest.raises(ValueError):
        _parse_window("xh")


def test_parse_window_zero():
    from prompt_shadow.api.views.drift import _parse_window
    import pytest
    with pytest.raises(ValueError, match="positive"):
        _parse_window("0h")


# ---------------------------------------------------------------------------
# Unit: _linear_trend
# ---------------------------------------------------------------------------

def test_linear_trend_degrading():
    from prompt_shadow.api.views.drift import _linear_trend
    values = [0.95, 0.90, 0.85, 0.80, 0.70]
    assert _linear_trend(values) == "degrading"


def test_linear_trend_improving():
    from prompt_shadow.api.views.drift import _linear_trend
    values = [0.70, 0.78, 0.85, 0.91, 0.95]
    assert _linear_trend(values) == "improving"


def test_linear_trend_stable():
    from prompt_shadow.api.views.drift import _linear_trend
    values = [0.92, 0.91, 0.92, 0.93, 0.92]
    assert _linear_trend(values) == "stable"


def test_linear_trend_single_value():
    from prompt_shadow.api.views.drift import _linear_trend
    assert _linear_trend([0.92]) == "stable"


def test_linear_trend_empty():
    from prompt_shadow.api.views.drift import _linear_trend
    assert _linear_trend([]) == "stable"


def test_linear_trend_all_none():
    from prompt_shadow.api.views.drift import _linear_trend
    assert _linear_trend([None, None, None]) == "stable"


def test_linear_trend_with_none_gaps():
    from prompt_shadow.api.views.drift import _linear_trend
    # None buckets are skipped; remaining trend should still be detected.
    values = [0.95, None, 0.80, None, 0.65]
    assert _linear_trend(values) == "degrading"


# ---------------------------------------------------------------------------
# Unit: _bucket_verdict
# ---------------------------------------------------------------------------

def test_bucket_verdict_insufficient_data():
    from prompt_shadow.api.views.drift import _bucket_verdict
    assert _bucket_verdict(0.0, 0.0, 0.92, pair_count=3) == "INSUFFICIENT_DATA"


def test_bucket_verdict_safe():
    from prompt_shadow.api.views.drift import _bucket_verdict
    assert _bucket_verdict(0.01, 0.00, 0.92, pair_count=10) == "SAFE"


def test_bucket_verdict_unsafe_contradiction():
    from prompt_shadow.api.views.drift import _bucket_verdict
    assert _bucket_verdict(0.10, 0.00, 0.92, pair_count=10) == "UNSAFE"


def test_bucket_verdict_review_required():
    from prompt_shadow.api.views.drift import _bucket_verdict
    # Between SAFE and UNSAFE thresholds.
    assert _bucket_verdict(0.03, 0.00, 0.92, pair_count=10) == "REVIEW_REQUIRED"


# ---------------------------------------------------------------------------
# API: basic contract
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_drift_missing_candidate_hash(client):
    resp = client.get("/drift")
    assert resp.status_code == 400
    assert "candidate_hash" in resp.json()["error"]


@pytest.mark.django_db
def test_drift_invalid_window(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=bad")
    assert resp.status_code == 400


@pytest.mark.django_db
def test_drift_invalid_buckets_param(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&buckets=abc")
    assert resp.status_code == 400


@pytest.mark.django_db
def test_drift_unknown_alias(client):
    resp = client.get("/drift?candidate_hash=not-an-alias")
    assert resp.status_code == 404


@pytest.mark.django_db
def test_drift_empty_window_returns_empty_buckets(client):
    """No pairs in range → all buckets have pair_count=0."""
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=1h&buckets=6")
    assert resp.status_code == 200
    data = resp.json()
    assert data["candidate_prompt_hash"] == CANDIDATE_HASH
    assert data["buckets"] == 6
    assert len(data["data"]) == 6
    assert all(b["pair_count"] == 0 for b in data["data"])
    assert data["trend"] == "stable"


@pytest.mark.django_db
def test_drift_response_shape(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h&buckets=12")
    assert resp.status_code == 200
    data = resp.json()
    assert "candidate_prompt_hash" in data
    assert "window" in data
    assert "buckets" in data
    assert "trend" in data
    assert "data" in data
    assert len(data["data"]) == 12
    bucket = data["data"][0]
    for key in ("bucket_start", "bucket_end", "pair_count", "avg_bertscore_f1",
                "contradiction_rate", "format_regression_rate", "verdict"):
        assert key in bucket, f"missing key: {key}"


# ---------------------------------------------------------------------------
# API: bucket assignment
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_pairs_assigned_to_correct_buckets(pair_factory, score_factory, client):
    """Pairs at T-20h, T-10h, T-1h end up in different buckets of a 24h window."""
    now = datetime.now(tz=timezone.utc)
    p_old = pair_factory(created_at=now - timedelta(hours=20))
    p_mid = pair_factory(created_at=now - timedelta(hours=10))
    p_new = pair_factory(created_at=now - timedelta(hours=1))

    for p in [p_old, p_mid, p_new]:
        score_factory(p, "bertscore", score=0.92, metadata={"f1": 0.92})
        score_factory(p, "structural", metadata={"flags": []})
        score_factory(p, "nli_contradiction", metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", metadata={"delta_pct": 0.0})

    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h&buckets=24")
    assert resp.status_code == 200
    data = resp.json()["data"]
    total_counted = sum(b["pair_count"] for b in data)
    assert total_counted == 3


@pytest.mark.django_db
def test_pairs_outside_window_not_counted(pair_factory, score_factory, client):
    """Pairs older than the window boundary must not appear in any bucket."""
    now = datetime.now(tz=timezone.utc)
    pair_factory(created_at=now - timedelta(hours=48))  # outside 24h window

    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h&buckets=12")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert all(b["pair_count"] == 0 for b in data)


# ---------------------------------------------------------------------------
# API: trend detection
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_trend_degrading_detected(pair_factory, score_factory, client):
    """High F1 in old buckets, low F1 in recent buckets → degrading."""
    now = datetime.now(tz=timezone.utc)

    # Old buckets: high F1
    for h in range(20, 13, -1):
        for _ in range(5):
            p = pair_factory(created_at=now - timedelta(hours=h))
            score_factory(p, "bertscore", score=0.95)
            score_factory(p, "structural", metadata={"flags": []})
            score_factory(p, "nli_contradiction", metadata={"has_contradiction": False})

    # Recent buckets: low F1
    for h in range(5, 0, -1):
        for _ in range(5):
            p = pair_factory(created_at=now - timedelta(hours=h))
            score_factory(p, "bertscore", score=0.60)
            score_factory(p, "structural", metadata={"flags": []})
            score_factory(p, "nli_contradiction", metadata={"has_contradiction": False})

    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h&buckets=12")
    assert resp.status_code == 200
    assert resp.json()["trend"] == "degrading"


# ---------------------------------------------------------------------------
# API: param bounds
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_buckets_below_min_clipped_to_2(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h&buckets=1")
    assert resp.status_code == 200
    assert resp.json()["buckets"] == 2


@pytest.mark.django_db
def test_buckets_above_max_clipped_to_100(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h&buckets=999")
    assert resp.status_code == 200
    assert resp.json()["buckets"] == 100


@pytest.mark.django_db
def test_default_buckets_is_12(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}&window=24h")
    assert resp.status_code == 200
    assert resp.json()["buckets"] == 12


@pytest.mark.django_db
def test_default_window_is_24h(client):
    from datetime import timedelta
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    assert resp.json()["window"] == str(timedelta(hours=24))


# ---------------------------------------------------------------------------
# API: alias resolution works with drift
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_drift_resolves_raw_hash(client):
    resp = client.get(f"/drift?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    assert resp.json()["candidate_prompt_hash"] == CANDIDATE_HASH


@pytest.mark.django_db
def test_drift_resolves_alias(client):
    from prompt_shadow.store.models import PromptAlias
    PromptAlias.objects.create(alias="drift-test", prompt_hash=CANDIDATE_HASH)
    resp = client.get("/drift?candidate_hash=drift-test")
    assert resp.status_code == 200
    assert resp.json()["candidate_prompt_hash"] == CANDIDATE_HASH
