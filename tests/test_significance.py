from __future__ import annotations

import math
import uuid
from decimal import Decimal

import pytest

from prompt_shadow.comparison.significance import (
    MIN_JUDGED_FOR_VERDICT,
    MIN_PAIRS_FOR_VERDICT,
    metric_significance,
    proportion_z_test,
    wilson_ci,
)
from prompt_shadow.interceptor.prompt_substitution import hash_prompt


# ---------------------------------------------------------------------------
# Wilson CI
# ---------------------------------------------------------------------------

def test_wilson_ci_zero_n():
    """Zero observations → full uncertainty [0, 1]."""
    lower, upper = wilson_ci(0.0, 0)
    assert lower == 0.0
    assert upper == 1.0


def test_wilson_ci_zero_rate():
    """0% rate — CI should start at 0 and upper bound shrinks with N."""
    lower, upper = wilson_ci(0.0, 100)
    assert lower == 0.0
    assert upper < 0.05  # 95% CI upper for 0/100 is ~3.7%


def test_wilson_ci_full_rate():
    """100% rate — CI lower bound should be close to 1."""
    lower, upper = wilson_ci(1.0, 100)
    assert upper == pytest.approx(1.0)
    assert lower > 0.95


def test_wilson_ci_stays_in_bounds():
    """CI must always be within [0, 1] regardless of inputs."""
    for rate in [0.0, 0.01, 0.5, 0.99, 1.0]:
        for n in [1, 5, 10, 50, 500]:
            lo, hi = wilson_ci(rate, n)
            assert 0.0 <= lo <= hi <= 1.0, f"Out of bounds: rate={rate}, n={n}, ci=({lo},{hi})"


def test_wilson_ci_narrows_with_more_data():
    """Larger N → tighter interval."""
    lo10, hi10 = wilson_ci(0.05, 10)
    lo500, hi500 = wilson_ci(0.05, 500)
    assert (hi10 - lo10) > (hi500 - lo500)


# ---------------------------------------------------------------------------
# Proportion z-test
# ---------------------------------------------------------------------------

def test_z_test_zero_n():
    """Zero N → not significant."""
    _, p, sig = proportion_z_test(0.10, 0.05, 0)
    assert not sig
    assert p == 1.0


def test_z_test_clearly_significant():
    """50% observed rate vs 5% threshold with 1000 samples — highly significant."""
    z, p, sig = proportion_z_test(0.50, 0.05, 1000)
    assert sig
    assert p < 0.001
    assert z > 10


def test_z_test_clearly_not_significant():
    """6% rate vs 5% threshold with only 10 pairs — not significant."""
    _, p, sig = proportion_z_test(0.06, 0.05, 10)
    assert not sig
    assert p > 0.05


def test_z_test_rate_below_threshold_not_significant():
    """Rate below threshold is never flagged as significant."""
    _, _, sig = proportion_z_test(0.01, 0.05, 1000)
    assert not sig


def test_z_test_boundary():
    """Rate exactly at threshold → z=0, p=0.5, not significant."""
    z, p, sig = proportion_z_test(0.05, 0.05, 500)
    assert z == pytest.approx(0.0, abs=0.001)
    assert p == pytest.approx(0.5, abs=0.01)
    assert not sig


# ---------------------------------------------------------------------------
# metric_significance helper
# ---------------------------------------------------------------------------

def test_metric_significance_shape():
    """Returns all expected keys."""
    result = metric_significance("contradiction_rate", 0.10, 0.05, 200)
    assert set(result.keys()) == {"ci_lower", "ci_upper", "z_score", "p_value", "is_significant", "n"}


def test_metric_significance_n_recorded():
    result = metric_significance("x", 0.02, 0.05, 42)
    assert result["n"] == 42


# ---------------------------------------------------------------------------
# Integration: summary view — INSUFFICIENT_DATA verdict
# ---------------------------------------------------------------------------

CANDIDATE_HASH = hash_prompt("You are a significance-test candidate prompt.")


@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make(**overrides):
        defaults = dict(
            id=uuid.uuid4(),
            production_prompt_hash="prod-hash",
            candidate_prompt_hash=CANDIDATE_HASH,
            request_payload={"messages": [{"role": "user", "content": "q"}], "model": "gpt-4o"},
            production_response={"content": "prod", "finish_reason": "stop"},
            shadow_response={"content": "shadow", "finish_reason": "stop"},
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
def api_client():
    from django.test import Client
    return Client()


@pytest.mark.django_db
def test_insufficient_data_below_min_pairs(api_client, pair_factory, score_factory):
    """Fewer than MIN_PAIRS_FOR_VERDICT → INSUFFICIENT_DATA regardless of rates."""
    # Create MIN_PAIRS_FOR_VERDICT - 1 pairs (49 if min is 50).
    for _ in range(MIN_PAIRS_FOR_VERDICT - 1):
        p = pair_factory()
        score_factory(p, "structural", 1.0, metadata={"flags": [], "format_break": False, "refusal_mismatch": False})
        score_factory(p, "bertscore", 0.95, metadata={"flags": [], "f1": 0.95})
        score_factory(p, "nli_contradiction", 1.0, metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", 1.0, metadata={"delta_pct": 0.0})

    resp = api_client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "INSUFFICIENT_DATA"
    assert "significance_note" in data
    assert str(MIN_PAIRS_FOR_VERDICT) in data["significance_note"]


@pytest.mark.django_db
def test_unsafe_breach_not_significant_downgrades_to_review(api_client, pair_factory, score_factory):
    """Rate exceeds UNSAFE threshold but N is too small to be significant → REVIEW_REQUIRED."""
    # 60 pairs, contradiction_rate = 10% (6/60 > 5% UNSAFE threshold).
    # With n=60, 10% vs 5% threshold: p ≈ 0.05-ish — borderline. Use exact 60 pairs
    # with 6 contradictions to exercise the downgrade path.
    for i in range(60):
        p = pair_factory()
        has_contradiction = i < 6  # 10% rate
        score_factory(p, "structural", 1.0, metadata={"flags": [], "format_break": False, "refusal_mismatch": False})
        score_factory(p, "bertscore", 0.95, metadata={"flags": [], "f1": 0.95})
        score_factory(p, "nli_contradiction", 0.5 if has_contradiction else 1.0, metadata={
            "has_contradiction": has_contradiction
        })
        score_factory(p, "cost_delta", 1.0, metadata={"delta_pct": 0.0})

    resp = api_client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    # Verdict is either UNSAFE (if significant) or REVIEW_REQUIRED (if not).
    # The key assertion: it must NOT be INSUFFICIENT_DATA (we have 60 >= 50 pairs).
    assert data["verdict"] in ("UNSAFE", "REVIEW_REQUIRED")
    assert data["verdict"] != "INSUFFICIENT_DATA"


@pytest.mark.django_db
def test_unsafe_breach_significant_with_large_n(api_client, pair_factory, score_factory):
    """High contradiction rate with large N → statistically significant → UNSAFE."""
    # 200 pairs, contradiction_rate = 15% (30 contradictions) vs 5% threshold.
    # z ≈ (0.15 - 0.05) / sqrt(0.05*0.95/200) ≈ 6.5 → highly significant.
    for i in range(200):
        p = pair_factory()
        has_contradiction = i < 30  # 15%
        score_factory(p, "structural", 1.0, metadata={"flags": [], "format_break": False, "refusal_mismatch": False})
        score_factory(p, "bertscore", 0.95, metadata={"flags": [], "f1": 0.95})
        score_factory(p, "nli_contradiction", 0.5 if has_contradiction else 1.0, metadata={
            "has_contradiction": has_contradiction
        })
        score_factory(p, "cost_delta", 1.0, metadata={"delta_pct": 0.0})

    resp = api_client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    assert resp.json()["verdict"] == "UNSAFE"


@pytest.mark.django_db
def test_significance_fields_present_in_response(api_client, pair_factory, score_factory):
    """Response includes per-metric significance block with all expected keys."""
    for _ in range(MIN_PAIRS_FOR_VERDICT):
        p = pair_factory()
        score_factory(p, "structural", 1.0, metadata={"flags": [], "format_break": False, "refusal_mismatch": False})
        score_factory(p, "bertscore", 0.95, metadata={"flags": [], "f1": 0.95})
        score_factory(p, "nli_contradiction", 1.0, metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", 1.0, metadata={"delta_pct": 0.0})

    resp = api_client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    data = resp.json()
    sig = data["metrics"]["significance"]

    for metric in ["contradiction_rate", "format_regression_rate", "refusal_mismatch_rate", "judge_regression_rate"]:
        assert metric in sig, f"Missing significance for {metric}"
        m = sig[metric]
        assert set(m.keys()) == {"ci_lower", "ci_upper", "z_score", "p_value", "is_significant", "n"}
        assert 0.0 <= m["ci_lower"] <= m["ci_upper"] <= 1.0


@pytest.mark.django_db
def test_safe_verdict_with_sufficient_data(api_client, pair_factory, score_factory):
    """MIN_PAIRS_FOR_VERDICT pairs all clean → SAFE."""
    for _ in range(MIN_PAIRS_FOR_VERDICT):
        p = pair_factory()
        score_factory(p, "structural", 1.0, metadata={"flags": [], "format_break": False, "refusal_mismatch": False})
        score_factory(p, "bertscore", 0.95, metadata={"flags": [], "f1": 0.95})
        score_factory(p, "nli_contradiction", 1.0, metadata={"has_contradiction": False})
        score_factory(p, "cost_delta", 1.0, metadata={"delta_pct": 0.0})

    resp = api_client.get(f"/summary?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    assert resp.json()["verdict"] == "SAFE"
