from __future__ import annotations

import uuid
from decimal import Decimal
from unittest.mock import MagicMock, call, patch

import pytest
from django.test import Client
from django.utils import timezone

from prompt_shadow.interceptor.prompt_substitution import hash_prompt
from prompt_shadow.store.models import AlertRule, ShadowPair

CANDIDATE_HASH = hash_prompt("You are a concise support agent.")
WEBHOOK_URL = "https://example.com/hook"
SLACK_URL = "https://hooks.slack.com/services/T000/B000/XXXX"


@pytest.fixture
def client():
    return Client()


@pytest.fixture
def active_rule(db):
    return AlertRule.objects.create(
        candidate_prompt_hash=CANDIDATE_HASH,
        webhook_url=WEBHOOK_URL,
        channel="webhook",
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_alert_rule_defaults():
    rule = AlertRule.objects.create(
        candidate_prompt_hash=CANDIDATE_HASH,
        webhook_url=WEBHOOK_URL,
    )
    assert rule.channel == "webhook"
    assert rule.is_active is True
    assert rule.last_verdict is None
    assert rule.last_triggered_at is None


@pytest.mark.django_db
def test_alert_rule_str():
    rule = AlertRule(candidate_prompt_hash="a" * 64, webhook_url="https://x.com", channel="slack")
    assert "slack" in str(rule)
    assert "aaaaaaaaaaaa" in str(rule)


# ---------------------------------------------------------------------------
# dispatcher — unit tests (no real HTTP)
# ---------------------------------------------------------------------------

class TestDispatchAlert:
    def test_webhook_payload_structure(self):
        from prompt_shadow.alerting.dispatcher import _webhook_payload
        payload = _webhook_payload("abc" * 21 + "d", "SAFE", "UNSAFE")
        assert payload["event"] == "verdict_changed"
        assert payload["current_verdict"] == "UNSAFE"
        assert payload["previous_verdict"] == "SAFE"

    def test_slack_payload_has_text_key(self):
        from prompt_shadow.alerting.dispatcher import _slack_payload
        payload = _slack_payload("a" * 64, "REVIEW_REQUIRED", "UNSAFE")
        assert "text" in payload
        assert "UNSAFE" in payload["text"]

    def test_dispatch_posts_to_url(self):
        from prompt_shadow.alerting.dispatcher import dispatch_alert
        mock_resp = MagicMock(status_code=200)
        mock_resp.raise_for_status.return_value = None
        with patch("httpx.post", return_value=mock_resp) as mock_post:
            dispatch_alert(
                channel="webhook",
                webhook_url=WEBHOOK_URL,
                candidate_prompt_hash=CANDIDATE_HASH,
                previous_verdict="SAFE",
                current_verdict="UNSAFE",
            )
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        assert args[0] == WEBHOOK_URL
        assert kwargs["json"]["current_verdict"] == "UNSAFE"

    def test_dispatch_slack_uses_text_key(self):
        from prompt_shadow.alerting.dispatcher import dispatch_alert
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        with patch("httpx.post", return_value=mock_resp) as mock_post:
            dispatch_alert(
                channel="slack",
                webhook_url=SLACK_URL,
                candidate_prompt_hash=CANDIDATE_HASH,
                previous_verdict="SAFE",
                current_verdict="UNSAFE",
            )
        _, kwargs = mock_post.call_args
        assert "text" in kwargs["json"]

    def test_dispatch_retries_on_failure_then_swallows(self):
        from prompt_shadow.alerting.dispatcher import dispatch_alert
        with patch("httpx.post", side_effect=Exception("network error")) as mock_post:
            # Should not raise
            dispatch_alert(
                channel="webhook",
                webhook_url=WEBHOOK_URL,
                candidate_prompt_hash=CANDIDATE_HASH,
                previous_verdict="SAFE",
                current_verdict="UNSAFE",
            )
        assert mock_post.call_count == 2  # _RETRY_ATTEMPTS = 2

    def test_dispatch_succeeds_on_second_attempt(self):
        from prompt_shadow.alerting.dispatcher import dispatch_alert
        good_resp = MagicMock()
        good_resp.raise_for_status.return_value = None
        with patch("httpx.post", side_effect=[Exception("fail"), good_resp]) as mock_post:
            dispatch_alert(
                channel="webhook",
                webhook_url=WEBHOOK_URL,
                candidate_prompt_hash=CANDIDATE_HASH,
                previous_verdict="REVIEW_REQUIRED",
                current_verdict="UNSAFE",
            )
        assert mock_post.call_count == 2


# ---------------------------------------------------------------------------
# detector — unit tests
# ---------------------------------------------------------------------------

class TestDetector:
    def _make_rule(self, last_verdict=None, channel="webhook"):
        rule = MagicMock(spec=AlertRule)
        rule.id = 1
        rule.pk = 1
        rule.candidate_prompt_hash = CANDIDATE_HASH
        rule.webhook_url = WEBHOOK_URL
        rule.channel = channel
        rule.last_verdict = last_verdict
        rule.last_triggered_at = None
        rule.is_active = True
        return rule

    def test_first_run_sets_baseline_no_alert(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict=None)
        fake_data = {"verdict": "SAFE", "total_pairs": 100, "scored_pairs": 80, "metrics": {}}
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
            patch("prompt_shadow.store.models.AlertRule.objects") as mock_qs,
        ):
            mock_qs.filter.return_value.update.return_value = 1
            check_and_alert(rule)
        mock_dispatch.assert_not_called()

    def test_no_change_no_alert(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict="SAFE")
        fake_data = {"verdict": "SAFE"}
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
        ):
            check_and_alert(rule)
        mock_dispatch.assert_not_called()

    def test_worsening_verdict_fires_alert(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict="SAFE")
        fake_data = {"verdict": "UNSAFE"}
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
            patch("prompt_shadow.store.models.AlertRule.objects") as mock_qs,
        ):
            mock_qs.filter.return_value.update.return_value = 1
            check_and_alert(rule)
        mock_dispatch.assert_called_once_with(
            channel="webhook",
            webhook_url=WEBHOOK_URL,
            candidate_prompt_hash=CANDIDATE_HASH,
            previous_verdict="SAFE",
            current_verdict="UNSAFE",
        )

    def test_improvement_updates_record_no_alert(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict="UNSAFE")
        fake_data = {"verdict": "SAFE"}
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
            patch("prompt_shadow.store.models.AlertRule.objects") as mock_qs,
        ):
            mock_qs.filter.return_value.update.return_value = 1
            check_and_alert(rule)
        mock_dispatch.assert_not_called()

    def test_no_pairs_is_silent_noop(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict="SAFE")
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=None),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
        ):
            check_and_alert(rule)
        mock_dispatch.assert_not_called()

    def test_review_to_unsafe_fires_alert(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict="REVIEW_REQUIRED")
        fake_data = {"verdict": "UNSAFE"}
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
            patch("prompt_shadow.store.models.AlertRule.objects") as mock_qs,
        ):
            mock_qs.filter.return_value.update.return_value = 1
            check_and_alert(rule)
        mock_dispatch.assert_called_once()

    def test_safe_to_review_required_fires_alert(self):
        from prompt_shadow.alerting.detector import check_and_alert
        rule = self._make_rule(last_verdict="SAFE")
        fake_data = {"verdict": "REVIEW_REQUIRED"}
        with (
            patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
            patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
            patch("prompt_shadow.store.models.AlertRule.objects") as mock_qs,
        ):
            mock_qs.filter.return_value.update.return_value = 1
            check_and_alert(rule)
        mock_dispatch.assert_called_once()

    def test_run_check_cycle_skips_exceptions(self):
        from prompt_shadow.alerting.detector import run_check_cycle
        rule = self._make_rule()
        with (
            patch("prompt_shadow.store.models.AlertRule") as mock_model,
            patch("prompt_shadow.alerting.detector.check_and_alert", side_effect=RuntimeError("boom")),
        ):
            mock_model.objects.filter.return_value = [rule]
            count = run_check_cycle()
        assert count == 1  # rule evaluated even though it raised


# ---------------------------------------------------------------------------
# Management command
# ---------------------------------------------------------------------------

class TestRunAlertCheckerCommand:
    def test_once_flag_exits_after_one_cycle(self):
        from django.core.management import call_command
        from io import StringIO
        out = StringIO()
        with patch("prompt_shadow.alerting.detector.run_check_cycle", return_value=0) as mock_cycle:
            call_command("run_alert_checker", "--once", stdout=out)
        mock_cycle.assert_called_once()
        assert "Checked 0 rules" in out.getvalue()


# ---------------------------------------------------------------------------
# API: POST /alerts
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_create_alert_returns_201(client):
    resp = client.post(
        "/alerts",
        data={"candidate_prompt_hash": CANDIDATE_HASH, "webhook_url": WEBHOOK_URL, "channel": "webhook"},
        content_type="application/json",
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["candidate_prompt_hash"] == CANDIDATE_HASH
    assert data["channel"] == "webhook"
    assert data["is_active"] is True
    assert data["last_verdict"] is None


@pytest.mark.django_db
def test_create_alert_slack_channel(client):
    resp = client.post(
        "/alerts",
        data={"candidate_prompt_hash": CANDIDATE_HASH, "webhook_url": SLACK_URL, "channel": "slack"},
        content_type="application/json",
    )
    assert resp.status_code == 201
    assert resp.json()["channel"] == "slack"


@pytest.mark.django_db
def test_create_alert_missing_required_fields(client):
    resp = client.post("/alerts", data={}, content_type="application/json")
    assert resp.status_code == 400


@pytest.mark.django_db
def test_create_alert_invalid_channel(client):
    resp = client.post(
        "/alerts",
        data={
            "candidate_prompt_hash": CANDIDATE_HASH,
            "webhook_url": WEBHOOK_URL,
            "channel": "email",
        },
        content_type="application/json",
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# API: GET /alerts
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_list_alerts_empty(client):
    resp = client.get("/alerts")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.django_db
def test_list_alerts_returns_all(client, active_rule):
    AlertRule.objects.create(
        candidate_prompt_hash="b" * 64,
        webhook_url="https://other.com/hook",
    )
    resp = client.get("/alerts")
    assert resp.status_code == 200
    assert len(resp.json()) == 2


@pytest.mark.django_db
def test_list_alerts_filter_by_hash(client, active_rule):
    AlertRule.objects.create(candidate_prompt_hash="b" * 64, webhook_url="https://other.com")
    resp = client.get(f"/alerts?candidate_hash={CANDIDATE_HASH}")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["candidate_prompt_hash"] == CANDIDATE_HASH


# ---------------------------------------------------------------------------
# API: GET /alerts/<id>
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_get_alert_detail(client, active_rule):
    resp = client.get(f"/alerts/{active_rule.id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == active_rule.id


@pytest.mark.django_db
def test_get_alert_detail_not_found(client):
    resp = client.get("/alerts/99999")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# API: DELETE /alerts/<id>
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_delete_alert_returns_204(client, active_rule):
    resp = client.delete(f"/alerts/{active_rule.id}")
    assert resp.status_code == 204
    assert not AlertRule.objects.filter(pk=active_rule.id).exists()


@pytest.mark.django_db
def test_delete_alert_not_found(client):
    resp = client.delete("/alerts/99999")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Integration: end-to-end verdict change detection (DB)
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_first_run_sets_last_verdict_in_db():
    from prompt_shadow.alerting.detector import check_and_alert
    rule = AlertRule.objects.create(
        candidate_prompt_hash=CANDIDATE_HASH,
        webhook_url=WEBHOOK_URL,
    )
    fake_data = {"verdict": "SAFE"}
    with (
        patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
        patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
    ):
        check_and_alert(rule)

    rule.refresh_from_db()
    assert rule.last_verdict == "SAFE"
    mock_dispatch.assert_not_called()


@pytest.mark.django_db
def test_second_run_worsening_fires_and_updates_triggered_at():
    from prompt_shadow.alerting.detector import check_and_alert
    rule = AlertRule.objects.create(
        candidate_prompt_hash=CANDIDATE_HASH,
        webhook_url=WEBHOOK_URL,
        last_verdict="SAFE",
    )
    fake_data = {"verdict": "UNSAFE"}
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    with (
        patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
        patch("httpx.post", return_value=mock_resp),
    ):
        check_and_alert(rule)

    rule.refresh_from_db()
    assert rule.last_verdict == "UNSAFE"
    assert rule.last_triggered_at is not None


@pytest.mark.django_db
def test_improvement_does_not_update_triggered_at():
    from prompt_shadow.alerting.detector import check_and_alert
    original_time = timezone.now()
    rule = AlertRule.objects.create(
        candidate_prompt_hash=CANDIDATE_HASH,
        webhook_url=WEBHOOK_URL,
        last_verdict="UNSAFE",
        last_triggered_at=original_time,
    )
    fake_data = {"verdict": "SAFE"}
    with (
        patch("prompt_shadow.alerting.detector.compute_verdict_for_hash", return_value=fake_data),
        patch("prompt_shadow.alerting.detector.dispatch_alert") as mock_dispatch,
    ):
        check_and_alert(rule)

    rule.refresh_from_db()
    assert rule.last_verdict == "SAFE"
    assert rule.last_triggered_at == original_time
    mock_dispatch.assert_not_called()


# ---------------------------------------------------------------------------
# Verdict DB aggregation (JSONB queries)
# ---------------------------------------------------------------------------

class TestVerdictDbAggregation:
    @pytest.mark.django_db
    def test_verdict_uses_jsonb_count_for_contradictions(self):
        from prompt_shadow.alerting.verdict import compute_verdict_for_hash
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="c",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        ComparisonScore.objects.create(
            pair=pair,
            scorer_name="nli_contradiction",
            score=0.1,
            metadata={"has_contradiction": True, "max_contradiction_score": 0.9},
        )
        result = compute_verdict_for_hash(pair.candidate_prompt_hash)
        assert result is not None
        assert result["metrics"]["contradiction_rate"] == pytest.approx(1.0)

    @pytest.mark.django_db
    def test_verdict_format_regression_uses_jsonb_contains(self):
        from prompt_shadow.alerting.verdict import compute_verdict_for_hash
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="cr_test",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        ComparisonScore.objects.create(
            pair=pair,
            scorer_name="structural",
            score=0.5,
            metadata={"flags": ["format_break", "length_anomaly"]},
        )
        result = compute_verdict_for_hash("cr_test")
        assert result["metrics"]["format_regression_rate"] == pytest.approx(1.0)

    @pytest.mark.django_db
    def test_verdict_refusal_mismatch_uses_jsonb_contains(self):
        from prompt_shadow.alerting.verdict import compute_verdict_for_hash
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="rm_test",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        ComparisonScore.objects.create(
            pair=pair,
            scorer_name="structural",
            score=0.5,
            metadata={"flags": ["refusal_mismatch"]},
        )
        result = compute_verdict_for_hash("rm_test")
        assert result["metrics"]["refusal_mismatch_rate"] == pytest.approx(1.0)

    @pytest.mark.django_db
    def test_verdict_judge_regression_uses_jsonb_bool(self):
        from prompt_shadow.alerting.verdict import compute_verdict_for_hash
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        pair = ShadowPair.objects.create(
            production_prompt_hash="p",
            candidate_prompt_hash="jr_test",
            request_payload={"messages": [], "model": "gpt-4o"},
            production_response={"content": "hi"},
            shadow_response={"content": "hey"},
        )
        ComparisonScore.objects.create(
            pair=pair,
            scorer_name="llm_judge",
            score=0.4,
            metadata={"regression_detected": True, "regression_criteria": ["correctness"]},
        )
        result = compute_verdict_for_hash("jr_test")
        assert result["metrics"]["judge_regression_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_verdict_for_hash extracted helpers
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestFetchPairScores:
    def test_returns_zero_total_when_no_pairs(self):
        from prompt_shadow.alerting.verdict import _fetch_pair_scores

        _, _, total, _, _ = _fetch_pair_scores("no-such-hash")
        assert total == 0

    def test_returns_correct_counts_with_pairs(self):
        from prompt_shadow.alerting.verdict import _fetch_pair_scores
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        h = "c" * 64
        pair = ShadowPair.objects.create(
            candidate_prompt_hash=h,
            production_prompt_hash="d" * 64,
            request_payload={},
            production_response={},
            shadow_response={"content": "x"},
        )
        ComparisonScore.objects.create(pair=pair, scorer_name="bertscore", score=0.9, tier=1, metadata={})

        pairs, scores_qs, total, shadow_meta, scored = _fetch_pair_scores(h)
        assert total == 1
        assert scored == 1
        assert shadow_meta is None


@pytest.mark.django_db
class TestComputeRateMetrics:
    def test_returns_all_expected_keys(self):
        from prompt_shadow.alerting.verdict import _compute_rate_metrics
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        h = "e" * 64
        pair = ShadowPair.objects.create(
            candidate_prompt_hash=h,
            production_prompt_hash="f" * 64,
            request_payload={},
            production_response={},
            shadow_response={"content": "x"},
        )
        ComparisonScore.objects.create(pair=pair, scorer_name="bertscore", score=0.92, tier=1, metadata={})
        ComparisonScore.objects.create(
            pair=pair, scorer_name="structural", score=1.0, tier=1,
            metadata={"flags": [], "route_to_next_tier": False},
        )

        from prompt_shadow.store.models import ComparisonScore as CS
        scores_qs = CS.objects.filter(pair=pair)
        result = _compute_rate_metrics(scores_qs, total_pairs=1)

        for key in ("avg_bertscore_f1", "contradiction_rate", "format_regression_rate",
                    "refusal_mismatch_rate", "judge_regression_rate", "avg_cost_delta_pct", "n_judge"):
            assert key in result

    def test_format_regression_counted_from_flags(self):
        from prompt_shadow.alerting.verdict import _compute_rate_metrics
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        h = "a1" * 32
        pair = ShadowPair.objects.create(
            candidate_prompt_hash=h,
            production_prompt_hash="b2" * 32,
            request_payload={},
            production_response={},
            shadow_response={"content": "x"},
        )
        ComparisonScore.objects.create(
            pair=pair, scorer_name="structural", score=0.0, tier=1,
            metadata={"flags": ["format_break"]},
        )

        from prompt_shadow.store.models import ComparisonScore as CS
        scores_qs = CS.objects.filter(pair=pair)
        result = _compute_rate_metrics(scores_qs, total_pairs=1)
        assert result["format_regression_rate"] == 1.0


@pytest.mark.django_db
class TestBuildSignificance:
    def test_returns_significance_for_all_four_metrics(self):
        from prompt_shadow.alerting.verdict import _build_significance

        metrics = {
            "contradiction_rate": 0.0,
            "format_regression_rate": 0.0,
            "refusal_mismatch_rate": 0.0,
            "judge_regression_rate": 0.0,
        }
        sig = _build_significance(metrics, total_pairs=500, n_judge=50)
        assert set(sig.keys()) == {
            "contradiction_rate", "format_regression_rate",
            "refusal_mismatch_rate", "judge_regression_rate",
        }
        for v in sig.values():
            assert "is_significant" in v

    def test_n_judge_zero_does_not_raise(self):
        from prompt_shadow.alerting.verdict import _build_significance

        metrics = {
            "contradiction_rate": 0.0,
            "format_regression_rate": 0.0,
            "refusal_mismatch_rate": 0.0,
            "judge_regression_rate": 0.0,
        }
        _build_significance(metrics, total_pairs=100, n_judge=0)


@pytest.mark.django_db
class TestComputeVerdictForHashIntegration:
    def test_returns_none_for_unknown_hash(self):
        from prompt_shadow.alerting.verdict import compute_verdict_for_hash

        assert compute_verdict_for_hash("z" * 64) is None

    def test_returns_dict_with_required_keys(self):
        from prompt_shadow.alerting.verdict import compute_verdict_for_hash
        from prompt_shadow.store.models import ComparisonScore, ShadowPair

        h = "d1" * 32
        for _ in range(60):
            pair = ShadowPair.objects.create(
                candidate_prompt_hash=h,
                production_prompt_hash="e2" * 32,
                request_payload={},
                production_response={},
                shadow_response={"content": "x"},
            )
            ComparisonScore.objects.create(pair=pair, scorer_name="bertscore", score=0.95, tier=1, metadata={})
            ComparisonScore.objects.create(
                pair=pair, scorer_name="structural", score=1.0, tier=1, metadata={"flags": []},
            )
            ComparisonScore.objects.create(
                pair=pair, scorer_name="nli_contradiction", score=0.1, tier=1,
                metadata={"has_contradiction": False},
            )

        result = compute_verdict_for_hash(h)
        assert result is not None
        for key in ("verdict", "total_pairs", "scored_pairs", "metrics", "readiness"):
            assert key in result
        assert result["total_pairs"] == 60
        assert "n_judge" not in result["metrics"]
