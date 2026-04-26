from __future__ import annotations

from rest_framework import serializers

from prompt_shadow.store.models import AlertRule, ComparisonScore, PromptAlias, ShadowPair


class ComparisonScoreSerializer(serializers.ModelSerializer):
    class Meta:
        model = ComparisonScore
        fields = ["scorer_name", "tier", "score", "metadata", "scored_at"]


class ShadowPairSerializer(serializers.ModelSerializer):
    scores = ComparisonScoreSerializer(many=True, read_only=True)

    class Meta:
        model = ShadowPair
        fields = [
            "id",
            "session_id",
            "turn_index",
            "is_replay",
            "replay_trigger_pair_id",
            "production_prompt_hash",
            "candidate_prompt_hash",
            "shadow_model",
            "shadow_provider",
            "request_payload",
            "production_response",
            "shadow_response",
            "production_latency_ms",
            "shadow_latency_ms",
            "production_prompt_tokens",
            "production_completion_tokens",
            "shadow_prompt_tokens",
            "shadow_completion_tokens",
            "production_cost_usd",
            "shadow_cost_usd",
            "created_at",
            "scores",
        ]


class ShadowPairListSerializer(serializers.ModelSerializer):
    """Lightweight serializer for list views — omits nested scores and raw payloads."""

    class Meta:
        model = ShadowPair
        fields = [
            "id",
            "session_id",
            "turn_index",
            "candidate_prompt_hash",
            "shadow_model",
            "shadow_provider",
            "production_latency_ms",
            "shadow_latency_ms",
            "production_cost_usd",
            "shadow_cost_usd",
            "created_at",
        ]


class MetricSignificanceSerializer(serializers.Serializer):
    """95% Wilson CI + z-test result for a single rate metric."""
    ci_lower = serializers.FloatField()
    ci_upper = serializers.FloatField()
    z_score = serializers.FloatField()
    p_value = serializers.FloatField()
    is_significant = serializers.BooleanField()
    n = serializers.IntegerField()


class SignificanceSerializer(serializers.Serializer):
    contradiction_rate = MetricSignificanceSerializer()
    format_regression_rate = MetricSignificanceSerializer()
    refusal_mismatch_rate = MetricSignificanceSerializer()
    judge_regression_rate = MetricSignificanceSerializer()


class MetricsSerializer(serializers.Serializer):
    avg_bertscore_f1 = serializers.FloatField()
    contradiction_rate = serializers.FloatField()
    format_regression_rate = serializers.FloatField()
    refusal_mismatch_rate = serializers.FloatField()
    judge_regression_rate = serializers.FloatField()
    avg_cost_delta_pct = serializers.FloatField()
    significance = SignificanceSerializer()


class ReadinessSerializer(serializers.Serializer):
    pairs_collected = serializers.IntegerField()
    pairs_needed_for_verdict = serializers.IntegerField()
    pairs_needed_for_confidence = serializers.IntegerField()
    is_verdict_ready = serializers.BooleanField()
    is_high_confidence = serializers.BooleanField()
    traffic_rate_per_hour = serializers.FloatField()
    eta_verdict_hours = serializers.FloatField(allow_null=True)
    eta_confidence_hours = serializers.FloatField(allow_null=True)


class SummarySerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    verdict = serializers.CharField()
    total_pairs = serializers.IntegerField()
    scored_pairs = serializers.IntegerField()
    metrics = MetricsSerializer()
    significance_note = serializers.CharField(allow_blank=True)
    shadow_model = serializers.CharField(allow_null=True, required=False)
    shadow_provider = serializers.CharField(allow_null=True, required=False)
    readiness = ReadinessSerializer(required=False)


class DivergencePairSerializer(serializers.Serializer):
    pair_id = serializers.CharField()
    bertscore_f1 = serializers.FloatField()
    production_content = serializers.CharField()
    candidate_content = serializers.CharField()
    flags = serializers.ListField(child=serializers.CharField())
    created_at = serializers.DateTimeField()


class DivergenceSerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    threshold = serializers.FloatField()
    count = serializers.IntegerField()
    pairs = DivergencePairSerializer(many=True)


class CostProjectionSerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    observed_pairs = serializers.IntegerField()
    avg_delta_pct = serializers.FloatField()
    avg_delta_usd_per_call = serializers.FloatField()
    projected_monthly_delta_usd = serializers.FloatField()
    note = serializers.CharField(required=False, allow_blank=True)


class FormatRegressionPairSerializer(serializers.Serializer):
    pair_id = serializers.CharField()
    production_content = serializers.CharField()
    candidate_content = serializers.CharField()
    flags = serializers.ListField(child=serializers.CharField())
    created_at = serializers.DateTimeField()


class FormatRegressionSerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    count = serializers.IntegerField()
    pairs = FormatRegressionPairSerializer(many=True)


class PromptAliasSerializer(serializers.ModelSerializer):
    class Meta:
        model = PromptAlias
        fields = ["alias", "prompt_hash", "description", "created_at"]
        read_only_fields = ["prompt_hash", "created_at"]


class AlertRuleSerializer(serializers.ModelSerializer):
    class Meta:
        model = AlertRule
        fields = [
            "id",
            "candidate_prompt_hash",
            "webhook_url",
            "channel",
            "last_verdict",
            "last_triggered_at",
            "is_active",
            "created_at",
        ]
        read_only_fields = ["id", "last_verdict", "last_triggered_at", "created_at"]


class ExportResultSerializer(serializers.Serializer):
    pushed_count = serializers.IntegerField()
    failed_count = serializers.IntegerField()
    export_url = serializers.CharField(allow_null=True)


class DriftBucketSerializer(serializers.Serializer):
    bucket_start = serializers.CharField()
    bucket_end = serializers.CharField()
    pair_count = serializers.IntegerField()
    avg_bertscore_f1 = serializers.FloatField(allow_null=True)
    contradiction_rate = serializers.FloatField()
    format_regression_rate = serializers.FloatField()
    verdict = serializers.CharField()


class DriftSerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    window = serializers.CharField()
    buckets = serializers.IntegerField()
    trend = serializers.CharField()
    data = DriftBucketSerializer(many=True)


class ChecklistItemSerializer(serializers.Serializer):
    check = serializers.CharField()
    passed = serializers.BooleanField()
    detail = serializers.CharField(allow_blank=True)


class DeployReadySerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    overall = serializers.ChoiceField(choices=["READY", "NOT_READY", "NEEDS_MORE_DATA"])
    checklist = ChecklistItemSerializer(many=True)


class RegressionMetricSerializer(serializers.Serializer):
    metric = serializers.CharField()
    rate = serializers.FloatField()
    threshold_safe = serializers.FloatField()
    threshold_unsafe = serializers.FloatField()
    status = serializers.ChoiceField(choices=["safe", "review", "unsafe"])


class RegressionExampleSerializer(serializers.Serializer):
    pair_id = serializers.CharField()
    metric = serializers.CharField()
    production_content = serializers.CharField()
    candidate_content = serializers.CharField()
    detail = serializers.CharField(allow_blank=True)
    created_at = serializers.DateTimeField()


class RegressionSummarySerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    verdict = serializers.CharField()
    failing_metrics = RegressionMetricSerializer(many=True)
    examples = RegressionExampleSerializer(many=True)


class CandidateConfigSerializer(serializers.Serializer):
    candidate_prompt_hash = serializers.CharField()
    is_paused = serializers.BooleanField()
    paused_at = serializers.DateTimeField(allow_null=True)
    pause_reason = serializers.CharField(allow_blank=True)
    updated_at = serializers.DateTimeField()
