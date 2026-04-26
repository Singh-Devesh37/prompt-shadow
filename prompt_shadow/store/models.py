from __future__ import annotations

import uuid

from django.db import models


class ShadowPair(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)

    # Multi-turn session grouping (Phase 1 — no replay logic yet)
    session_id = models.TextField(null=True, blank=True, db_index=True)
    turn_index = models.IntegerField(null=True, blank=True)

    # Prompt version tracking via SHA-256 hash
    production_prompt_hash = models.TextField(db_index=True)
    candidate_prompt_hash = models.TextField(db_index=True)

    # Raw payloads (JSONB on Postgres, JSON on SQLite)
    request_payload = models.JSONField()
    production_response = models.JSONField()
    shadow_response = models.JSONField(null=True, blank=True)

    # Timing
    production_latency_ms = models.IntegerField(null=True, blank=True)
    shadow_latency_ms = models.IntegerField(null=True, blank=True)

    # Token counts
    production_prompt_tokens = models.IntegerField(null=True, blank=True)
    production_completion_tokens = models.IntegerField(null=True, blank=True)
    shadow_prompt_tokens = models.IntegerField(null=True, blank=True)
    shadow_completion_tokens = models.IntegerField(null=True, blank=True)

    # Cost in USD
    production_cost_usd = models.DecimalField(max_digits=10, decimal_places=6, null=True, blank=True)
    shadow_cost_usd = models.DecimalField(max_digits=10, decimal_places=6, null=True, blank=True)

    # Phase 2H — model comparison: null means shadow used same model as production
    shadow_model = models.TextField(null=True, blank=True)
    shadow_provider = models.TextField(null=True, blank=True)

    # Scoring pipeline claim status — prevents duplicate work under concurrent scoring workers.
    # pending → claimed (SELECT FOR UPDATE SKIP LOCKED) → scored (after write_scores).
    SCORING_PENDING = "pending"
    SCORING_CLAIMED = "claimed"
    SCORING_SCORED = "scored"
    _SCORING_CHOICES = [
        (SCORING_PENDING, "pending"),
        (SCORING_CLAIMED, "claimed"),
        (SCORING_SCORED, "scored"),
    ]
    scoring_status = models.CharField(
        max_length=10,
        default=SCORING_PENDING,
        choices=_SCORING_CHOICES,
        db_index=True,
    )

    # Phase 1.5 — incremental replay tracking
    is_replay = models.BooleanField(default=False, db_index=True)
    replay_trigger_pair = models.ForeignKey(
        "self",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="replay_pairs",
    )

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        db_table = "shadow_pairs"
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["session_id", "turn_index"]),
            models.Index(fields=["candidate_prompt_hash", "created_at"]),
        ]

    def __str__(self) -> str:
        return f"ShadowPair({self.id}, session={self.session_id}, turn={self.turn_index})"


class PromptAlias(models.Model):
    """Human-readable name → SHA-256 hash mapping for candidate prompts.

    Multiple aliases can point to the same hash (e.g. 'current' is a mutable
    pointer, 'v3' is a permanent label). Aliases survive prompt deletion —
    prompt_hash is stored as plain text, not a FK.
    """

    alias = models.TextField(unique=True, db_index=True)
    prompt_hash = models.TextField(db_index=True)
    description = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "prompt_aliases"
        ordering = ["alias"]

    def __str__(self) -> str:
        return f"PromptAlias({self.alias!r} → {self.prompt_hash[:12]}...)"


class AlertRule(models.Model):
    """Watches a candidate prompt hash and fires when the verdict changes."""

    CHANNEL_CHOICES = [("webhook", "webhook"), ("slack", "slack")]

    candidate_prompt_hash = models.TextField(db_index=True)
    webhook_url = models.TextField()
    channel = models.CharField(max_length=20, choices=CHANNEL_CHOICES, default="webhook")
    last_verdict = models.TextField(null=True, blank=True)
    last_triggered_at = models.DateTimeField(null=True, blank=True)
    is_active = models.BooleanField(default=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "alert_rules"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"AlertRule({self.candidate_prompt_hash[:12]}... → {self.channel})"


class CandidateConfig(models.Model):
    """Per-candidate-hash configuration: pause/resume shadow traffic.

    One row per candidate_prompt_hash. Created on first pause/resume action.
    """

    candidate_prompt_hash = models.TextField(primary_key=True)
    is_paused = models.BooleanField(default=False, db_index=True)
    paused_at = models.DateTimeField(null=True, blank=True)
    pause_reason = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "candidate_configs"

    def __str__(self) -> str:
        state = "paused" if self.is_paused else "active"
        return f"CandidateConfig({self.candidate_prompt_hash[:12]}... {state})"


class ComparisonScore(models.Model):
    pair = models.ForeignKey(ShadowPair, on_delete=models.CASCADE, related_name="scores")
    scorer_name = models.TextField(db_index=True)

    # Normalised 0-1 score; null when scorer did not produce a scalar
    score = models.DecimalField(max_digits=6, decimal_places=4, null=True, blank=True)

    # Tier the scorer belongs to (1 / 2 / 3)
    tier = models.SmallIntegerField(default=1)

    # Structured scorer output: flags, sub-scores, routing reason, etc.
    metadata = models.JSONField(default=dict)

    scored_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "comparison_scores"
        indexes = [
            models.Index(fields=["pair", "scorer_name"]),
            models.Index(fields=["scorer_name", "scored_at"]),
        ]

    def __str__(self) -> str:
        return f"ComparisonScore({self.scorer_name}, pair={self.pair_id}, score={self.score})"
