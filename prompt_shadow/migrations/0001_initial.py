import uuid

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="ShadowPair",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("session_id", models.TextField(blank=True, db_index=True, null=True)),
                ("turn_index", models.IntegerField(blank=True, null=True)),
                ("production_prompt_hash", models.TextField(db_index=True)),
                ("candidate_prompt_hash", models.TextField(db_index=True)),
                ("request_payload", models.JSONField()),
                ("production_response", models.JSONField()),
                ("shadow_response", models.JSONField(blank=True, null=True)),
                ("production_latency_ms", models.IntegerField(blank=True, null=True)),
                ("shadow_latency_ms", models.IntegerField(blank=True, null=True)),
                ("production_prompt_tokens", models.IntegerField(blank=True, null=True)),
                ("production_completion_tokens", models.IntegerField(blank=True, null=True)),
                ("shadow_prompt_tokens", models.IntegerField(blank=True, null=True)),
                ("shadow_completion_tokens", models.IntegerField(blank=True, null=True)),
                ("production_cost_usd", models.DecimalField(blank=True, decimal_places=6, max_digits=10, null=True)),
                ("shadow_cost_usd", models.DecimalField(blank=True, decimal_places=6, max_digits=10, null=True)),
                ("created_at", models.DateTimeField(auto_now_add=True, db_index=True)),
            ],
            options={
                "db_table": "shadow_pairs",
                "ordering": ["-created_at"],
                "indexes": [
                    models.Index(fields=["session_id", "turn_index"], name="shadow_pair_session_turn_idx"),
                    models.Index(fields=["candidate_prompt_hash", "created_at"], name="shadow_pair_candidate_created_idx"),
                ],
            },
        ),
        migrations.CreateModel(
            name="ComparisonScore",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                (
                    "pair",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="scores",
                        to="prompt_shadow.shadowpair",
                    ),
                ),
                ("scorer_name", models.TextField(db_index=True)),
                ("score", models.DecimalField(blank=True, decimal_places=4, max_digits=6, null=True)),
                ("tier", models.SmallIntegerField(default=1)),
                ("metadata", models.JSONField(default=dict)),
                ("scored_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "db_table": "comparison_scores",
                "indexes": [
                    models.Index(fields=["pair", "scorer_name"], name="comp_score_pair_scorer_idx"),
                    models.Index(fields=["scorer_name", "scored_at"], name="comp_score_scorer_time_idx"),
                ],
            },
        ),
    ]
