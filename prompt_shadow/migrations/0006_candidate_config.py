from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("prompt_shadow", "0005_shadowpair_shadow_model"),
    ]

    operations = [
        migrations.CreateModel(
            name="CandidateConfig",
            fields=[
                ("candidate_prompt_hash", models.TextField(primary_key=True, serialize=False)),
                ("is_paused", models.BooleanField(db_index=True, default=False)),
                ("paused_at", models.DateTimeField(blank=True, null=True)),
                ("pause_reason", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={
                "db_table": "candidate_configs",
            },
        ),
    ]
