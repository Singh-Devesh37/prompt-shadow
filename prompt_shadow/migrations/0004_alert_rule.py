from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("prompt_shadow", "0003_prompt_alias"),
    ]

    operations = [
        migrations.CreateModel(
            name="AlertRule",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("candidate_prompt_hash", models.TextField(db_index=True)),
                ("webhook_url", models.TextField()),
                ("channel", models.CharField(
                    choices=[("webhook", "webhook"), ("slack", "slack")],
                    default="webhook",
                    max_length=20,
                )),
                ("last_verdict", models.TextField(blank=True, null=True)),
                ("last_triggered_at", models.DateTimeField(blank=True, null=True)),
                ("is_active", models.BooleanField(default=True, db_index=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "db_table": "alert_rules",
                "ordering": ["-created_at"],
            },
        ),
    ]
