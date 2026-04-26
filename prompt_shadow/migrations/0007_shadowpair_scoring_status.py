from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("prompt_shadow", "0006_candidate_config"),
    ]

    operations = [
        migrations.AddField(
            model_name="shadowpair",
            name="scoring_status",
            field=models.CharField(
                choices=[
                    ("pending", "pending"),
                    ("claimed", "claimed"),
                    ("scored", "scored"),
                ],
                db_index=True,
                default="pending",
                max_length=10,
            ),
        ),
    ]
