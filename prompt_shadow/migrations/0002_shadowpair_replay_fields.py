import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("prompt_shadow", "0001_initial"),
    ]

    operations = [
        migrations.AddField(
            model_name="shadowpair",
            name="is_replay",
            field=models.BooleanField(default=False, db_index=True),
        ),
        migrations.AddField(
            model_name="shadowpair",
            name="replay_trigger_pair",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="replay_pairs",
                to="prompt_shadow.shadowpair",
            ),
        ),
    ]
