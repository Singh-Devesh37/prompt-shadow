from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("prompt_shadow", "0004_alert_rule"),
    ]

    operations = [
        migrations.AddField(
            model_name="shadowpair",
            name="shadow_model",
            field=models.TextField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="shadowpair",
            name="shadow_provider",
            field=models.TextField(blank=True, null=True),
        ),
    ]
