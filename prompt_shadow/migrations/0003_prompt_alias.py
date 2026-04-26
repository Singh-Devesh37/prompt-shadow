from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("prompt_shadow", "0002_shadowpair_replay_fields"),
    ]

    operations = [
        migrations.CreateModel(
            name="PromptAlias",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("alias", models.TextField(db_index=True, unique=True)),
                ("prompt_hash", models.TextField(db_index=True)),
                ("description", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "db_table": "prompt_aliases",
                "ordering": ["alias"],
            },
        ),
    ]
