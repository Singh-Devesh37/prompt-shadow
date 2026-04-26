import pytest
from django.conf import settings


def pytest_configure(config):
    if not settings.configured:
        settings.configure(
            DATABASES={
                "default": {
                    "ENGINE": "django.db.backends.sqlite3",
                    "NAME": ":memory:",
                }
            },
            INSTALLED_APPS=[
                "django.contrib.contenttypes",
                "django.contrib.auth",
                "rest_framework",
                "prompt_shadow",
            ],
            ROOT_URLCONF="prompt_shadow_project.urls",
            REST_FRAMEWORK={
                "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
                "DEFAULT_PARSER_CLASSES": ["rest_framework.parsers.JSONParser"],
            },
            USE_TZ=True,
            SECRET_KEY="test-only-key",
        )


@pytest.fixture(scope="session")
def django_db_setup(django_test_environment, django_db_blocker):
    with django_db_blocker.unblock():
        from django.core.management import call_command
        call_command("migrate", verbosity=0)


@pytest.fixture
def candidate_prompt() -> str:
    return "You are a concise support agent. Answer in 2-3 sentences."
