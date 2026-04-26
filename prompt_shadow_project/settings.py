import os
from pathlib import Path

import environ

BASE_DIR = Path(__file__).resolve().parent.parent

env = environ.Env(
    DEBUG=(bool, False),
    ALLOWED_HOSTS=(list, ["localhost", "127.0.0.1"]),
    DATABASE_URL=(str, f"sqlite:///{BASE_DIR / 'shadow_dev.db'}"),
    KAFKA_BOOTSTRAP_SERVERS=(str, "localhost:9092"),
    KAFKA_SHADOW_TOPIC=(str, "shadow-jobs"),
    KAFKA_DLQ_TOPIC=(str, "shadow-jobs-dlq"),
    KAFKA_CONSUMER_GROUP=(str, "shadow-dispatcher"),
    SECRET_KEY=(str, "dev-only-insecure-key-change-in-production"),
)

environ.Env.read_env(BASE_DIR / ".env", overwrite=False)

SECRET_KEY = env("SECRET_KEY")
DEBUG = env("DEBUG")
ALLOWED_HOSTS = env("ALLOWED_HOSTS")

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.auth",
    "rest_framework",
    "prompt_shadow.apps.PromptShadowConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "prompt_shadow_project.urls"
WSGI_APPLICATION = "prompt_shadow_project.wsgi.application"

# Database — swappable via DATABASE_URL env var
DATABASES = {
    "default": env.db("DATABASE_URL"),
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Kafka
KAFKA_BOOTSTRAP_SERVERS = env("KAFKA_BOOTSTRAP_SERVERS")
KAFKA_SHADOW_TOPIC = env("KAFKA_SHADOW_TOPIC")
KAFKA_DLQ_TOPIC = env("KAFKA_DLQ_TOPIC")
KAFKA_CONSUMER_GROUP = env("KAFKA_CONSUMER_GROUP")

# DRF
REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_PARSER_CLASSES": ["rest_framework.parsers.JSONParser"],
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.LimitOffsetPagination",
    "PAGE_SIZE": 50,
}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = False
USE_TZ = True

# Structured logging — JobContextFilter injects pair_id/session_id/candidate_hash
# into every record so grep-by-pair_id works across all prompt_shadow loggers.
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "filters": {
        "job_context": {
            "()": "prompt_shadow.logging_context.JobContextFilter",
        },
    },
    "formatters": {
        "prompt_shadow": {
            "format": "[%(levelname)s] %(name)s %(message)s [pair=%(pair_id)s session=%(session_id)s]",
        },
        "simple": {
            "format": "[%(levelname)s] %(name)s %(message)s",
        },
    },
    "handlers": {
        "console_context": {
            "class": "logging.StreamHandler",
            "filters": ["job_context"],
            "formatter": "prompt_shadow",
        },
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "simple",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": "WARNING",
    },
    "loggers": {
        "prompt_shadow": {
            "handlers": ["console_context"],
            "level": "INFO",
            "propagate": False,
        },
    },
}
