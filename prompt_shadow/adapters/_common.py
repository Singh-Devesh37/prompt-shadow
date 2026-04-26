from __future__ import annotations

import logging
import uuid

from prompt_shadow.config import ShadowConfig
from prompt_shadow.dispatcher.kafka_producer import publish_shadow_job
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.interceptor.prompt_substitution import extract_system_prompt, hash_prompt

logger = logging.getLogger(__name__)


def _django_setting(name: str, default: str) -> str:
    try:
        from django.conf import settings
        return getattr(settings, name, default)
    except Exception:
        return default


def resolve_kafka(config: ShadowConfig) -> tuple[str, str]:
    """Return (bootstrap_servers, topic) falling back to Django settings."""
    servers = config.kafka_bootstrap_servers or _django_setting("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    topic = config.kafka_topic or _django_setting("KAFKA_SHADOW_TOPIC", "shadow-jobs")
    return servers, topic


def enqueue_shadow_job(
    *,
    messages: list[dict],
    model: str,
    provider: str,
    production_response: dict,
    latency_ms: int,
    config: ShadowConfig,
    bootstrap_servers: str,
    topic: str,
) -> None:
    """Build a ShadowJob and publish it to Kafka. Never raises."""
    try:
        production_prompt = extract_system_prompt(messages)
        job = ShadowJob(
            pair_id=str(uuid.uuid4()),
            model=model,
            provider=provider,
            messages=messages,
            candidate_prompt=config.candidate_prompt,
            production_prompt_hash=hash_prompt(production_prompt),
            candidate_prompt_hash=hash_prompt(config.candidate_prompt),
            production_response=production_response,
            production_latency_ms=latency_ms,
            production_prompt_tokens=production_response.get("prompt_tokens"),
            production_completion_tokens=production_response.get("completion_tokens"),
            candidate_model=config.candidate_model,
            candidate_provider=config.candidate_provider,
            session_id=config.session_id,
        )
        publish_shadow_job(job, bootstrap_servers, topic)
    except Exception as exc:
        logger.warning("adapter enqueue failed provider=%s: %s", provider, exc)
