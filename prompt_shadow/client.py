from __future__ import annotations

from prompt_shadow.config import ShadowConfig
from prompt_shadow.interceptor.openai_client import ShadowCompletions
from prompt_shadow.interceptor.anthropic_client import ShadowMessages


def _django_setting(name: str, default: str) -> str:
    try:
        from django.conf import settings
        return getattr(settings, name, default)
    except Exception:
        return default


class ShadowClient:
    """Primary entry point for shadow testing.

    Auto-detects the provider from the primary client:
    - OpenAI (has .chat.completions) → exposes client.chat.completions.create()
    - Anthropic (has .messages)       → exposes client.messages.create()

    Usage (OpenAI)::

        client = ShadowClient(primary_client=OpenAI(...), config=ShadowConfig(...))
        response = client.chat.completions.create(model="gpt-4o", messages=[...])

    Usage (Anthropic)::

        client = ShadowClient(primary_client=Anthropic(...), config=ShadowConfig(...))
        response = client.messages.create(model="claude-...", messages=[...])
    """

    def __init__(self, primary_client: object, config: ShadowConfig) -> None:
        self._primary = primary_client
        self.config = config

        bootstrap_servers = (
            config.kafka_bootstrap_servers
            or _django_setting("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        )
        topic = (
            config.kafka_topic
            or _django_setting("KAFKA_SHADOW_TOPIC", "shadow-jobs")
        )

        if hasattr(primary_client, "chat"):
            self.chat = _ChatProxy(primary_client, config, bootstrap_servers, topic)

        if hasattr(primary_client, "messages"):
            self.messages = _MessagesProxy(primary_client, config, bootstrap_servers, topic)


class _ChatProxy:
    def __init__(
        self,
        primary_client: object,
        config: ShadowConfig,
        bootstrap_servers: str,
        topic: str,
    ) -> None:
        self.completions = ShadowCompletions(
            primary_client.chat.completions,  # type: ignore[union-attr]
            config,
            bootstrap_servers,
            topic,
        )


class _MessagesProxy:
    def __init__(
        self,
        primary_client: object,
        config: ShadowConfig,
        bootstrap_servers: str,
        topic: str,
    ) -> None:
        self._shadow = ShadowMessages(
            primary_client.messages,  # type: ignore[union-attr]
            config,
            bootstrap_servers,
            topic,
        )

    def create(self, **kwargs):
        return self._shadow.create(**kwargs)
