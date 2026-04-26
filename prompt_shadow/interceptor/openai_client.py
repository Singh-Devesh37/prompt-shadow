from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Iterator

from prompt_shadow.config import ShadowConfig
from prompt_shadow.dispatcher.kafka_producer import publish_shadow_job
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.interceptor.prompt_substitution import (
    extract_system_prompt,
    hash_prompt,
)

logger = logging.getLogger(__name__)


class ShadowCompletions:
    """Drop-in replacement for openai.resources.chat.Completions.

    Forwards every call to the primary client and, after receiving the primary
    response, publishes a ShadowJob to Kafka. The caller never waits for the
    shadow call itself — that fires asynchronously in the dispatcher.
    """

    def __init__(
        self,
        primary_completions: Any,
        config: ShadowConfig,
        bootstrap_servers: str,
        topic: str,
    ) -> None:
        self._primary = primary_completions
        self._config = config
        self._bootstrap_servers = bootstrap_servers
        self._topic = topic

    def create(self, **kwargs: Any) -> Any:
        if kwargs.get("stream", False):
            return self._create_streaming(**kwargs)
        return self._create_sync(**kwargs)

    # ------------------------------------------------------------------
    # Non-streaming path
    # ------------------------------------------------------------------

    def _create_sync(self, **kwargs: Any) -> Any:
        messages: list[dict] = kwargs.get("messages", [])
        model: str = kwargs.get("model", "")
        production_prompt = extract_system_prompt(messages)

        start = time.monotonic()
        response = self._primary.create(**kwargs)
        latency_ms = int((time.monotonic() - start) * 1000)

        self._enqueue(
            messages=messages,
            model=model,
            production_prompt=production_prompt,
            response=_normalize_response(response),
            latency_ms=latency_ms,
            kwargs=kwargs,
        )
        return response

    # ------------------------------------------------------------------
    # Streaming path
    # ------------------------------------------------------------------

    def _create_streaming(self, **kwargs: Any) -> Iterator:
        from prompt_shadow.interceptor.stream_tee import tee_stream

        messages: list[dict] = kwargs.get("messages", [])
        model: str = kwargs.get("model", "")
        production_prompt = extract_system_prompt(messages)
        start = time.monotonic()

        raw_stream = self._primary.create(**kwargs)
        return tee_stream(
            stream=raw_stream,
            on_complete=lambda resp, lat: self._enqueue(
                messages=messages,
                model=model,
                production_prompt=production_prompt,
                response=resp,
                latency_ms=lat,
                kwargs=kwargs,
            ),
            start_time=start,
        )

    # ------------------------------------------------------------------
    # Shared enqueue logic
    # ------------------------------------------------------------------

    def _enqueue(
        self,
        messages: list[dict],
        model: str,
        production_prompt: str,
        response: dict,
        latency_ms: int,
        kwargs: dict,
    ) -> None:
        try:
            extra = {
                k: v for k, v in kwargs.items() if k not in ("messages", "model", "stream")
            }
            job = ShadowJob(
                pair_id=str(uuid.uuid4()),
                model=model,
                provider="openai",
                messages=messages,
                candidate_prompt=self._config.candidate_prompt,
                production_prompt_hash=hash_prompt(production_prompt),
                candidate_prompt_hash=hash_prompt(self._config.candidate_prompt),
                production_response=response,
                production_latency_ms=latency_ms,
                production_prompt_tokens=response.get("prompt_tokens"),
                production_completion_tokens=response.get("completion_tokens"),
                candidate_model=self._config.candidate_model,
                candidate_provider=self._config.candidate_provider,
                extra_kwargs=extra,
                session_id=self._config.session_id,
                turn_index=None,
            )
            publish_shadow_job(job, self._bootstrap_servers, self._topic)
        except Exception as exc:
            logger.warning("shadow job enqueue failed: %s", exc)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _normalize_response(response: Any) -> dict:
    """Extract text + usage from an OpenAI ChatCompletion object into a plain dict."""
    try:
        content = response.choices[0].message.content or ""
        usage = response.usage
        return {
            "content": content,
            "finish_reason": response.choices[0].finish_reason,
            "model": response.model,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
        }
    except Exception:
        return {
            "content": str(response),
            "finish_reason": None,
            "model": None,
            "prompt_tokens": None,
            "completion_tokens": None,
        }
