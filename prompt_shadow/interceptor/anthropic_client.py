from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from prompt_shadow.config import ShadowConfig
from prompt_shadow.dispatcher.kafka_producer import publish_shadow_job
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.interceptor.prompt_substitution import hash_prompt

logger = logging.getLogger(__name__)


class ShadowMessages:
    """Drop-in replacement for anthropic.resources.Messages.

    Anthropic's API passes the system prompt as a top-level kwarg rather than
    a messages entry, so we normalise it into a system-role message for storage
    (consistent with how OpenAI jobs are stored, so the comparison engine sees
    the same shape regardless of provider).
    """

    def __init__(
        self,
        primary_messages: Any,
        config: ShadowConfig,
        bootstrap_servers: str,
        topic: str,
    ) -> None:
        self._primary = primary_messages
        self._config = config
        self._bootstrap_servers = bootstrap_servers
        self._topic = topic

    def create(self, **kwargs: Any) -> Any:
        system_prompt: str = kwargs.get("system") or ""
        messages: list[dict] = kwargs.get("messages", [])
        model: str = kwargs.get("model", "")

        start = time.monotonic()
        response = self._primary.create(**kwargs)
        latency_ms = int((time.monotonic() - start) * 1000)

        self._enqueue(
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            response=_normalize_response(response),
            latency_ms=latency_ms,
            kwargs=kwargs,
        )
        return response

    def _enqueue(
        self,
        messages: list[dict],
        system_prompt: str,
        model: str,
        response: dict,
        latency_ms: int,
        kwargs: dict,
    ) -> None:
        try:
            # Normalise to unified message list so downstream scorers are provider-agnostic.
            normalised: list[dict] = []
            if system_prompt:
                normalised.append({"role": "system", "content": system_prompt})
            normalised.extend(messages)

            extra = {
                k: v for k, v in kwargs.items()
                if k not in ("messages", "model", "system")
            }
            job = ShadowJob(
                pair_id=str(uuid.uuid4()),
                model=model,
                provider="anthropic",
                messages=normalised,
                candidate_prompt=self._config.candidate_prompt,
                production_prompt_hash=hash_prompt(system_prompt),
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
            logger.warning("anthropic shadow job enqueue failed: %s", exc)


def _normalize_response(response: Any) -> dict:
    try:
        content = response.content[0].text if response.content else ""
        usage = response.usage
        return {
            "content": content,
            "finish_reason": response.stop_reason,
            "model": response.model,
            "prompt_tokens": usage.input_tokens if usage else None,
            "completion_tokens": usage.output_tokens if usage else None,
        }
    except Exception:
        return {
            "content": str(response),
            "finish_reason": None,
            "model": None,
            "prompt_tokens": None,
            "completion_tokens": None,
        }
