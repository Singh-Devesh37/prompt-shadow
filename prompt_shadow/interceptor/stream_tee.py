from __future__ import annotations

import time
from typing import Any, Callable, Iterator


def tee_stream(
    stream: Iterator,
    on_complete: Callable[[dict, int], None],
    start_time: float,
) -> Iterator:
    """Yield every chunk from stream unchanged; call on_complete after the last chunk.

    on_complete receives (accumulated_response: dict, latency_ms: int).
    The Kafka publish inside on_complete is ~1ms so the blocking is imperceptible.
    """
    content_parts: list[str] = []
    finish_reason: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    for chunk in stream:
        try:
            delta = chunk.choices[0].delta
            if delta.content:
                content_parts.append(delta.content)
            fr = chunk.choices[0].finish_reason
            if fr:
                finish_reason = fr
            if getattr(chunk, "model", None):
                model = chunk.model
            usage = getattr(chunk, "usage", None)
            if usage:
                prompt_tokens = getattr(usage, "prompt_tokens", None)
                completion_tokens = getattr(usage, "completion_tokens", None)
        except (AttributeError, IndexError):
            pass
        yield chunk

    latency_ms = int((time.monotonic() - start_time) * 1000)
    accumulated: dict[str, Any] = {
        "content": "".join(content_parts),
        "finish_reason": finish_reason,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    on_complete(accumulated, latency_ms)
