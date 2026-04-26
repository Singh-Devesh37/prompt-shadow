"""LlamaIndex adapter for prompt-shadow.

Install: pip install "prompt-shadow[llama-index]"

Usage::

    from prompt_shadow import ShadowConfig
    from prompt_shadow.adapters.llama_index import ShadowLlamaIndexHandler
    from llama_index.core import Settings
    from llama_index.core.callbacks import CallbackManager

    handler = ShadowLlamaIndexHandler(
        config=ShadowConfig(candidate_prompt="You are a concise agent.")
    )
    Settings.callback_manager = CallbackManager([handler])
    # All subsequent LLM calls are automatically shadowed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from prompt_shadow.adapters._common import enqueue_shadow_job, resolve_kafka
from prompt_shadow.config import ShadowConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional import — stub base class so this module is importable without
# llama-index-core installed.
# ---------------------------------------------------------------------------

try:
    from llama_index.core.callbacks.base_handler import BaseCallbackHandler
    from llama_index.core.callbacks.schema import CBEventType, EventPayload
    _LLAMA_INDEX_AVAILABLE = True
except ImportError:
    _LLAMA_INDEX_AVAILABLE = False

    class BaseCallbackHandler:  # type: ignore[no-redef]
        """Stub — install llama-index-core to use ShadowLlamaIndexHandler for real."""
        def __init__(self, event_starts_to_ignore=None, event_ends_to_ignore=None):
            pass

    class CBEventType:  # type: ignore[no-redef]
        LLM = type("LLM", (), {"value": "llm"})()

    class EventPayload:  # type: ignore[no-redef]
        MESSAGES = "messages"
        RESPONSE = "response"
        PROMPT = "prompt"
        COMPLETION = "completion"


# ---------------------------------------------------------------------------
# LlamaIndex message / response normalisation
# ---------------------------------------------------------------------------

_LI_ROLE_MAP: dict[str, str] = {
    "user": "user",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
}


def _li_msg_to_dict(msg: Any) -> dict:
    """Convert a LlamaIndex ChatMessage to a provider-agnostic dict."""
    role_raw = getattr(msg, "role", None)
    # MessageRole enum → .value; plain string → as-is
    role_str = role_raw.value if hasattr(role_raw, "value") else str(role_raw or "user")
    role = _LI_ROLE_MAP.get(role_str.lower(), role_str)
    content = getattr(msg, "content", "") or ""
    return {"role": role, "content": content}


def _normalize_li_response(response: Any) -> dict:
    """Extract normalised dict from a LlamaIndex ChatResponse."""
    try:
        # ChatResponse has .message (ChatMessage) and .raw (dict from provider)
        msg = getattr(response, "message", None)
        content: str = getattr(msg, "content", None) or getattr(response, "text", "") or ""

        raw: dict = getattr(response, "raw", None) or {}
        usage = raw.get("usage") or {}

        # Model name lives in raw.model (OpenAI) or response.additional_kwargs
        model: str = raw.get("model") or ""

        return {
            "content": content,
            "finish_reason": raw.get("choices", [{}])[0].get("finish_reason") if raw.get("choices") else None,
            "model": model,
            "prompt_tokens": usage.get("prompt_tokens") or usage.get("input_tokens"),
            "completion_tokens": usage.get("completion_tokens") or usage.get("output_tokens"),
        }
    except Exception:
        return {
            "content": str(response),
            "finish_reason": None,
            "model": None,
            "prompt_tokens": None,
            "completion_tokens": None,
        }


def _extract_li_provider(response: Any) -> str:
    """Best-effort provider detection from LlamaIndex response metadata."""
    raw: dict = getattr(response, "raw", None) or {}
    model: str = raw.get("model") or ""
    if "gpt" in model or "o1" in model or "o3" in model:
        return "openai"
    if "claude" in model:
        return "anthropic"
    if "gemini" in model:
        return "google"
    return "llama_index"


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class ShadowLlamaIndexHandler(BaseCallbackHandler):
    """LlamaIndex callback handler that shadows every LLM call to Kafka.

    Thread-safe. Compatible with LlamaIndex's legacy CallbackManager system
    (stable across v0.10+). Register via::

        Settings.callback_manager = CallbackManager([ShadowLlamaIndexHandler(config=...)])

    Critical invariant: on_event_end fires after the LlamaIndex response is
    returned to the caller — shadow job published with zero blocking overhead.
    """

    def __init__(
        self,
        config: ShadowConfig,
        bootstrap_servers: str = "",
        topic: str = "",
    ) -> None:
        if _LLAMA_INDEX_AVAILABLE:
            super().__init__(event_starts_to_ignore=[], event_ends_to_ignore=[])
        self._config = config
        servers, tpc = resolve_kafka(config)
        self._bootstrap_servers = bootstrap_servers or servers
        self._topic = topic or tpc
        # Keyed by event_id string. Created in on_event_start, popped in on_event_end.
        self._events: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Start hook — capture messages before the LLM call
    # ------------------------------------------------------------------

    def on_event_start(
        self,
        event_type: Any,
        payload: Optional[dict] = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        event_val = event_type.value if hasattr(event_type, "value") else str(event_type)
        if event_val != "llm":
            return event_id

        payload = payload or {}
        messages_raw = payload.get(EventPayload.MESSAGES) or []
        messages = [_li_msg_to_dict(m) for m in messages_raw]

        with self._lock:
            self._events[event_id] = {
                "messages": messages,
                "start": time.monotonic(),
            }
        return event_id

    # ------------------------------------------------------------------
    # End hook — publish shadow job (after caller has the response)
    # ------------------------------------------------------------------

    def on_event_end(
        self,
        event_type: Any,
        payload: Optional[dict] = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        event_val = event_type.value if hasattr(event_type, "value") else str(event_type)
        if event_val != "llm":
            return

        with self._lock:
            event = self._events.pop(event_id, None)
        if event is None:
            return

        payload = payload or {}
        response = payload.get(EventPayload.RESPONSE)
        if response is None:
            return

        latency_ms = int((time.monotonic() - event["start"]) * 1000)
        production_response = _normalize_li_response(response)

        enqueue_shadow_job(
            messages=event["messages"],
            model=production_response.get("model", ""),
            provider=_extract_li_provider(response),
            production_response=production_response,
            latency_ms=latency_ms,
            config=self._config,
            bootstrap_servers=self._bootstrap_servers,
            topic=self._topic,
        )

    # LlamaIndex's BaseCallbackHandler requires these to be implemented.
    def start_trace(self, trace_id: Optional[str] = None) -> None:
        pass

    def end_trace(
        self,
        trace_id: Optional[str] = None,
        trace_map: Optional[dict] = None,
    ) -> None:
        pass
