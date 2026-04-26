"""LangChain adapter for prompt-shadow.

Install: pip install "prompt-shadow[langchain]"

Usage::

    from prompt_shadow import ShadowConfig
    from prompt_shadow.adapters.langchain import ShadowCallbackHandler
    from langchain_openai import ChatOpenAI

    handler = ShadowCallbackHandler(
        config=ShadowConfig(candidate_prompt="You are a concise agent.")
    )
    llm = ChatOpenAI(model="gpt-4o", callbacks=[handler])
    response = llm.invoke("What is your return policy?")
    # ↑ Production response returned immediately.
    # ↑ Shadow job published to Kafka in on_llm_end — after the caller already has the response.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from prompt_shadow.adapters._common import enqueue_shadow_job, resolve_kafka
from prompt_shadow.config import ShadowConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional import — stub base class so this module is importable without
# langchain-core installed. The stub satisfies the class definition; missing
# langchain internals only surface when the handler is wired into a real chain.
# ---------------------------------------------------------------------------

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.outputs import LLMResult
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False

    class BaseCallbackHandler:  # type: ignore[no-redef]
        """Stub — install langchain-core to use ShadowCallbackHandler for real."""

    class LLMResult:  # type: ignore[no-redef]
        generations: list = []
        llm_output: dict | None = None


# ---------------------------------------------------------------------------
# LangChain message role normalisation
# ---------------------------------------------------------------------------

_LC_ROLE_MAP: dict[str, str] = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
}


def _lc_msg_to_dict(msg: Any) -> dict:
    """Convert a LangChain BaseMessage to a provider-agnostic dict."""
    raw_type = getattr(msg, "type", "") or ""
    role = _LC_ROLE_MAP.get(raw_type, raw_type or "user")
    content = getattr(msg, "content", "") or ""
    return {"role": role, "content": content}


def _extract_model(serialized: dict) -> str:
    kwargs = serialized.get("kwargs", {})
    return kwargs.get("model_name") or kwargs.get("model") or serialized.get("name", "")


def _extract_provider(serialized: dict) -> str:
    name = (serialized.get("name") or serialized.get("id", [""])[-1] or "").lower()
    if "openai" in name:
        return "openai"
    if "anthropic" in name:
        return "anthropic"
    if "gemini" in name or "google" in name:
        return "google"
    return "langchain"


def _normalize_llm_result(response: Any) -> dict:
    """Extract a normalised response dict from a LangChain LLMResult."""
    try:
        gen = response.generations[0][0]
        # ChatGeneration carries a .message; plain Generation carries .text.
        msg = getattr(gen, "message", None)
        content: str = (
            getattr(msg, "content", None)
            or getattr(gen, "text", None)
            or ""
        )
        gen_info: dict = getattr(gen, "generation_info", None) or {}
        llm_output: dict = response.llm_output or {}
        usage: dict = llm_output.get("token_usage") or llm_output.get("usage") or {}
        return {
            "content": content,
            "finish_reason": gen_info.get("finish_reason"),
            "model": llm_output.get("model_name") or llm_output.get("model"),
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


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class ShadowCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that shadows every LLM call to Kafka.

    Thread-safe — one handler instance can be shared across concurrent chains.
    State per run_id is stored only between on_llm_start/on_chat_model_start and
    on_llm_end, then immediately discarded.

    Critical invariant: on_llm_end fires *after* the caller already has the
    LangChain response — shadow job is published with zero blocking overhead.
    """

    def __init__(
        self,
        config: ShadowConfig,
        bootstrap_servers: str = "",
        topic: str = "",
    ) -> None:
        if _LANGCHAIN_AVAILABLE:
            super().__init__()
        self._config = config
        servers, tpc = resolve_kafka(config)
        self._bootstrap_servers = bootstrap_servers or servers
        self._topic = topic or tpc
        # Keyed by str(run_id). Entries are created in on_*_start and
        # consumed (popped) in on_llm_end / on_llm_error.
        self._runs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Start hooks — capture messages + model before the call
    # ------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict,
        messages: list[list[Any]],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        """Fired by ChatModel before the API call. Captures the message list."""
        # messages is List[List[BaseMessage]] — one inner list per prompt batch.
        # In practice each invoke() call has exactly one batch.
        flat = [_lc_msg_to_dict(m) for m in (messages[0] if messages else [])]
        with self._lock:
            self._runs[str(run_id)] = {
                "messages": flat,
                "model": _extract_model(serialized),
                "provider": _extract_provider(serialized),
                "start": time.monotonic(),
            }

    def on_llm_start(
        self,
        serialized: dict,
        prompts: list[str],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        """Fired by text (non-chat) LLMs. Wraps each prompt as a user message."""
        flat = [{"role": "user", "content": p} for p in prompts[:1]]
        with self._lock:
            self._runs[str(run_id)] = {
                "messages": flat,
                "model": _extract_model(serialized),
                "provider": _extract_provider(serialized),
                "start": time.monotonic(),
            }

    # ------------------------------------------------------------------
    # End hook — publish shadow job (after caller has the response)
    # ------------------------------------------------------------------

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        """Fired after the LLM response is returned to the caller."""
        run_key = str(run_id)
        with self._lock:
            run = self._runs.pop(run_key, None)
        if run is None:
            return

        latency_ms = int((time.monotonic() - run["start"]) * 1000)
        production_response = _normalize_llm_result(response)

        enqueue_shadow_job(
            messages=run["messages"],
            model=run["model"] or production_response.get("model", ""),
            provider=run["provider"],
            production_response=production_response,
            latency_ms=latency_ms,
            config=self._config,
            bootstrap_servers=self._bootstrap_servers,
            topic=self._topic,
        )

    def on_llm_error(self, error: Any, *, run_id: Any, **kwargs: Any) -> None:
        """Clean up run state on error — no job published."""
        with self._lock:
            self._runs.pop(str(run_id), None)
        logger.debug("LLM error in shadow handler run_id=%s: %s", run_id, error)
