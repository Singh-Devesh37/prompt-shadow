"""Adapter tests for LangChain and LlamaIndex integrations.

Both test suites use lightweight mocks that mirror the real framework
objects, so these tests run without langchain-core or llama-index-core
installed. The mock shapes are derived directly from each framework's
public API contracts.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from prompt_shadow.config import ShadowConfig

CANDIDATE = "You are a concise support agent. Answer in 2-3 sentences."
CONFIG = ShadowConfig(
    candidate_prompt=CANDIDATE,
    kafka_bootstrap_servers="localhost:9092",
    kafka_topic="shadow-jobs",
)


# ===========================================================================
# Shared mock factories
# ===========================================================================

def _make_run_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# LangChain mock objects
# ---------------------------------------------------------------------------

def _lc_human_message(content: str) -> MagicMock:
    m = MagicMock()
    m.type = "human"
    m.content = content
    return m


def _lc_system_message(content: str) -> MagicMock:
    m = MagicMock()
    m.type = "system"
    m.content = content
    return m


def _lc_ai_message(content: str) -> MagicMock:
    m = MagicMock()
    m.type = "ai"
    m.content = content
    return m


def _lc_chat_generation(content: str, finish_reason: str = "stop") -> MagicMock:
    msg = _lc_ai_message(content)
    gen = MagicMock()
    gen.message = msg
    gen.text = content
    gen.generation_info = {"finish_reason": finish_reason}
    return gen


def _lc_llm_result(
    content: str = "Shadow response",
    model: str = "gpt-4o",
    prompt_tokens: int = 50,
    completion_tokens: int = 20,
) -> MagicMock:
    result = MagicMock()
    result.generations = [[_lc_chat_generation(content)]]
    result.llm_output = {
        "model_name": model,
        "token_usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }
    return result


def _lc_serialized(name: str = "ChatOpenAI", model: str = "gpt-4o") -> dict:
    return {
        "name": name,
        "kwargs": {"model_name": model},
    }


# ---------------------------------------------------------------------------
# LlamaIndex mock objects
# ---------------------------------------------------------------------------

def _li_message(role_str: str, content: str) -> MagicMock:
    role = MagicMock()
    role.value = role_str
    msg = MagicMock()
    msg.role = role
    msg.content = content
    return msg


def _li_chat_response(
    content: str = "Shadow response",
    model: str = "gpt-4o",
    prompt_tokens: int = 50,
    completion_tokens: int = 20,
) -> MagicMock:
    msg = MagicMock()
    msg.content = content

    response = MagicMock()
    response.message = msg
    response.text = content
    response.raw = {
        "model": model,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
        "choices": [{"finish_reason": "stop"}],
    }
    return response


# ===========================================================================
# LangChain Adapter tests
# ===========================================================================

class TestShadowCallbackHandler:

    def _make_handler(self):
        from prompt_shadow.adapters.langchain import ShadowCallbackHandler
        return ShadowCallbackHandler(config=CONFIG)

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_chat_model_start_then_end_publishes_job(self, mock_publish):
        handler = self._make_handler()
        run_id = _make_run_id()
        messages = [[_lc_system_message("You are helpful."), _lc_human_message("Hello")]]
        serialized = _lc_serialized("ChatOpenAI", "gpt-4o")

        handler.on_chat_model_start(serialized, messages, run_id=run_id)
        handler.on_llm_end(_lc_llm_result("The answer."), run_id=run_id)

        mock_publish.assert_called_once()
        job = mock_publish.call_args[0][0]
        assert job.provider == "openai"
        assert job.model == "gpt-4o"
        assert job.candidate_prompt == CANDIDATE
        # System message correctly extracted.
        assert any(m["role"] == "system" for m in job.messages)
        assert any(m["role"] == "user" for m in job.messages)

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_production_response_content_captured(self, mock_publish):
        handler = self._make_handler()
        run_id = _make_run_id()
        handler.on_chat_model_start(_lc_serialized(), [[_lc_human_message("q")]], run_id=run_id)
        handler.on_llm_end(_lc_llm_result("Exact production content."), run_id=run_id)

        job = mock_publish.call_args[0][0]
        assert job.production_response["content"] == "Exact production content."

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_token_counts_captured(self, mock_publish):
        handler = self._make_handler()
        run_id = _make_run_id()
        handler.on_chat_model_start(_lc_serialized(), [[_lc_human_message("q")]], run_id=run_id)
        handler.on_llm_end(_lc_llm_result(prompt_tokens=77, completion_tokens=33), run_id=run_id)

        job = mock_publish.call_args[0][0]
        assert job.production_prompt_tokens == 77
        assert job.production_completion_tokens == 33

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_on_llm_start_text_model_publishes_job(self, mock_publish):
        """Non-chat (text) LLM path — prompts wrapped as user messages."""
        handler = self._make_handler()
        run_id = _make_run_id()
        handler.on_llm_start(_lc_serialized("OpenAI"), ["Tell me about Paris."], run_id=run_id)
        handler.on_llm_end(_lc_llm_result("Paris is beautiful."), run_id=run_id)

        mock_publish.assert_called_once()
        job = mock_publish.call_args[0][0]
        assert job.messages[0]["role"] == "user"
        assert "Paris" in job.messages[0]["content"]

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_on_llm_error_discards_run_no_publish(self, mock_publish):
        """Error in LLM call → run state cleaned up, no job published."""
        handler = self._make_handler()
        run_id = _make_run_id()
        handler.on_chat_model_start(_lc_serialized(), [[_lc_human_message("q")]], run_id=run_id)
        handler.on_llm_error(RuntimeError("provider down"), run_id=run_id)

        mock_publish.assert_not_called()
        # Internal state cleaned up — a subsequent on_llm_end is a no-op.
        handler.on_llm_end(_lc_llm_result(), run_id=run_id)
        mock_publish.assert_not_called()

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_orphan_llm_end_without_start_is_silent(self, mock_publish):
        """on_llm_end with unknown run_id → silently ignored."""
        handler = self._make_handler()
        handler.on_llm_end(_lc_llm_result(), run_id="unknown-run-id")
        mock_publish.assert_not_called()

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_concurrent_runs_do_not_interfere(self, mock_publish):
        """Two simultaneous runs with different run_ids produce two separate jobs."""
        handler = self._make_handler()
        run_a, run_b = _make_run_id(), _make_run_id()

        handler.on_chat_model_start(_lc_serialized(), [[_lc_human_message("Q1")]], run_id=run_a)
        handler.on_chat_model_start(_lc_serialized(), [[_lc_human_message("Q2")]], run_id=run_b)
        handler.on_llm_end(_lc_llm_result("Answer 1"), run_id=run_a)
        handler.on_llm_end(_lc_llm_result("Answer 2"), run_id=run_b)

        assert mock_publish.call_count == 2
        contents = {call.args[0].production_response["content"] for call in mock_publish.call_args_list}
        assert contents == {"Answer 1", "Answer 2"}

    def test_provider_detection_openai(self):
        from prompt_shadow.adapters.langchain import _extract_provider
        assert _extract_provider({"name": "ChatOpenAI"}) == "openai"
        assert _extract_provider({"name": "OpenAI"}) == "openai"

    def test_provider_detection_anthropic(self):
        from prompt_shadow.adapters.langchain import _extract_provider
        assert _extract_provider({"name": "ChatAnthropic"}) == "anthropic"

    def test_provider_detection_unknown(self):
        from prompt_shadow.adapters.langchain import _extract_provider
        assert _extract_provider({"name": "CustomModel"}) == "langchain"

    def test_message_role_normalisation(self):
        from prompt_shadow.adapters.langchain import _lc_msg_to_dict
        assert _lc_msg_to_dict(_lc_human_message("hi"))["role"] == "user"
        assert _lc_msg_to_dict(_lc_system_message("sys"))["role"] == "system"
        assert _lc_msg_to_dict(_lc_ai_message("bye"))["role"] == "assistant"

    def test_model_extraction_from_serialized(self):
        from prompt_shadow.adapters.langchain import _extract_model
        assert _extract_model({"kwargs": {"model_name": "gpt-4o"}}) == "gpt-4o"
        assert _extract_model({"kwargs": {"model": "claude-3"}}) == "claude-3"
        assert _extract_model({"name": "FallbackName", "kwargs": {}}) == "FallbackName"

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_anthropic_provider_detected_from_serialized_name(self, mock_publish):
        handler = self._make_handler()
        run_id = _make_run_id()
        handler.on_chat_model_start(
            _lc_serialized("ChatAnthropic", "claude-sonnet-4-6"),
            [[_lc_human_message("q")]],
            run_id=run_id,
        )
        handler.on_llm_end(_lc_llm_result(), run_id=run_id)
        job = mock_publish.call_args[0][0]
        assert job.provider == "anthropic"

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_session_id_propagated_from_config(self, mock_publish):
        config = ShadowConfig(
            candidate_prompt=CANDIDATE,
            kafka_bootstrap_servers="localhost:9092",
            kafka_topic="shadow-jobs",
            session_id="session-abc",
        )
        from prompt_shadow.adapters.langchain import ShadowCallbackHandler
        handler = ShadowCallbackHandler(config=config)
        run_id = _make_run_id()
        handler.on_chat_model_start(_lc_serialized(), [[_lc_human_message("q")]], run_id=run_id)
        handler.on_llm_end(_lc_llm_result(), run_id=run_id)
        job = mock_publish.call_args[0][0]
        assert job.session_id == "session-abc"


# ===========================================================================
# LlamaIndex Adapter tests
# ===========================================================================

class TestShadowLlamaIndexHandler:

    def _make_handler(self):
        from prompt_shadow.adapters.llama_index import ShadowLlamaIndexHandler
        return ShadowLlamaIndexHandler(config=CONFIG)

    def _llm_event_type(self):
        """Return a CBEventType-like object with value='llm'."""
        et = MagicMock()
        et.value = "llm"
        return et

    def _other_event_type(self):
        et = MagicMock()
        et.value = "embedding"
        return et

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_llm_event_start_then_end_publishes_job(self, mock_publish):
        handler = self._make_handler()
        event_id = str(uuid.uuid4())
        messages = [
            _li_message("system", "You are helpful."),
            _li_message("user", "What is the capital of France?"),
        ]
        et = self._llm_event_type()

        handler.on_event_start(et, payload={"messages": messages}, event_id=event_id)
        handler.on_event_end(et, payload={"response": _li_chat_response("Paris.")}, event_id=event_id)

        mock_publish.assert_called_once()
        job = mock_publish.call_args[0][0]
        assert job.candidate_prompt == CANDIDATE
        assert any(m["role"] == "system" for m in job.messages)
        assert any(m["role"] == "user" for m in job.messages)

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_non_llm_events_ignored(self, mock_publish):
        handler = self._make_handler()
        event_id = str(uuid.uuid4())
        et = self._other_event_type()

        handler.on_event_start(et, payload={"messages": []}, event_id=event_id)
        handler.on_event_end(et, payload={"response": _li_chat_response()}, event_id=event_id)

        mock_publish.assert_not_called()

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_production_response_content_captured(self, mock_publish):
        handler = self._make_handler()
        event_id = str(uuid.uuid4())
        et = self._llm_event_type()

        handler.on_event_start(et, payload={"messages": [_li_message("user", "q")]}, event_id=event_id)
        handler.on_event_end(et, payload={"response": _li_chat_response("Exact content.")}, event_id=event_id)

        job = mock_publish.call_args[0][0]
        assert job.production_response["content"] == "Exact content."

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_token_counts_captured(self, mock_publish):
        handler = self._make_handler()
        event_id = str(uuid.uuid4())
        et = self._llm_event_type()

        handler.on_event_start(et, payload={"messages": [_li_message("user", "q")]}, event_id=event_id)
        handler.on_event_end(et, payload={"response": _li_chat_response(prompt_tokens=88, completion_tokens=44)}, event_id=event_id)

        job = mock_publish.call_args[0][0]
        assert job.production_prompt_tokens == 88
        assert job.production_completion_tokens == 44

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_orphan_event_end_without_start_is_silent(self, mock_publish):
        handler = self._make_handler()
        et = self._llm_event_type()
        handler.on_event_end(et, payload={"response": _li_chat_response()}, event_id="ghost-id")
        mock_publish.assert_not_called()

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_missing_response_in_payload_is_silent(self, mock_publish):
        handler = self._make_handler()
        event_id = str(uuid.uuid4())
        et = self._llm_event_type()

        handler.on_event_start(et, payload={"messages": [_li_message("user", "q")]}, event_id=event_id)
        handler.on_event_end(et, payload={}, event_id=event_id)  # no "response" key

        mock_publish.assert_not_called()

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_concurrent_events_do_not_interfere(self, mock_publish):
        handler = self._make_handler()
        id_a, id_b = str(uuid.uuid4()), str(uuid.uuid4())
        et = self._llm_event_type()

        handler.on_event_start(et, payload={"messages": [_li_message("user", "Q1")]}, event_id=id_a)
        handler.on_event_start(et, payload={"messages": [_li_message("user", "Q2")]}, event_id=id_b)
        handler.on_event_end(et, payload={"response": _li_chat_response("A1")}, event_id=id_a)
        handler.on_event_end(et, payload={"response": _li_chat_response("A2")}, event_id=id_b)

        assert mock_publish.call_count == 2
        contents = {call.args[0].production_response["content"] for call in mock_publish.call_args_list}
        assert contents == {"A1", "A2"}

    def test_role_normalisation(self):
        from prompt_shadow.adapters.llama_index import _li_msg_to_dict
        assert _li_msg_to_dict(_li_message("user", "hi"))["role"] == "user"
        assert _li_msg_to_dict(_li_message("assistant", "hi"))["role"] == "assistant"
        assert _li_msg_to_dict(_li_message("system", "hi"))["role"] == "system"

    def test_provider_detection_from_model_name(self):
        from prompt_shadow.adapters.llama_index import _extract_li_provider
        openai_resp = _li_chat_response(model="gpt-4o")
        assert _extract_li_provider(openai_resp) == "openai"

        claude_resp = _li_chat_response(model="claude-sonnet-4-6")
        assert _extract_li_provider(claude_resp) == "anthropic"

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_session_id_propagated_from_config(self, mock_publish):
        config = ShadowConfig(
            candidate_prompt=CANDIDATE,
            kafka_bootstrap_servers="localhost:9092",
            kafka_topic="shadow-jobs",
            session_id="li-session-xyz",
        )
        from prompt_shadow.adapters.llama_index import ShadowLlamaIndexHandler
        handler = ShadowLlamaIndexHandler(config=config)
        event_id = str(uuid.uuid4())
        et = self._llm_event_type()

        handler.on_event_start(et, payload={"messages": [_li_message("user", "q")]}, event_id=event_id)
        handler.on_event_end(et, payload={"response": _li_chat_response()}, event_id=event_id)

        job = mock_publish.call_args[0][0]
        assert job.session_id == "li-session-xyz"

    def test_start_trace_and_end_trace_are_no_ops(self):
        """Required by LlamaIndex's BaseCallbackHandler interface."""
        handler = self._make_handler()
        handler.start_trace("trace-1")
        handler.end_trace("trace-1", trace_map={})


# ===========================================================================
# _common helper tests
# ===========================================================================

class TestEnqueueShadowJob:

    @patch("prompt_shadow.adapters._common.publish_shadow_job")
    def test_enqueue_builds_correct_job(self, mock_publish):
        from prompt_shadow.adapters._common import enqueue_shadow_job
        from prompt_shadow.interceptor.prompt_substitution import hash_prompt

        messages = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}]
        enqueue_shadow_job(
            messages=messages,
            model="gpt-4o",
            provider="openai",
            production_response={"content": "Hello!", "prompt_tokens": 10, "completion_tokens": 5},
            latency_ms=120,
            config=CONFIG,
            bootstrap_servers="localhost:9092",
            topic="shadow-jobs",
        )

        mock_publish.assert_called_once()
        job = mock_publish.call_args[0][0]
        assert job.model == "gpt-4o"
        assert job.provider == "openai"
        assert job.candidate_prompt == CANDIDATE
        assert job.candidate_prompt_hash == hash_prompt(CANDIDATE)
        assert job.production_prompt_hash == hash_prompt("You are helpful.")
        assert job.production_latency_ms == 120
        assert job.production_prompt_tokens == 10
        assert job.production_completion_tokens == 5

    @patch("prompt_shadow.adapters._common.publish_shadow_job", side_effect=RuntimeError("kafka down"))
    def test_enqueue_silently_swallows_publish_errors(self, mock_publish):
        """Even if Kafka publish raises, enqueue_shadow_job must not propagate."""
        from prompt_shadow.adapters._common import enqueue_shadow_job
        enqueue_shadow_job(
            messages=[{"role": "user", "content": "q"}],
            model="gpt-4o",
            provider="openai",
            production_response={"content": "r"},
            latency_ms=50,
            config=CONFIG,
            bootstrap_servers="localhost:9092",
            topic="shadow-jobs",
        )
        # No exception raised — test passes if we reach this line.
