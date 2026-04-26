from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from prompt_shadow import ShadowClient, ShadowConfig
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.interceptor.prompt_substitution import (
    extract_system_prompt,
    hash_prompt,
    substitute_candidate_prompt,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _openai_response(content: str = "Hello!") -> MagicMock:
    resp = MagicMock()
    resp.choices[0].message.content = content
    resp.choices[0].finish_reason = "stop"
    resp.model = "gpt-4o"
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    return resp


def _make_client(candidate: str = "You are a concise agent.") -> tuple[ShadowClient, MagicMock]:
    primary = MagicMock()
    primary.chat.completions.create.return_value = _openai_response()
    config = ShadowConfig(
        candidate_prompt=candidate,
        kafka_bootstrap_servers="localhost:9092",
        kafka_topic="test-topic",
    )
    return ShadowClient(primary_client=primary, config=config), primary


# ---------------------------------------------------------------------------
# prompt_substitution
# ---------------------------------------------------------------------------

class TestPromptSubstitution:
    def test_replaces_existing_system_message(self):
        msgs = [{"role": "system", "content": "Old"}, {"role": "user", "content": "Hi"}]
        result = substitute_candidate_prompt(msgs, "New")
        assert result[0]["content"] == "New"
        assert result[1]["role"] == "user"

    def test_preserves_extra_system_fields(self):
        msgs = [{"role": "system", "content": "Old", "name": "agent"}]
        result = substitute_candidate_prompt(msgs, "New")
        assert result[0]["name"] == "agent"

    def test_prepends_when_no_system_message(self):
        msgs = [{"role": "user", "content": "Hi"}]
        result = substitute_candidate_prompt(msgs, "New")
        assert result[0] == {"role": "system", "content": "New"}
        assert result[1]["role"] == "user"

    def test_does_not_mutate_original(self):
        msgs = [{"role": "system", "content": "Original"}]
        substitute_candidate_prompt(msgs, "New")
        assert msgs[0]["content"] == "Original"

    def test_hash_is_deterministic(self):
        assert hash_prompt("foo") == hash_prompt("foo")
        assert hash_prompt("foo") != hash_prompt("bar")

    def test_hash_is_64_hex_chars(self):
        assert len(hash_prompt("anything")) == 64

    def test_extract_system_prompt_found(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        assert extract_system_prompt(msgs) == "sys"

    def test_extract_system_prompt_missing(self):
        msgs = [{"role": "user", "content": "hi"}]
        assert extract_system_prompt(msgs) == ""


# ---------------------------------------------------------------------------
# ShadowJob serialisation
# ---------------------------------------------------------------------------

class TestShadowJob:
    def _sample_job(self) -> ShadowJob:
        return ShadowJob(
            pair_id="abc-123",
            model="gpt-4o",
            provider="openai",
            messages=[{"role": "user", "content": "hi"}],
            candidate_prompt="Be concise.",
            production_prompt_hash="aaa",
            candidate_prompt_hash="bbb",
            production_response={"content": "Hello!", "finish_reason": "stop"},
            production_latency_ms=120,
            production_prompt_tokens=10,
            production_completion_tokens=5,
        )

    def test_to_dict_round_trip(self):
        job = self._sample_job()
        restored = ShadowJob.from_dict(job.to_dict())
        assert restored.pair_id == job.pair_id
        assert restored.candidate_prompt == job.candidate_prompt

    def test_to_json_is_valid(self):
        import json
        job = self._sample_job()
        parsed = json.loads(job.to_json())
        assert parsed["pair_id"] == "abc-123"


# ---------------------------------------------------------------------------
# ShadowClient — non-streaming
# ---------------------------------------------------------------------------

class TestShadowClientNonStreaming:
    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_returns_primary_response_unchanged(self, mock_pub):
        client, primary = _make_client()
        msgs = [{"role": "system", "content": "Old"}, {"role": "user", "content": "Hi"}]
        expected = primary.chat.completions.create.return_value

        result = client.chat.completions.create(model="gpt-4o", messages=msgs)

        assert result is expected

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_publishes_exactly_one_job(self, mock_pub):
        client, _ = _make_client()
        msgs = [{"role": "system", "content": "Old"}, {"role": "user", "content": "Hi"}]
        client.chat.completions.create(model="gpt-4o", messages=msgs)

        assert mock_pub.call_count == 1

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_job_fields_are_correct(self, mock_pub):
        client, _ = _make_client("Be concise.")
        msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}]
        client.chat.completions.create(model="gpt-4o", messages=msgs)

        job: ShadowJob = mock_pub.call_args[0][0]
        assert isinstance(job, ShadowJob)
        assert job.provider == "openai"
        assert job.model == "gpt-4o"
        assert job.candidate_prompt == "Be concise."
        assert job.production_prompt_hash == hash_prompt("You are helpful.")
        assert job.candidate_prompt_hash == hash_prompt("Be concise.")
        assert job.production_response["content"] == "Hello!"
        assert job.production_latency_ms >= 0

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_session_id_propagated(self, mock_pub):
        primary = MagicMock()
        primary.chat.completions.create.return_value = _openai_response()
        config = ShadowConfig(
            candidate_prompt="Be concise.",
            kafka_bootstrap_servers="localhost:9092",
            kafka_topic="test-topic",
            session_id="session-xyz",
        )
        client = ShadowClient(primary_client=primary, config=config)
        client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "Hi"}])

        job: ShadowJob = mock_pub.call_args[0][0]
        assert job.session_id == "session-xyz"

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_publish_failure_does_not_raise(self, mock_pub):
        mock_pub.side_effect = Exception("Kafka down")
        client, primary = _make_client()
        expected = primary.chat.completions.create.return_value

        result = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "Hi"}]
        )
        assert result is expected  # primary response still returned

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_extra_kwargs_stored_in_job(self, mock_pub):
        client, _ = _make_client()
        client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.7,
            max_tokens=100,
        )
        job: ShadowJob = mock_pub.call_args[0][0]
        assert job.extra_kwargs["temperature"] == 0.7
        assert job.extra_kwargs["max_tokens"] == 100
        assert "messages" not in job.extra_kwargs
        assert "model" not in job.extra_kwargs


# ---------------------------------------------------------------------------
# ShadowClient — streaming
# ---------------------------------------------------------------------------

def _openai_stream_chunks(content: str = "Hello world") -> list[MagicMock]:
    chunks = []
    for word in content.split():
        c = MagicMock()
        c.choices[0].delta.content = word + " "
        c.choices[0].finish_reason = None
        c.model = None
        c.usage = None
        chunks.append(c)
    # final chunk with finish_reason
    last = MagicMock()
    last.choices[0].delta.content = None
    last.choices[0].finish_reason = "stop"
    last.model = "gpt-4o"
    last.usage = None
    chunks.append(last)
    return chunks


class TestShadowClientStreaming:
    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_all_chunks_yielded(self, mock_pub):
        primary = MagicMock()
        chunks = _openai_stream_chunks("Hello world")
        primary.chat.completions.create.return_value = iter(chunks)
        config = ShadowConfig(
            candidate_prompt="Be concise.",
            kafka_bootstrap_servers="localhost:9092",
            kafka_topic="test-topic",
        )
        client = ShadowClient(primary_client=primary, config=config)

        received = list(
            client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        assert len(received) == len(chunks)

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_job_published_after_stream_exhausted(self, mock_pub):
        primary = MagicMock()
        chunks = _openai_stream_chunks("Hello world")
        primary.chat.completions.create.return_value = iter(chunks)
        config = ShadowConfig(
            candidate_prompt="Be concise.",
            kafka_bootstrap_servers="localhost:9092",
            kafka_topic="test-topic",
        )
        client = ShadowClient(primary_client=primary, config=config)

        stream = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        assert mock_pub.call_count == 0  # not yet published mid-stream
        list(stream)                     # exhaust
        assert mock_pub.call_count == 1

    @patch("prompt_shadow.interceptor.openai_client.publish_shadow_job")
    def test_accumulated_content_in_job(self, mock_pub):
        primary = MagicMock()
        primary.chat.completions.create.return_value = iter(_openai_stream_chunks("Hello world"))
        config = ShadowConfig(
            candidate_prompt="Be concise.",
            kafka_bootstrap_servers="localhost:9092",
            kafka_topic="test-topic",
        )
        client = ShadowClient(primary_client=primary, config=config)
        list(client.chat.completions.create(model="gpt-4o", messages=[], stream=True))

        job: ShadowJob = mock_pub.call_args[0][0]
        assert "Hello" in job.production_response["content"]
        assert "world" in job.production_response["content"]
