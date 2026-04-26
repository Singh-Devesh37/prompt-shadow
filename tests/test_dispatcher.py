from __future__ import annotations

import inspect
import sys
import threading
import time
import uuid
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from prompt_shadow.config import ShadowConfig
from prompt_shadow.dispatcher.budget import BudgetGuard, estimate_cost
from prompt_shadow.dispatcher.circuit_breaker import CircuitBreaker, CircuitBreakerRegistry, CircuitState
from prompt_shadow.dispatcher.kafka_consumer import ShadowConsumer, _DEFAULT_POOL_SIZE
from prompt_shadow.dispatcher.rate_limiter import RateLimiter, TokenBucket
from prompt_shadow.dispatcher.sampling import should_sample
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.dispatcher.worker import ShadowWorker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_job(**overrides) -> ShadowJob:
    defaults = dict(
        pair_id=str(uuid.uuid4()),
        model="gpt-4o",
        provider="openai",
        messages=[{"role": "system", "content": "Old"}, {"role": "user", "content": "Hi"}],
        candidate_prompt="Be concise.",
        production_prompt_hash="aaa",
        candidate_prompt_hash="bbb",
        production_response={"content": "Hello!", "finish_reason": "stop"},
        production_latency_ms=150,
        production_prompt_tokens=10,
        production_completion_tokens=5,
        candidate_provider=None,
        candidate_model=None,
        session_id=None,
        turn_index=0,
        extra_kwargs={},
    )
    defaults.update(overrides)
    return ShadowJob(**defaults)


def _make_worker(**overrides) -> ShadowWorker:
    defaults = dict(
        circuit_registry=CircuitBreakerRegistry(),
        rate_limiter=RateLimiter(rate_limit_rpm=6000),
        budget_guard=BudgetGuard(daily_budget_usd=100.0),
        sample_rate=1.0,
    )
    defaults.update(overrides)
    return ShadowWorker(**defaults)


def _make_openai_response(content: str = "Shadow!") -> MagicMock:
    resp = MagicMock()
    resp.choices[0].message.content = content
    resp.choices[0].finish_reason = "stop"
    resp.model = "gpt-4o"
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    return resp


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

class TestSampling:
    def test_always_sample_at_1(self):
        assert all(should_sample(1.0) for _ in range(100))

    def test_never_sample_at_0(self):
        assert not any(should_sample(0.0) for _ in range(100))

    def test_probabilistic(self):
        results = [should_sample(0.5) for _ in range(1000)]
        rate = sum(results) / len(results)
        assert 0.35 < rate < 0.65  # within 3σ at n=1000


# ---------------------------------------------------------------------------
# Token bucket / rate limiter
# ---------------------------------------------------------------------------

class TestTokenBucket:
    def test_initial_tokens_fill_bucket(self):
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        acquired = sum(1 for _ in range(10) if bucket.acquire())
        assert acquired == 5

    def test_refills_over_time(self):
        bucket = TokenBucket(rate=100.0, capacity=1.0)
        assert bucket.acquire()
        assert not bucket.acquire()
        time.sleep(0.02)  # wait for ~2 tokens to refill
        assert bucket.acquire()

    def test_rate_limiter_independent_providers(self):
        limiter = RateLimiter(rate_limit_rpm=600)  # 3 rps effective (30%)
        results_a = sum(1 for _ in range(50) if limiter.acquire("openai"))
        results_b = sum(1 for _ in range(50) if limiter.acquire("anthropic"))
        assert results_a > 0
        assert results_b > 0
        assert results_a + results_b <= 100


# ---------------------------------------------------------------------------
# Budget guard
# ---------------------------------------------------------------------------

class TestBudgetGuard:
    def test_allows_within_budget(self):
        guard = BudgetGuard(daily_budget_usd=1.0)
        assert guard.check_and_reserve(0.50)

    def test_blocks_over_budget(self):
        guard = BudgetGuard(daily_budget_usd=0.10)
        guard.check_and_reserve(0.09)
        assert not guard.check_and_reserve(0.02)  # would exceed

    def test_spent_tracks_reservations(self):
        guard = BudgetGuard(daily_budget_usd=1.0)
        guard.check_and_reserve(0.30)
        guard.check_and_reserve(0.40)
        assert abs(guard.spent - 0.70) < 1e-9

    def test_record_actual_adjusts_spent(self):
        guard = BudgetGuard(daily_budget_usd=1.0)
        guard.check_and_reserve(0.10)   # reserved estimate
        guard.record_actual(0.07, 0.10)  # actual was cheaper
        assert abs(guard.spent - 0.07) < 1e-9

    def test_estimate_cost_known_model(self):
        cost = estimate_cost("gpt-4o", 1_000, 500)
        # 1000 prompt @ $2.50/M + 500 completion @ $10/M = 0.0025 + 0.005 = 0.0075
        assert abs(cost - 0.0075) < 1e-9

    def test_estimate_cost_unknown_model_uses_default(self):
        cost_unknown = estimate_cost("unknown-model-xyz", 1_000, 500)
        cost_default = estimate_cost("gpt-4o", 1_000, 500)
        assert cost_unknown == cost_default


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_starts_closed(self):
        cb = CircuitBreaker()
        assert cb.state == CircuitState.CLOSED
        assert not cb.is_open()

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert cb.is_open()

    def test_does_not_open_below_threshold(self):
        cb = CircuitBreaker(failure_threshold=5)
        for _ in range(4):
            cb.record_failure()
        assert cb.state == CircuitState.CLOSED

    def test_success_resets_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        cb.record_failure()  # count restarted — should not open yet
        assert cb.state == CircuitState.CLOSED

    def test_transitions_to_half_open_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=0.05, max_timeout=0.05)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        time.sleep(0.06)
        assert cb.state == CircuitState.HALF_OPEN

    def test_half_open_closes_on_success(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=0.05, max_timeout=0.05)
        cb.record_failure()
        time.sleep(0.06)
        _ = cb.state  # trigger transition
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_registry_returns_same_breaker(self):
        from prompt_shadow.dispatcher.circuit_breaker import CircuitBreakerRegistry
        reg = CircuitBreakerRegistry()
        assert reg.get("openai") is reg.get("openai")
        assert reg.get("openai") is not reg.get("anthropic")


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class TestShadowWorker:
    def _worker_with_openai(self, openai_client, **kwargs) -> ShadowWorker:
        return ShadowWorker(
            openai_client=openai_client,
            rate_limiter=RateLimiter(rate_limit_rpm=6000),  # high limit
            sample_rate=1.0,
            **kwargs,
        )

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_successful_execution_stores_pair(self, mock_model):
        openai = MagicMock()
        openai.chat.completions.create.return_value = _make_openai_response()
        worker = self._worker_with_openai(openai)

        result = worker.execute(_make_job())

        assert result is True
        mock_model.objects.create.assert_called_once()

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_sampled_out_skips_api_call(self, mock_model):
        openai = MagicMock()
        worker = ShadowWorker(openai_client=openai, sample_rate=0.0)

        result = worker.execute(_make_job())

        assert result is False
        openai.chat.completions.create.assert_not_called()
        mock_model.objects.create.assert_not_called()

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_open_circuit_skips_api_call(self, mock_model):
        openai = MagicMock()
        registry = MagicMock()
        registry.get.return_value.is_open.return_value = True
        worker = ShadowWorker(
            openai_client=openai,
            circuit_registry=registry,
            rate_limiter=RateLimiter(rate_limit_rpm=6000),
            sample_rate=1.0,
        )

        result = worker.execute(_make_job())

        assert result is False
        openai.chat.completions.create.assert_not_called()

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_budget_exhausted_skips_api_call(self, mock_model):
        openai = MagicMock()
        guard = BudgetGuard(daily_budget_usd=0.0)  # zero budget
        worker = self._worker_with_openai(openai, budget_guard=guard)

        result = worker.execute(_make_job())

        assert result is False
        openai.chat.completions.create.assert_not_called()

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_api_failure_records_circuit_failure(self, mock_model):
        openai = MagicMock()
        openai.chat.completions.create.side_effect = RuntimeError("timeout")
        registry = MagicMock()
        registry.get.return_value.is_open.return_value = False
        worker = ShadowWorker(
            openai_client=openai,
            circuit_registry=registry,
            rate_limiter=RateLimiter(rate_limit_rpm=6000),
            sample_rate=1.0,
        )

        result = worker.execute(_make_job())

        assert result is False
        registry.get.return_value.record_failure.assert_called_once()
        mock_model.objects.create.assert_not_called()

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_uses_candidate_prompt_for_shadow_call(self, mock_model):
        openai = MagicMock()
        openai.chat.completions.create.return_value = _make_openai_response()
        worker = self._worker_with_openai(openai)

        worker.execute(_make_job(candidate_prompt="Be concise."))

        call_kwargs = openai.chat.completions.create.call_args
        shadow_messages = call_kwargs.kwargs["messages"]
        system_msg = next(m for m in shadow_messages if m["role"] == "system")
        assert system_msg["content"] == "Be concise."

    @patch("prompt_shadow.store.models.ShadowPair")
    def test_store_failure_does_not_raise(self, mock_model):
        openai = MagicMock()
        openai.chat.completions.create.return_value = _make_openai_response()
        mock_model.objects.create.side_effect = Exception("DB down")
        worker = self._worker_with_openai(openai)

        # Should not raise despite DB failure
        result = worker.execute(_make_job())
        assert result is True  # API call succeeded; store failed silently


# ---------------------------------------------------------------------------
# Kafka consumer — DLQ and backpressure (no real Kafka needed)
# ---------------------------------------------------------------------------

class TestShadowConsumer:
    def _make_consumer(self, worker=None, max_retries=0) -> ShadowConsumer:
        return ShadowConsumer(
            bootstrap_servers="localhost:9092",
            topic="shadow-jobs",
            dlq_topic="shadow-jobs-dlq",
            group_id="test",
            worker=worker or MagicMock(),
            max_retries=max_retries,
        )

    def _make_message(self, **job_overrides) -> MagicMock:
        msg = MagicMock()
        msg.value = _make_job(**job_overrides).to_dict()
        return msg

    def test_worker_execute_called_on_valid_message(self):
        worker = MagicMock()
        consumer = self._make_consumer(worker=worker)
        consumer._dlq_producer = MagicMock()

        consumer._handle_message(self._make_message())

        worker.execute.assert_called_once()

    def test_dlq_published_when_worker_raises(self):
        worker = MagicMock()
        worker.execute.side_effect = Exception("boom")
        consumer = self._make_consumer(worker=worker, max_retries=0)
        consumer._dlq_producer = MagicMock()

        consumer._handle_message(self._make_message())

        consumer._dlq_producer.send.assert_called_once()
        call_args = consumer._dlq_producer.send.call_args
        assert call_args[0][0] == "shadow-jobs-dlq"
        payload = call_args[1]["value"]
        assert "error" in payload
        assert "original" in payload

    def test_dlq_published_only_after_max_retries(self):
        worker = MagicMock()
        worker.execute.side_effect = Exception("transient")
        consumer = self._make_consumer(worker=worker, max_retries=2)
        consumer._dlq_producer = MagicMock()

        with patch("time.sleep"):  # skip retry sleeps
            consumer._handle_message(self._make_message())

        assert worker.execute.call_count == 3   # initial + 2 retries
        consumer._dlq_producer.send.assert_called_once()

    def test_backpressure_drops_job(self):
        worker = MagicMock()
        consumer = self._make_consumer(worker=worker)
        consumer._dlq_producer = MagicMock()
        consumer._cached_lag = 2_000  # above threshold

        # With drop rate 0.5 and 200 messages, roughly half should be dropped.
        # Force determinism by patching random.
        with patch("prompt_shadow.dispatcher.kafka_consumer.random.random", return_value=0.8):
            # 0.8 > 0.5 (DROP_RATE) → drop
            consumer._handle_message(self._make_message())

        worker.execute.assert_not_called()

    def test_backpressure_passes_job_when_random_low(self):
        worker = MagicMock()
        consumer = self._make_consumer(worker=worker)
        consumer._dlq_producer = MagicMock()
        consumer._cached_lag = 2_000

        with patch("prompt_shadow.dispatcher.kafka_consumer.random.random", return_value=0.2):
            # 0.2 < 0.5 → pass through
            consumer._handle_message(self._make_message())

        worker.execute.assert_called_once()

    def test_stop_sets_event(self):
        consumer = self._make_consumer()
        assert not consumer._stop_event.is_set()
        consumer.stop()
        assert consumer._stop_event.is_set()


# ---------------------------------------------------------------------------
# num_dispatcher_processes — budget & rate division per process
# ---------------------------------------------------------------------------

class TestNumDispatcherProcesses:
    def test_config_default_is_one(self):
        cfg = ShadowConfig(candidate_prompt="p")
        assert cfg.num_dispatcher_processes == 1

    def test_config_accepts_valid_value(self):
        cfg = ShadowConfig(candidate_prompt="p", num_dispatcher_processes=4)
        assert cfg.num_dispatcher_processes == 4

    def test_config_rejects_zero(self):
        with pytest.raises(ValueError, match="num_dispatcher_processes"):
            ShadowConfig(candidate_prompt="p", num_dispatcher_processes=0)

    def test_config_rejects_negative(self):
        with pytest.raises(ValueError):
            ShadowConfig(candidate_prompt="p", num_dispatcher_processes=-1)

    def test_budget_guard_divides_by_num_processes(self):
        guard_single = BudgetGuard(daily_budget_usd=10.0, num_processes=1)
        guard_two = BudgetGuard(daily_budget_usd=10.0, num_processes=2)
        guard_five = BudgetGuard(daily_budget_usd=10.0, num_processes=5)

        assert guard_single.remaining == pytest.approx(10.0)
        assert guard_two.remaining == pytest.approx(5.0)
        assert guard_five.remaining == pytest.approx(2.0)

    def test_budget_guard_rejects_zero_processes(self):
        with pytest.raises(ValueError):
            BudgetGuard(daily_budget_usd=10.0, num_processes=0)

    def test_rate_limiter_divides_effective_rate_by_num_processes(self):
        limiter_single = RateLimiter(rate_limit_rpm=60, num_processes=1)
        limiter_two = RateLimiter(rate_limit_rpm=60, num_processes=2)

        assert limiter_single._rate == pytest.approx(0.30)
        assert limiter_two._rate == pytest.approx(0.15)

    def test_rate_limiter_rejects_zero_processes(self):
        with pytest.raises(ValueError):
            RateLimiter(rate_limit_rpm=60, num_processes=0)

    def test_budget_guard_three_processes_enforce_lower_spend(self):
        guard = BudgetGuard(daily_budget_usd=6.0, num_processes=3)
        assert guard.check_and_reserve(1.99)
        assert not guard.check_and_reserve(0.02)


# ---------------------------------------------------------------------------
# BudgetGuard.remaining — single lock, atomic read
# ---------------------------------------------------------------------------

class TestBudgetGuardRemaining:
    def test_remaining_equals_budget_minus_spent(self):
        guard = BudgetGuard(daily_budget_usd=10.0)
        guard.check_and_reserve(3.0)
        assert guard.remaining == pytest.approx(7.0)

    def test_remaining_never_goes_negative(self):
        guard = BudgetGuard(daily_budget_usd=1.0)
        guard.check_and_reserve(0.80)
        guard.record_actual(1.50, 0.80)
        assert guard.remaining == pytest.approx(0.0)

    def test_remaining_consistent_with_spent(self):
        guard = BudgetGuard(daily_budget_usd=5.0)
        guard.check_and_reserve(2.0)
        assert guard.remaining + guard.spent == pytest.approx(5.0)

    def test_remaining_reads_single_lock_no_deadlock(self):
        guard = BudgetGuard(daily_budget_usd=100.0)
        errors: list[Exception] = []

        def _read():
            try:
                for _ in range(50):
                    _ = guard.remaining
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_read) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert not errors, f"Unexpected exceptions: {errors}"


# ---------------------------------------------------------------------------
# ThreadPoolExecutor in Kafka consumer
# ---------------------------------------------------------------------------

class TestConsumerThreadPool:
    def test_default_pool_size_is_8(self):
        assert _DEFAULT_POOL_SIZE == 8

    def test_consumer_accepts_pool_size(self):
        worker = MagicMock(spec=ShadowWorker)
        consumer = ShadowConsumer(
            bootstrap_servers="localhost:9092",
            topic="shadow-jobs",
            dlq_topic="shadow-dlq",
            group_id="test",
            worker=worker,
            pool_size=16,
        )
        assert consumer._pool_size == 16

    def test_consumer_default_pool_size(self):
        worker = MagicMock(spec=ShadowWorker)
        consumer = ShadowConsumer(
            bootstrap_servers="localhost:9092",
            topic="t",
            dlq_topic="d",
            group_id="g",
            worker=worker,
        )
        assert consumer._pool_size == _DEFAULT_POOL_SIZE

    def test_messages_dispatched_to_thread_pool(self):
        worker = MagicMock(spec=ShadowWorker)
        worker.execute.return_value = True

        job = ShadowJob(
            pair_id=str(uuid.uuid4()),
            model="gpt-4o",
            provider="openai",
            messages=[{"role": "user", "content": "hi"}],
            candidate_prompt="new",
            production_prompt_hash="aaa",
            candidate_prompt_hash="bbb",
            production_response={"content": "ok"},
            production_latency_ms=100,
            production_prompt_tokens=10,
            production_completion_tokens=5,
        )

        mock_msg = MagicMock()
        mock_msg.value = job.to_dict()

        mock_consumer = MagicMock()
        mock_producer = MagicMock()

        consumer = ShadowConsumer(
            bootstrap_servers="localhost:9092",
            topic="t",
            dlq_topic="d",
            group_id="g",
            worker=worker,
            pool_size=3,
        )

        call_count = [0]

        def _poll(timeout_ms):
            call_count[0] += 1
            if call_count[0] == 1:
                return {"tp1": [mock_msg, mock_msg, mock_msg]}
            consumer.stop()
            return {}

        mock_consumer.poll.side_effect = _poll
        mock_consumer.assignment.return_value = []

        fake_kafka = ModuleType("kafka")
        fake_kafka.KafkaConsumer = MagicMock(return_value=mock_consumer)
        fake_kafka.KafkaProducer = MagicMock(return_value=mock_producer)

        with patch.dict(sys.modules, {"kafka": fake_kafka}):
            t = threading.Thread(target=consumer.run, daemon=True)
            t.start()
            t.join(timeout=5)

        assert worker.execute.call_count == 3
        mock_consumer.commit.assert_called_once()


# ---------------------------------------------------------------------------
# Worker gate helpers (SRP decomposition)
# ---------------------------------------------------------------------------

class TestPassEarlyGates:
    def test_passes_when_no_obstacles(self):
        worker = _make_worker()
        job = _make_job()
        with patch("prompt_shadow.dispatcher.worker.should_sample", return_value=True):
            with patch("prompt_shadow.store.models.CandidateConfig") as mock_cfg:
                mock_cfg.objects.filter.return_value.exists.return_value = False
                assert worker._pass_early_gates(job) is True

    def test_fails_on_sampling_out(self):
        worker = _make_worker(sample_rate=0.0)
        job = _make_job()
        with patch("prompt_shadow.dispatcher.worker.should_sample", return_value=False):
            assert worker._pass_early_gates(job) is False

    def test_fails_when_candidate_paused(self):
        worker = _make_worker()
        job = _make_job()
        with patch("prompt_shadow.dispatcher.worker.should_sample", return_value=True):
            with patch("prompt_shadow.store.models.CandidateConfig") as mock_cfg:
                mock_cfg.objects.filter.return_value.exists.return_value = True
                assert worker._pass_early_gates(job) is False

    def test_db_error_during_pause_check_continues(self):
        worker = _make_worker()
        job = _make_job()
        with patch("prompt_shadow.dispatcher.worker.should_sample", return_value=True):
            with patch("prompt_shadow.store.models.CandidateConfig") as mock_cfg:
                mock_cfg.objects.filter.return_value.exists.side_effect = Exception("DB down")
                assert worker._pass_early_gates(job) is True


class TestResolveShadowTarget:
    def test_uses_job_provider_model_when_no_candidate_override(self):
        worker = _make_worker()
        job = _make_job(provider="openai", model="gpt-4o", candidate_provider=None, candidate_model=None)
        provider, model = worker._resolve_shadow_target(job)
        assert provider == "openai"
        assert model == "gpt-4o"

    def test_uses_candidate_overrides_when_set(self):
        worker = _make_worker()
        job = _make_job(
            provider="openai", model="gpt-4o",
            candidate_provider="anthropic", candidate_model="claude-3-5-sonnet-20241022",
        )
        provider, model = worker._resolve_shadow_target(job)
        assert provider == "anthropic"
        assert model == "claude-3-5-sonnet-20241022"


class TestPassProviderGates:
    def test_passes_when_circuit_closed_and_rate_ok(self):
        worker = _make_worker()
        job = _make_job()
        assert worker._pass_provider_gates(job, "openai") is True

    def test_fails_when_circuit_open(self):
        worker = _make_worker()
        job = _make_job()
        breaker = worker._circuit_registry.get("openai")
        breaker._state = CircuitState.OPEN
        breaker._opened_at = time.monotonic()
        assert worker._pass_provider_gates(job, "openai") is False

    def test_fails_when_rate_limited(self):
        rl = RateLimiter(rate_limit_rpm=60)
        bucket = rl._bucket("openai")
        bucket._tokens = 0.0
        worker = _make_worker(rate_limiter=rl)
        job = _make_job()
        assert worker._pass_provider_gates(job, "openai") is False


class TestReserveBudget:
    def test_returns_estimated_cost_when_budget_available(self):
        worker = _make_worker()
        job = _make_job(production_prompt_tokens=100, production_completion_tokens=50)
        reserved = worker._reserve_budget("gpt-4o", job)
        assert reserved is not None
        assert reserved > 0.0

    def test_returns_none_when_budget_exhausted(self):
        guard = BudgetGuard(daily_budget_usd=0.0)
        worker = _make_worker(budget_guard=guard)
        job = _make_job()
        assert worker._reserve_budget("gpt-4o", job) is None

    def test_returns_estimated_cost_without_budget_guard(self):
        worker = _make_worker(budget_guard=None)
        job = _make_job(production_prompt_tokens=100, production_completion_tokens=50)
        reserved = worker._reserve_budget("gpt-4o", job)
        assert reserved is not None
        assert reserved >= 0.0

    def test_falls_back_to_defaults_on_missing_token_counts(self):
        worker = _make_worker()
        job = _make_job(production_prompt_tokens=None, production_completion_tokens=None)
        reserved = worker._reserve_budget("gpt-4o", job)
        assert reserved is not None


class TestReconcileBudget:
    def test_updates_guard_with_actual_cost(self):
        guard = BudgetGuard(daily_budget_usd=10.0)
        guard.check_and_reserve(0.50)
        worker = _make_worker(budget_guard=guard)
        worker._reconcile_budget(actual_cost=0.30, reserved=0.50)
        assert guard.spent == pytest.approx(0.30, abs=1e-6)

    def test_no_error_without_budget_guard(self):
        worker = _make_worker(budget_guard=None)
        worker._reconcile_budget(actual_cost=0.10, reserved=0.20)


class TestCallShadow:
    def test_returns_response_and_latency_on_success(self):
        mock_openai = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "shadow answer"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.model = "gpt-4o"
        mock_response.usage.prompt_tokens = 20
        mock_response.usage.completion_tokens = 10
        mock_openai.chat.completions.create.return_value = mock_response

        worker = _make_worker(openai_client=mock_openai)
        job = _make_job()

        with patch("prompt_shadow.metrics.shadow_circuit_breaker_state"):
            result = worker._call_shadow(job, "openai", "gpt-4o")

        assert result is not None
        response, latency_ms = result
        assert response["content"] == "shadow answer"
        assert latency_ms >= 0

    def test_returns_none_on_api_failure(self):
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.side_effect = RuntimeError("API error")

        worker = _make_worker(openai_client=mock_openai)
        job = _make_job()

        with patch("prompt_shadow.metrics.shadow_circuit_breaker_state"):
            result = worker._call_shadow(job, "openai", "gpt-4o")

        assert result is None

    def test_records_failure_on_circuit_breaker(self):
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.side_effect = RuntimeError("timeout")

        worker = _make_worker(openai_client=mock_openai)
        job = _make_job()

        breaker = worker._circuit_registry.get("openai")
        initial_failures = breaker._failure_count

        with patch("prompt_shadow.metrics.shadow_circuit_breaker_state"):
            worker._call_shadow(job, "openai", "gpt-4o")

        assert breaker._failure_count > initial_failures


# ---------------------------------------------------------------------------
# Circuit breaker — exponential backoff
# ---------------------------------------------------------------------------

class TestCircuitBreakerExponentialBackoff:
    def test_first_open_uses_base_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=30.0, max_timeout=300.0)
        cb.record_failure()
        assert cb._consecutive_open_count == 0
        assert cb._current_recovery_timeout() == pytest.approx(30.0)

    def test_probe_failure_doubles_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=0.01, max_timeout=300.0)
        cb.record_failure()
        time.sleep(0.02)
        _ = cb.state
        cb.record_failure()

        assert cb._consecutive_open_count == 1
        assert cb._current_recovery_timeout() == pytest.approx(0.02)

    def test_consecutive_probe_failures_cap_at_max_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=0.01, max_timeout=0.04)
        cb._consecutive_open_count = 10
        assert cb._current_recovery_timeout() == pytest.approx(0.04)

    def test_successful_probe_resets_backoff_counter(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=0.01, max_timeout=300.0)
        cb.record_failure()
        time.sleep(0.02)
        _ = cb.state
        cb.record_failure()
        time.sleep(0.03)
        _ = cb.state
        cb.record_success()

        assert cb._consecutive_open_count == 0
        assert cb.state == CircuitState.CLOSED

    def test_normal_failure_does_not_increment_backoff_counter(self):
        cb = CircuitBreaker(failure_threshold=3, base_timeout=30.0, max_timeout=300.0)
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        assert cb._consecutive_open_count == 0

    def test_timeout_increases_through_multiple_probe_failures(self):
        cb = CircuitBreaker(failure_threshold=1, base_timeout=0.01, max_timeout=1.0)

        cb.record_failure()
        assert cb._current_recovery_timeout() == pytest.approx(0.01)

        time.sleep(0.015)
        _ = cb.state
        cb.record_failure()
        assert cb._current_recovery_timeout() == pytest.approx(0.02)

        time.sleep(0.025)
        _ = cb.state
        cb.record_failure()
        assert cb._current_recovery_timeout() == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# ShadowJob frozen=True
# ---------------------------------------------------------------------------

class TestShadowJobFrozen:
    def _job(self, **overrides):
        defaults = dict(
            pair_id=str(uuid.uuid4()),
            model="gpt-4o",
            provider="openai",
            messages=[{"role": "user", "content": "hi"}],
            candidate_prompt="sys",
            production_prompt_hash="a" * 64,
            candidate_prompt_hash="b" * 64,
            production_response={"content": "ok"},
            production_latency_ms=100,
            production_prompt_tokens=10,
            production_completion_tokens=5,
        )
        defaults.update(overrides)
        return ShadowJob(**defaults)

    def test_mutation_raises(self):
        job = self._job()
        with pytest.raises((AttributeError, TypeError)):
            job.model = "gpt-3.5-turbo"  # type: ignore[misc]

    def test_all_fields_accessible_after_creation(self):
        job = self._job()
        assert job.model == "gpt-4o"
        assert job.provider == "openai"
        assert job.production_prompt_tokens == 10

    def test_to_json_round_trip(self):
        job = self._job()
        restored = ShadowJob.from_dict(job.to_dict())
        assert restored.pair_id == job.pair_id
        assert restored.model == job.model

    def test_default_factory_fields_work(self):
        job = self._job()
        assert isinstance(job.extra_kwargs, dict)
        assert job.created_at


# ---------------------------------------------------------------------------
# Prometheus metrics at module level in worker.py
# ---------------------------------------------------------------------------

class TestMetricsModuleLevel:
    def test_metrics_importable_at_module_level(self):
        import importlib

        worker_mod = importlib.import_module("prompt_shadow.dispatcher.worker")
        for name in (
            "shadow_budget_spent",
            "shadow_circuit_breaker_state",
            "shadow_job_latency",
            "shadow_pairs_stored",
        ):
            assert hasattr(worker_mod, name), f"{name} not at module level in worker.py"

    def test_no_inline_metric_imports_in_hot_methods(self):
        for method_name in ("_call_shadow", "_emit_metrics", "_store"):
            src = inspect.getsource(getattr(ShadowWorker, method_name))
            assert "from prompt_shadow.metrics import" not in src, (
                f"{method_name} still has an inline metric import"
            )
