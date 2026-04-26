from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Any

from prompt_shadow.dispatcher.budget import BudgetGuard, estimate_cost
from prompt_shadow.dispatcher.circuit_breaker import CircuitBreakerRegistry
from prompt_shadow.dispatcher.rate_limiter import RateLimiter
from prompt_shadow.dispatcher.sampling import should_sample
from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.interceptor.prompt_substitution import substitute_candidate_prompt
from prompt_shadow.logging_context import set_job_context
from prompt_shadow.metrics import (
    shadow_budget_spent,
    shadow_circuit_breaker_state,
    shadow_job_latency,
    shadow_pairs_stored,
)

logger = logging.getLogger(__name__)


class ShadowWorker:
    """Executes shadow calls from a ShadowJob. All errors are caught and logged —
    nothing is ever re-raised to the caller.

    Gate order: sampling → pause → circuit breaker → rate limiter → budget → API call → store.
    """

    def __init__(
        self,
        openai_client: Any | None = None,
        anthropic_client: Any | None = None,
        circuit_registry: CircuitBreakerRegistry | None = None,
        rate_limiter: RateLimiter | None = None,
        budget_guard: BudgetGuard | None = None,
        sample_rate: float = 1.0,
    ) -> None:
        self._openai = openai_client
        self._anthropic = anthropic_client
        self._circuit_registry = circuit_registry or CircuitBreakerRegistry()
        self._rate_limiter = rate_limiter or RateLimiter()
        self._budget_guard = budget_guard
        self._sample_rate = sample_rate

    def execute(self, job: ShadowJob) -> bool:
        """Execute one shadow job. Returns True if dispatched, False if skipped/failed."""
        set_job_context(job.pair_id, job.session_id, job.candidate_prompt_hash)
        try:
            return self._execute(job)
        except Exception as exc:
            logger.warning("shadow worker unexpected error pair_id=%s: %s", job.pair_id, exc)
            return False

    # ---------------------------------------------------------------------------
    # Orchestration
    # ---------------------------------------------------------------------------

    def _execute(self, job: ShadowJob) -> bool:
        if not self._pass_early_gates(job):
            return False

        provider, model = self._resolve_shadow_target(job)

        if not self._pass_provider_gates(job, provider):
            return False

        reserved = self._reserve_budget(model, job)
        if reserved is None:
            return False

        result = self._call_shadow(job, provider, model)
        if result is None:
            self._reconcile_budget(0.0, reserved)
            return False

        response, latency_ms = result
        actual_cost = estimate_cost(
            model,
            response.get("prompt_tokens") or 0,
            response.get("completion_tokens") or 0,
        )
        self._reconcile_budget(actual_cost, reserved)
        self._emit_metrics(provider, model, latency_ms, self._circuit_registry.get(provider))
        self._store(job, response, latency_ms, actual_cost, provider, model)
        return True

    # ---------------------------------------------------------------------------
    # Single-responsibility helpers
    # ---------------------------------------------------------------------------

    def _pass_early_gates(self, job: ShadowJob) -> bool:
        """Sampling + candidate-pause gate. No provider context needed."""
        if not should_sample(self._sample_rate):
            logger.debug("sampled out pair_id=%s", job.pair_id)
            return False

        try:
            from prompt_shadow.store.models import CandidateConfig
            if CandidateConfig.objects.filter(
                candidate_prompt_hash=job.candidate_prompt_hash,
                is_paused=True,
            ).exists():
                logger.debug("candidate paused, skipping pair_id=%s", job.pair_id)
                return False
        except Exception:
            pass  # DB unavailable during pause check — continue with execution

        return True

    def _resolve_shadow_target(self, job: ShadowJob) -> tuple[str, str]:
        """Return the (provider, model) the shadow call should use."""
        return job.candidate_provider or job.provider, job.candidate_model or job.model

    def _pass_provider_gates(self, job: ShadowJob, provider: str) -> bool:
        """Circuit-breaker + rate-limiter gate for the resolved provider."""
        breaker = self._circuit_registry.get(provider)
        if breaker.is_open():
            logger.warning("circuit open provider=%s pair_id=%s", provider, job.pair_id)
            return False

        if not self._rate_limiter.acquire(provider):
            logger.warning("rate limit hit provider=%s pair_id=%s", provider, job.pair_id)
            return False

        return True

    def _reserve_budget(self, model: str, job: ShadowJob) -> float | None:
        """Estimate cost and reserve it. Returns reserved amount, or None if exhausted."""
        prompt_tokens = job.production_prompt_tokens or 500
        completion_tokens = job.production_completion_tokens or 200
        estimated_cost = estimate_cost(model, prompt_tokens, completion_tokens)

        if self._budget_guard and not self._budget_guard.check_and_reserve(estimated_cost):
            logger.warning("budget exhausted pair_id=%s", job.pair_id)
            return None

        return estimated_cost

    def _call_shadow(
        self, job: ShadowJob, provider: str, model: str
    ) -> tuple[dict, int] | None:
        """Execute the shadow API call. Returns (response, latency_ms) or None on failure."""
        shadow_messages = substitute_candidate_prompt(job.messages, job.candidate_prompt)
        try:
            start = time.monotonic()
            response = self._call_provider(job, shadow_messages, provider, model)
            latency_ms = int((time.monotonic() - start) * 1000)
            self._circuit_registry.get(provider).record_success()
            return response, latency_ms
        except Exception as exc:
            breaker = self._circuit_registry.get(provider)
            breaker.record_failure()
            shadow_circuit_breaker_state.labels(provider=provider).set(
                2 if breaker.is_open() else 0
            )
            logger.warning("shadow call failed pair_id=%s provider=%s: %s", job.pair_id, provider, exc)
            return None

    def _reconcile_budget(self, actual_cost: float, reserved: float) -> None:
        """Update the budget guard with the actual spend vs the original reservation."""
        if self._budget_guard:
            self._budget_guard.record_actual(actual_cost, reserved)

    def _emit_metrics(
        self, provider: str, model: str, latency_ms: int, breaker: Any
    ) -> None:
        """Emit Prometheus metrics for a successful shadow call."""
        shadow_job_latency.labels(provider=provider, model=model).observe(latency_ms)
        shadow_circuit_breaker_state.labels(provider=provider).set(0)  # closed
        if self._budget_guard:
            shadow_budget_spent.set(self._budget_guard.spent)

    def _store(
        self,
        job: ShadowJob,
        response: dict,
        latency_ms: int,
        actual_cost: float,
        provider: str,
        model: str,
    ) -> None:
        """Persist the shadow pair and increment the stored-pairs counter."""
        try:
            self._store_pair(job, response, latency_ms, actual_cost, provider, model)
            shadow_pairs_stored.inc()
        except Exception as exc:
            logger.warning("store failed pair_id=%s: %s", job.pair_id, exc)

    # ---------------------------------------------------------------------------
    # Provider dispatch + storage (unchanged)
    # ---------------------------------------------------------------------------

    def _call_provider(
        self,
        job: ShadowJob,
        shadow_messages: list[dict],
        shadow_provider: str,
        shadow_model: str,
    ) -> dict:
        kwargs = {**job.extra_kwargs, "model": shadow_model}

        if shadow_provider == "openai":
            if self._openai is None:
                raise RuntimeError("No OpenAI client configured on worker")
            response = self._openai.chat.completions.create(messages=shadow_messages, **kwargs)
            return _normalize_openai(response)

        if shadow_provider == "anthropic":
            if self._anthropic is None:
                raise RuntimeError("No Anthropic client configured on worker")
            system = next((m["content"] for m in shadow_messages if m["role"] == "system"), None)
            user_msgs = [m for m in shadow_messages if m["role"] != "system"]
            if system:
                kwargs["system"] = system
            response = self._anthropic.messages.create(messages=user_msgs, **kwargs)
            return _normalize_anthropic(response)

        raise ValueError(f"Unknown provider: {shadow_provider!r}")

    def _store_pair(
        self,
        job: ShadowJob,
        shadow_response: dict,
        shadow_latency_ms: int,
        actual_cost: float,
        shadow_provider: str,
        shadow_model: str,
    ) -> None:
        from prompt_shadow.store.models import ShadowPair

        ShadowPair.objects.create(
            id=job.pair_id,
            session_id=job.session_id,
            turn_index=job.turn_index,
            production_prompt_hash=job.production_prompt_hash,
            candidate_prompt_hash=job.candidate_prompt_hash,
            request_payload={"messages": job.messages, "model": job.model, **job.extra_kwargs},
            production_response=job.production_response,
            shadow_response=shadow_response,
            production_latency_ms=job.production_latency_ms,
            shadow_latency_ms=shadow_latency_ms,
            production_prompt_tokens=job.production_prompt_tokens,
            production_completion_tokens=job.production_completion_tokens,
            shadow_prompt_tokens=shadow_response.get("prompt_tokens"),
            shadow_completion_tokens=shadow_response.get("completion_tokens"),
            shadow_cost_usd=Decimal(str(actual_cost)),
            shadow_model=shadow_model if job.candidate_model else None,
            shadow_provider=shadow_provider if job.candidate_provider else None,
        )


# ---------------------------------------------------------------------------
# Provider response normalisation
# ---------------------------------------------------------------------------

def _normalize_openai(response: Any) -> dict:
    try:
        usage = response.usage
        return {
            "content": response.choices[0].message.content or "",
            "finish_reason": response.choices[0].finish_reason,
            "model": response.model,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
        }
    except Exception:
        return {"content": str(response), "finish_reason": None, "model": None,
                "prompt_tokens": None, "completion_tokens": None}


def _normalize_anthropic(response: Any) -> dict:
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
        return {"content": str(response), "finish_reason": None, "model": None,
                "prompt_tokens": None, "completion_tokens": None}
