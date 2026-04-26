from __future__ import annotations

"""Prometheus metrics for the shadow dispatcher and comparison pipeline.

All metrics are optional — if prometheus_client is not installed, every
call here is a no-op so the rest of the codebase never needs try/except.
"""

try:
    from prometheus_client import Counter, Gauge, Histogram

    shadow_jobs_published = Counter(
        "shadow_jobs_published_total",
        "Total shadow jobs published to Kafka",
        ["provider"],
    )

    shadow_job_latency = Histogram(
        "shadow_job_latency_ms",
        "Shadow call latency in milliseconds",
        ["provider", "model"],
        buckets=[50, 100, 250, 500, 1000, 2500, 5000, 10000],
    )

    shadow_budget_spent = Gauge(
        "shadow_budget_spent_usd",
        "Daily shadow budget spent in USD",
    )

    shadow_circuit_breaker_state = Gauge(
        "shadow_circuit_breaker_state",
        "Circuit breaker state: 0=closed, 1=half_open, 2=open",
        ["provider"],
    )

    shadow_pairs_stored = Counter(
        "shadow_pairs_stored_total",
        "Total shadow pairs written to the database",
    )

    shadow_consumer_lag = Gauge(
        "shadow_consumer_lag_messages",
        "Kafka consumer lag (messages behind head)",
    )

    _ENABLED = True

except ImportError:  # pragma: no cover
    _ENABLED = False

    class _Noop:
        def labels(self, **_):
            return self
        def inc(self, *_):
            pass
        def observe(self, *_):
            pass
        def set(self, *_):
            pass

    shadow_jobs_published = _Noop()
    shadow_job_latency = _Noop()
    shadow_budget_spent = _Noop()
    shadow_circuit_breaker_state = _Noop()
    shadow_pairs_stored = _Noop()
    shadow_consumer_lag = _Noop()
