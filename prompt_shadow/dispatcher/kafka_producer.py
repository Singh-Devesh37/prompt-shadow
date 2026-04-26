from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prompt_shadow.dispatcher.shadow_job import ShadowJob

logger = logging.getLogger(__name__)

# Module-level singleton — KafkaProducer is thread-safe.
_producer = None


def _get_producer(bootstrap_servers: str):
    global _producer
    if _producer is None:
        from kafka import KafkaProducer

        _producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers.split(","),
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            acks="all",
            retries=3,
            linger_ms=5,  # micro-batch: amortises network round-trips at low extra latency
        )
    return _producer


def publish_shadow_job(job: "ShadowJob", bootstrap_servers: str, topic: str) -> None:
    """Publish job to Kafka. Never raises — logs a warning on failure."""
    try:
        producer = _get_producer(bootstrap_servers)
        producer.send(topic, value=job.to_dict(), key=job.pair_id)
        from prompt_shadow.metrics import shadow_jobs_published
        shadow_jobs_published.labels(provider=job.provider).inc()
    except Exception as exc:
        logger.warning("shadow_job publish failed pair_id=%s: %s", job.pair_id, exc)


def reset_producer() -> None:
    """Close and clear the singleton — used in tests."""
    global _producer
    if _producer is not None:
        try:
            _producer.close(timeout=1)
        except Exception:
            pass
        _producer = None
