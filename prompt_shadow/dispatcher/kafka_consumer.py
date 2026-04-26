from __future__ import annotations

import json
import logging
import random
import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any

from prompt_shadow.dispatcher.shadow_job import ShadowJob
from prompt_shadow.dispatcher.worker import ShadowWorker
from prompt_shadow.logging_context import set_job_context

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BACKPRESSURE_LAG_THRESHOLD = 1_000   # messages behind before backpressure kicks in
_BACKPRESSURE_DROP_RATE = 0.50        # drop 50% of jobs under backpressure
_LAG_CHECK_INTERVAL_SEC = 5.0        # how often to re-measure consumer lag
_DEFAULT_POOL_SIZE = 8               # concurrent shadow calls per consumer process


class ShadowConsumer:
    """Kafka consumer group that dispatches shadow jobs to ShadowWorker.

    Delivery semantics: at-least-once. Offsets are committed per-batch after
    all jobs in the batch have completed (or been sent to the DLQ). A crash
    before commit replays the batch — the worker is idempotent on pair_id
    conflicts via bulk_create(ignore_conflicts=True).

    Concurrency: each poll batch is dispatched to a ThreadPoolExecutor
    (default 8 threads) so shadow API calls run in parallel rather than
    serially. Offsets are only committed once all futures in the batch have
    resolved, preserving the at-least-once guarantee.

    Backpressure: consumer lag is sampled every 5 s. When lag exceeds
    _BACKPRESSURE_LAG_THRESHOLD, 50 % of incoming jobs are dropped at the
    consumer level (before reaching the worker), reducing shadow API load.

    Graceful shutdown: call stop(). The run loop drains the current poll batch
    and commits before exiting — no in-flight jobs are silently lost.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        dlq_topic: str,
        group_id: str,
        worker: ShadowWorker,
        poll_timeout_ms: int = 1_000,
        max_retries: int = _MAX_RETRIES,
        pool_size: int = _DEFAULT_POOL_SIZE,
    ) -> None:
        self._bootstrap_servers = bootstrap_servers.split(",")
        self._topic = topic
        self._dlq_topic = dlq_topic
        self._group_id = group_id
        self._worker = worker
        self._poll_timeout_ms = poll_timeout_ms
        self._max_retries = max_retries
        self._pool_size = pool_size

        self._stop_event = threading.Event()
        self._consumer: Any = None
        self._dlq_producer: Any = None

        self._last_lag_check = 0.0
        self._cached_lag = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Blocking consume loop. Returns when stop() is called."""
        from kafka import KafkaConsumer, KafkaProducer

        self._consumer = KafkaConsumer(
            self._topic,
            bootstrap_servers=self._bootstrap_servers,
            group_id=self._group_id,
            enable_auto_commit=False,
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            auto_offset_reset="earliest",
        )
        self._dlq_producer = KafkaProducer(
            bootstrap_servers=self._bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )

        logger.info(
            "shadow consumer started topic=%s group=%s pool_size=%d",
            self._topic, self._group_id, self._pool_size,
        )
        try:
            with ThreadPoolExecutor(max_workers=self._pool_size) as pool:
                while not self._stop_event.is_set():
                    records = self._consumer.poll(timeout_ms=self._poll_timeout_ms)
                    if not records:
                        continue

                    # Submit all messages in this poll batch concurrently.
                    futures: list[tuple[Future, Any]] = []
                    for _tp, messages in records.items():
                        for message in messages:
                            fut = pool.submit(self._handle_message, message)
                            futures.append((fut, message))

                    # Wait for every job in the batch before committing offsets.
                    # This preserves at-least-once: a crash before commit replays
                    # the whole batch (workers are idempotent on pair_id).
                    for fut, _msg in futures:
                        try:
                            fut.result()
                        except Exception as exc:
                            logger.error("unexpected future error: %s", exc)

                    self._consumer.commit()
        finally:
            if self._consumer:
                self._consumer.close()
            if self._dlq_producer:
                self._dlq_producer.close()
            logger.info("shadow consumer stopped")

    def stop(self) -> None:
        """Signal the loop to exit after finishing the current poll batch."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _handle_message(self, message: Any) -> None:
        lag = self._get_lag()
        if lag > _BACKPRESSURE_LAG_THRESHOLD and random.random() > _BACKPRESSURE_DROP_RATE:
            logger.warning("backpressure drop lag=%d pair dropped", lag)
            return

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                job = ShadowJob.from_dict(message.value)
                set_job_context(job.pair_id, job.session_id, job.candidate_prompt_hash)
                self._worker.execute(job)
                return
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))

        logger.warning("max retries exceeded, sending to DLQ: %s", last_exc)
        self._publish_dlq(message, last_exc)

    def _publish_dlq(self, message: Any, exc: Exception | None) -> None:
        try:
            payload = {
                "original": message.value,
                "error": str(exc),
            }
            self._dlq_producer.send(self._dlq_topic, value=payload)
        except Exception as dlq_exc:
            logger.error("DLQ publish failed: %s", dlq_exc)

    def _get_lag(self) -> int:
        now = time.monotonic()
        if now - self._last_lag_check < _LAG_CHECK_INTERVAL_SEC:
            return self._cached_lag
        self._last_lag_check = now
        try:
            lag = 0
            for tp in self._consumer.assignment():
                end = self._consumer.end_offsets([tp]).get(tp, 0)
                committed = self._consumer.committed(tp) or 0
                lag += max(0, end - committed)
            self._cached_lag = lag
        except Exception:
            pass
        return self._cached_lag
