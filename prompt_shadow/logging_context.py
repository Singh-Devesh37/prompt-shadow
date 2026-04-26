from __future__ import annotations

import contextvars
import logging

_pair_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("pair_id", default="")
_session_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("session_id", default="")
_candidate_hash_var: contextvars.ContextVar[str] = contextvars.ContextVar("candidate_hash", default="")


def set_job_context(
    pair_id: str,
    session_id: str | None = None,
    candidate_hash: str | None = None,
) -> None:
    """Set correlation fields for the current thread/task. Call at job entry points."""
    _pair_id_var.set(pair_id)
    _session_id_var.set(session_id or "")
    _candidate_hash_var.set(candidate_hash or "")


class JobContextFilter(logging.Filter):
    """Injects pair_id, session_id, and candidate_hash into every log record.

    Wire into Django's LOGGING config so every prompt_shadow logger
    automatically includes these fields without manual threading.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.pair_id = _pair_id_var.get()
        record.session_id = _session_id_var.get()
        record.candidate_hash = _candidate_hash_var.get()
        return True
