from __future__ import annotations

import logging
import threading

import pytest

from prompt_shadow.logging_context import (
    JobContextFilter,
    _candidate_hash_var,
    _pair_id_var,
    _session_id_var,
    set_job_context,
)


@pytest.fixture(autouse=True)
def _reset_context():
    _pair_id_var.set("")
    _session_id_var.set("")
    _candidate_hash_var.set("")
    yield
    _pair_id_var.set("")
    _session_id_var.set("")
    _candidate_hash_var.set("")


def _make_record(msg: str = "hello") -> logging.LogRecord:
    return logging.LogRecord(
        name="test", level=logging.INFO, pathname="", lineno=0,
        msg=msg, args=(), exc_info=None,
    )


# ---------------------------------------------------------------------------
# JobContextFilter — ContextVar injection into log records
# ---------------------------------------------------------------------------

class TestJobContextFilter:
    def test_filter_injects_pair_id(self):
        set_job_context("pair-abc")
        record = _make_record()
        JobContextFilter().filter(record)
        assert record.pair_id == "pair-abc"

    def test_filter_injects_session_and_hash(self):
        set_job_context("pair-xyz", session_id="sess-1", candidate_hash="c" * 64)
        record = _make_record()
        JobContextFilter().filter(record)
        assert record.session_id == "sess-1"
        assert record.candidate_hash == "c" * 64

    def test_filter_defaults_to_empty_strings(self):
        record = _make_record()
        JobContextFilter().filter(record)
        assert record.pair_id == ""
        assert record.session_id == ""
        assert record.candidate_hash == ""

    def test_filter_always_returns_true(self):
        record = logging.LogRecord(
            name="test", level=logging.WARNING, pathname="", lineno=0,
            msg="warn", args=(), exc_info=None,
        )
        assert JobContextFilter().filter(record) is True

    def test_set_job_context_none_values_become_empty_string(self):
        set_job_context("pair-1", session_id=None, candidate_hash=None)
        record = _make_record()
        JobContextFilter().filter(record)
        assert record.session_id == ""
        assert record.candidate_hash == ""

    def test_context_is_thread_local(self):
        set_job_context("main-pair")
        captured = {}

        def worker():
            set_job_context("worker-pair")
            captured["worker"] = _pair_id_var.get()

        t = threading.Thread(target=worker)
        t.start()
        t.join()

        assert captured["worker"] == "worker-pair"
        assert _pair_id_var.get() == "main-pair"
