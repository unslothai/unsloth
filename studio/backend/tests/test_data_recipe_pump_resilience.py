# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A handler error must not kill the pump, or the job stays active and its workflow key never retires."""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.data_recipe.jobs.manager import JobManager  # noqa: E402
from core.data_recipe.jobs.types import Job  # noqa: E402


class _FakeProc:
    def __init__(self, alive: bool = True):
        self._alive = alive

    def is_alive(self):
        return self._alive

    def terminate(self):
        self._alive = False


class _ScriptedQueue:
    def __init__(self, events):
        self._events = list(events)

    def get(self, timeout = None):
        if self._events:
            return self._events.pop(0)
        raise queue.Empty

    def get_nowait(self):
        if self._events:
            return self._events.pop(0)
        raise queue.Empty


def _wait_until(predicate, timeout = 5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _manager_with_active_job():
    m = JobManager.__new__(JobManager)
    m._lock = threading.Lock()
    job = Job(job_id = "job-test")
    job.status = "active"
    m._job = job
    m._proc = _FakeProc(alive = True)
    m._mp_q = _ScriptedQueue([])
    return m


def test_pump_survives_handler_exception_and_still_finalizes(monkeypatch):
    m = _manager_with_active_job()
    handled: list = []

    def fake_handle(job, event):
        if event.get("type") == "boom":
            raise RuntimeError("malformed log line")
        handled.append(event.get("type"))

    emitted: list = []
    retired: list = []
    monkeypatch.setattr(m, "_handle_event", fake_handle)
    monkeypatch.setattr(m, "_emit", lambda e: emitted.append(e))
    monkeypatch.setattr(m, "_retire_workflow_key", lambda j: retired.append(j))

    m._mp_q = _ScriptedQueue(
        [{"type": "boom"}, {"type": "log"}, {"type": "boom"}, {"type": "progress"}]
    )

    pump = threading.Thread(target = m._pump_loop, daemon = True)
    pump.start()
    try:
        assert _wait_until(
            lambda: handled == ["log", "progress"]
        ), "pump must keep processing events after a handler raises"
        assert pump.is_alive()
    finally:
        m._proc._alive = False
        pump.join(timeout = 5)

    assert not pump.is_alive()
    assert m._job.status == "error"
    assert retired and retired[0] is m._job


def test_pump_finalizes_when_drain_raises(monkeypatch):
    m = _manager_with_active_job()
    monkeypatch.setattr(m, "_emit", lambda e: None)
    retired: list = []
    monkeypatch.setattr(m, "_retire_workflow_key", lambda j: retired.append(j))

    class _BadDrainQueue:
        def get(self, timeout = None):
            raise queue.Empty

        def get_nowait(self):
            raise RuntimeError("corrupt drain payload")

    m._proc = _FakeProc(alive = False)
    m._mp_q = _BadDrainQueue()

    m._pump_loop()

    assert m._job.status == "error"
    assert retired and retired[0] is m._job


def test_pump_finalizes_when_read_keeps_raising_on_dead_worker(monkeypatch):
    m = _manager_with_active_job()
    monkeypatch.setattr(m, "_emit", lambda e: None)
    retired: list = []
    monkeypatch.setattr(m, "_retire_workflow_key", lambda j: retired.append(j))

    class _BrokenReadQueue:
        def get(self, timeout = None):
            raise RuntimeError("broken queue pipe")

        def get_nowait(self):
            raise queue.Empty

    m._proc = _FakeProc(alive = False)
    m._mp_q = _BrokenReadQueue()

    pump = threading.Thread(target = m._pump_loop, daemon = True)
    pump.start()
    pump.join(timeout = 5)
    assert not pump.is_alive(), "pump must finalize a dead worker even when reads keep raising"
    assert m._job.status == "error"
    assert retired and retired[0] is m._job


def test_finished_pump_leaves_the_next_run_alone(monkeypatch):
    # Run 1's worker exits and run 2 starts before run 1's pump notices: run 1's pump must
    # finalize run 1 only, not fail run 2 and revoke the key run 2's worker is about to use.
    m = _manager_with_active_job()
    first = m._job
    first.status = "completed"
    first.internal_api_key_id = 1
    m._proc._alive = False
    emitted: list = []
    monkeypatch.setattr(m, "_emit", lambda e: emitted.append(e))
    revoked: list = []

    class _Storage:
        @staticmethod
        def revoke_internal_api_key(key_id):
            revoked.append(key_id)

    import auth

    monkeypatch.setattr(auth, "storage", _Storage, raising = False)
    second = Job(job_id = "job-next")
    second.status = "pending"
    second.internal_api_key_id = 2
    second_q = _ScriptedQueue([])

    class _NextRunStartsDuringRead:
        def get(self, timeout = None):
            with m._lock:  # what start() does for run 2
                m._job, m._proc, m._mp_q = second, _FakeProc(alive = True), second_q
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    m._mp_q = _NextRunStartsDuringRead()
    pump = threading.Thread(target = m._pump_loop, daemon = True)
    pump.start()
    pump.join(timeout = 5)

    assert not pump.is_alive(), "run 1's pump must stop instead of serving run 2's queue"
    assert second.status == "pending" and second.error is None
    assert second.internal_api_key_id == 2 and 2 not in revoked
    assert emitted == []


def test_cancel_wins_over_a_start_still_queued_in_the_worker_pipe(monkeypatch):
    m = _manager_with_active_job()
    m._job.status = "pending"
    emitted: list = []
    retired: list = []
    monkeypatch.setattr(m, "_emit", lambda e: emitted.append(e))
    monkeypatch.setattr(m, "_retire_workflow_key", lambda j: retired.append(j))
    m._mp_q = _ScriptedQueue(
        [{"type": "job.started", "artifact_path": "/tmp/late", "execution_type": "full"}]
    )

    assert m.cancel("job-test") is True
    assert m._job.status == "cancelling"
    m._pump_loop()

    assert m._job.status == "cancelled"
    assert m._job.error is None
    assert m._job.artifact_path is None
    assert [e.get("type") for e in emitted] == ["job.cancelling", "job.cancelled"]
    assert retired and retired[0] is m._job


@pytest.mark.parametrize("status", ["completed", "error"])
def test_cancel_in_the_teardown_window_keeps_the_terminal_status(monkeypatch, status):
    # The worker has already reported job.completed/job.error but has not exited yet: a cancel
    # landing in that window must not flip the settled run to cancelling, or the pump finalizes
    # it as cancelled and rewrites finished_at.
    m = _manager_with_active_job()
    m._job.status = status
    m._job.finished_at = 123.0
    emitted: list = []
    retired: list = []
    monkeypatch.setattr(m, "_emit", lambda e: emitted.append(e))
    monkeypatch.setattr(m, "_retire_workflow_key", lambda j: retired.append(j))

    assert m.cancel("job-test") is True
    assert m._job.status == status
    assert m._job.finished_at == 123.0
    assert m._proc._alive, "a finishing worker must not be terminated for its settled job"
    assert emitted == []

    m._proc._alive = False
    m._pump_loop()
    assert m._job.status == status
    assert retired == []


def test_normal_start_and_completed_events_still_apply(monkeypatch):
    m = _manager_with_active_job()
    m._job.status = "pending"
    emitted: list = []
    retired: list = []
    monkeypatch.setattr(m, "_emit", lambda e: emitted.append(e))
    monkeypatch.setattr(m, "_retire_workflow_key", lambda j: retired.append(j))
    m._proc._alive = False
    m._mp_q = _ScriptedQueue(
        [
            {"type": "job.started", "artifact_path": "/tmp/run", "execution_type": "full"},
            {
                "type": "job.completed",
                "artifact_path": "/tmp/run",
                "execution_type": "full",
                "analysis": {"rows": 3},
            },
        ]
    )

    m._pump_loop()

    assert m._job.status == "completed"
    assert m._job.error is None
    assert m._job.artifact_path == "/tmp/run"
    assert m._job.execution_type == "full"
    assert m._job.analysis == {"rows": 3}
    assert [e.get("type") for e in emitted] == ["job.started", "job.completed"]
    assert retired and retired[0] is m._job


def test_worker_error_is_logged_once_with_stack_and_key_is_retired(monkeypatch):
    from core.data_recipe.jobs import manager

    m = _manager_with_active_job()
    failures, retired, events = [], [], []
    monkeypatch.setattr(manager, "log_job_error", lambda *a, **kw: failures.append((a, kw)))
    monkeypatch.setattr(m, "_retire_workflow_key", lambda job: retired.append(job.job_id))
    monkeypatch.setattr(m, "_emit", lambda event: events.append(event["type"]))
    m._proc._alive = False
    err = {
        "type": manager.EVENT_JOB_ERROR,
        "error": "provider unavailable",
        "stack": "worker trace",
    }
    m._mp_q = _ScriptedQueue([err, err])
    m._pump_loop()
    assert failures == [(("data recipe", err["error"], m._job.job_id), {"stack": "worker trace"})]
    assert retired == [m._job.job_id]
    assert events == [manager.EVENT_JOB_ERROR]


def test_terminal_event_does_not_leak_into_successor_job_started_during_key_retire(monkeypatch):
    from core.data_recipe.jobs import manager

    m = manager.JobManager()
    job1 = Job(job_id = "job-test", status = "active", internal_api_key_id = 42)
    m._job = job1
    job2 = Job(job_id = "job-successor", status = "active")

    # Simulate a successor job starting while job1's _retire_workflow_key performs SQLite I/O.
    def _start_successor_during_retire(job):
        assert job is job1
        with m._lock:
            m._job = job2
            m._events.clear()
            m._seq = 0
            m._emit({"type": "job.enqueued", "job_id": job2.job_id})

    monkeypatch.setattr(m, "_retire_workflow_key", _start_successor_during_retire)

    m._handle_event(
        job1,
        {
            "type": manager.EVENT_JOB_COMPLETED,
            "job_id": job1.job_id,
            "dataset": [{"x": 1}],
        },
    )

    assert m._job is job2
    assert list(m._events) == [{"type": "job.enqueued", "job_id": job2.job_id, "seq": 1}]
