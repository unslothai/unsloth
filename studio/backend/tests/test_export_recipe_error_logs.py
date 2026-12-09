# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import json
import queue
import sys

import pytest
import structlog

from core.export import orchestrator
from core.data_recipe.jobs import manager
from loggers.config import LogConfig
from run import _TeeStream
from utils.debug_log_reader import read_since, read_tail


@pytest.fixture
def exporter(monkeypatch):
    obj = orchestrator.ExportOrchestrator()
    monkeypatch.setattr(obj, "_ensure_subprocess_alive", lambda: True)
    monkeypatch.setattr(obj, "_send_cmd", lambda *_: None)
    return obj


@pytest.mark.parametrize(
    "outcome", ["missing worker", "changed checkpoint", "cancelled", "success"]
)
def test_export_preflight_and_success(exporter, monkeypatch, outcome):
    failures = []
    monkeypatch.setattr(orchestrator, "log_job_error", lambda *a: failures.append(a))
    monkeypatch.setattr(exporter, "_ensure_subprocess_alive", lambda: outcome != "missing worker")
    monkeypatch.setattr(exporter, "_wait_response", lambda *a, **kw: {"success": True})
    if outcome == "cancelled":
        exporter.cancel_export(expected_op_id = "op")
    ok, message, _ = exporter.export_gguf(
        save_directory = "out",
        expected_checkpoint = "another" if outcome == "changed checkpoint" else None,
        op_id = "op",
    )
    assert ok == (outcome == "success")
    if outcome in ("missing worker", "changed checkpoint"):
        assert failures == [("export.gguf", message, "op")]
        # A refused export has never replaced the last completed operation in the UI.
        assert exporter._last_op is None
    else:
        assert failures == []


@pytest.mark.parametrize(
    "outcome", ["timeout", "failed response", "legacy response", "success", "cancelled"]
)
def test_cleanup_records_diagnostic_without_changing_public_status(exporter, monkeypatch, outcome):
    failures = []
    monkeypatch.setattr(orchestrator, "log_job_error", lambda *a: failures.append(a))
    monkeypatch.setattr(exporter, "_shutdown_subprocess", lambda: True)
    exporter._active_op_id = "previous"
    exporter._cancel_requested = True  # Left over from a previous operation.

    def response(*args, **kwargs):
        if outcome == "timeout":
            raise RuntimeError("worker timed out")
        if outcome == "cancelled":
            exporter.cancel_export()
            raise RuntimeError("worker terminated")
        if outcome == "failed response":
            return {"success": False, "message": "cleanup refused"}
        return {"success": outcome == "success"}

    monkeypatch.setattr(exporter, "_wait_response", response)
    assert exporter.cleanup_memory() == (outcome == "success")
    assert exporter._last_op == {
        "seq": 1,
        "kind": "cleanup",
        "id": None,
        "status": outcome if outcome in ("success", "cancelled") else "error",
        "output_path": None,
        "error": None,
    }
    reasons = {
        "timeout": "worker timed out",
        "failed response": "cleanup refused",
        "legacy response": "The export worker could not clean up memory.",
    }
    assert failures == ([("export.cleanup", reasons[outcome], None)] if outcome in reasons else [])


def test_detached_console_does_not_interrupt_failed_jobs(tmp_path, monkeypatch, exporter):
    class ClosedConsole(io.StringIO):
        def write(self, data):
            raise BrokenPipeError("console disconnected")

    monkeypatch.setattr(
        exporter, "_wait_response", lambda *a, **kw: {"success": False, "message": "disk full"}
    )
    recipes = manager.JobManager()
    recipes._job = manager.Job(job_id = "recipe-2", status = "active")
    retired = []
    monkeypatch.setattr(recipes, "_retire_workflow_key", lambda job: retired.append(job.job_id))
    stream = recipes.subscribe("recipe-2")
    path = tmp_path / "server-test.log"
    path.touch()
    cursor = read_tail(path).cursor
    was_configured, previous = structlog.is_configured(), structlog.get_config()
    try:
        with path.open("a", encoding = "utf-8") as log, monkeypatch.context() as m:
            m.setattr(sys, "stdout", _TeeStream(ClosedConsole(), log))
            LogConfig.setup_logging(env = "production", quiet_progress_bars = False)
            assert exporter.export_gguf(save_directory = "out", op_id = "export-1") == (
                False,
                "disk full",
                None,
            )
            recipes._safe_handle_event(
                recipes._job,
                {
                    "type": manager.EVENT_JOB_ERROR,
                    "error": "provider failed",
                    "stack": "worker trace api_key=test-only",
                },
            )
            sys.stdout.flush()
    finally:
        if was_configured:
            structlog.configure(**previous)
        else:
            structlog.reset_defaults()

    assert not exporter.is_export_active() and exporter._active_op_id is None
    assert exporter._last_op["status"] == "error" and exporter._last_op["id"] == "export-1"
    assert recipes._job.status == "error" and retired == ["recipe-2"]
    assert stream._q.get_nowait()["type"] == manager.EVENT_JOB_ERROR
    with pytest.raises(queue.Empty):
        stream._q.get_nowait()
    records = [json.loads(line) for line in read_since(path, cursor).lines]
    assert [(r["operation"], r["error"]) for r in records] == [
        ("export.gguf", "disk full"),
        ("data recipe", "provider failed"),
    ]
    assert records[1]["stack"] == "worker trace api_key=<redacted>"
    assert "test-only" not in path.read_text()


@pytest.mark.parametrize("operation", ["load_checkpoint", "export", "cleanup"])
def test_exception_propagated_to_route_does_not_log_placeholder(exporter, monkeypatch, operation):
    failures = []
    monkeypatch.setattr(orchestrator, "log_job_error", lambda *a: failures.append(a))

    def broken(*args, **kwargs):
        raise ValueError("worker could not initialize")

    from utils import hardware

    monkeypatch.setattr(hardware, "gpu_ids_with_torch_kernels", lambda: [])
    monkeypatch.setattr(
        exporter, "_ensure_subprocess_alive", lambda: operation != "load_checkpoint"
    )
    monkeypatch.setattr(exporter, "_spawn_subprocess", broken)
    monkeypatch.setattr(exporter, "_send_cmd", broken)
    with pytest.raises(ValueError, match = "worker could not initialize"):
        if operation == "load_checkpoint":
            exporter.load_checkpoint("checkpoint", op_id = "id")
        elif operation == "export":
            exporter.export_gguf(save_directory = "out", op_id = "id")
        else:
            exporter.cleanup_memory()
    assert failures == []
    assert exporter._last_op["status"] == "error" and exporter._last_op["error"] is None
    assert not exporter.is_export_active()


def test_returned_worker_failure_still_logs_inside_outer_exception_handler(exporter, monkeypatch):
    failures = []
    monkeypatch.setattr(orchestrator, "log_job_error", lambda *a: failures.append(a))
    monkeypatch.setattr(
        exporter, "_wait_response", lambda *a, **kw: {"success": False, "message": None}
    )
    try:
        raise ValueError("unrelated outer exception")
    except ValueError:
        assert exporter.export_gguf(save_directory = "out", op_id = "id") == (False, None, None)
    assert failures == [("export.gguf", "", "id")]
