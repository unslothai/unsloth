# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import os
import sys

import structlog

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from core.training.diffusion_training_service import DiffusionTrainingService
from loggers.config import LogConfig
from run import _TeeStream
from utils.api_errors import install_api_error_handlers
from utils.debug_log_reader import read_since, read_tail
from utils.debug_log_sources import default_source_id, resolve_source_id


def test_training_failures_reach_live_settings_log(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    path = tmp_path / "logs" / "server" / f"server-test-pid{os.getpid()}.log"
    path.parent.mkdir(parents = True)
    app = FastAPI()
    install_api_error_handlers(app)

    @app.post("/api/train/start")
    def start(steps: int):
        raise HTTPException(409, detail = {"message": "another job is active"})

    with path.open("w", encoding = "utf-8") as sink, monkeypatch.context() as m:
        m.setattr(sys, "stdout", _TeeStream(io.StringIO(), sink))
        was_configured = structlog.is_configured()
        previous = structlog.get_config()
        try:
            LogConfig.setup_logging(env = "production", quiet_progress_bars = False)
            selected = resolve_source_id(default_source_id())
            assert selected == path
            cursor = read_tail(selected).cursor
            client = TestClient(app)
            assert client.post("/api/train/start?steps=private-input").status_code == 422
            assert client.post("/api/train/start?steps=1").status_code == 409
            svc = DiffusionTrainingService()
            svc._apply_event(
                {"type": "warning", "message": "Sample images disabled after an error"}
            )
            svc._apply_event({"type": "checkpoint_failed", "message": "checkpoint disk full"})
            svc._apply_event({"type": "checkpoint_saved", "step": 4})
            assert svc.status()["resume_blocked_reason"] is None
            svc._apply_event(
                {"type": "error", "message": "out of memory; api_key=private-credential"}
            )
            sink.flush()
            lines = "\n".join(read_since(selected, cursor).lines)
            assert "Sample images disabled after an error" in lines
            assert "checkpoint disk full" in lines
            assert "Request validation failed" in lines
            assert "another job is active" in lines
            assert "diffusion training" in lines and "out of memory" in lines
            raw = path.read_text(encoding = "utf-8")
            assert "private-input" not in raw and "private-credential" not in raw
        finally:
            if was_configured:
                structlog.configure(**previous)
            else:
                structlog.reset_defaults()


def test_dataset_caption_rejection_logs_reason_without_caption(monkeypatch, tmp_path):
    from auth.authentication import get_current_subject
    from routes.training import router
    from utils import api_errors, paths

    failures = []
    monkeypatch.setattr(api_errors, "log_job_error", lambda *args: failures.append(args))
    monkeypatch.setattr(paths, "datasets_root", lambda: tmp_path)
    (tmp_path / "example").mkdir()
    app = FastAPI()
    app.include_router(router, prefix = "/api/train")
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app).put(
        "/api/train/diffusion/dataset/example/caption/absent.png",
        json = {"caption": "private caption"},
    )
    assert response.status_code == 404
    assert failures == [("diffusion caption update", "Image not found.")]


def test_diffusion_worker_reports_traceback_but_status_keeps_short_message(monkeypatch):
    import queue
    from core.training import diffusion_lora_trainer as worker
    from core.training import diffusion_training_service as service

    def invalid(config):
        raise ValueError("dataset is empty")

    monkeypatch.setattr(worker, "_config_from_dict", invalid)
    events = queue.Queue()
    worker.run_diffusion_training_process(event_queue = events, stop_queue = queue.Queue(), config = {})
    event = events.get_nowait()
    failures = []
    monkeypatch.setattr(service, "log_job_error", lambda *a, **kw: failures.append((a, kw)))
    svc = DiffusionTrainingService()
    svc._apply_event(event)
    assert svc.status()["message"] == "dataset is empty"
    assert "in invalid" in failures[0][1]["stack"]


def test_run_history_write_failure_is_logged_without_failing_training(tmp_path, monkeypatch):
    from core.training import diffusion_training_service as service

    failures = []
    monkeypatch.setattr(service, "log_job_error", lambda *args: failures.append(args))
    monkeypatch.setattr(service, "_runs_dir", lambda: tmp_path / "missing")
    svc = DiffusionTrainingService()
    svc._state.update(job_id = "run1", status = "completed")
    svc._persist_run_record()
    assert svc.status()["status"] == "completed"
    [(operation, reason, job_id)] = failures
    assert (operation, job_id) == ("diffusion training history", "run1")
    assert "run1.json" in reason


def test_mlx_worker_error_and_unexpected_exit_are_logged(monkeypatch):
    import queue
    import threading
    from core.training import training

    failures = []
    monkeypatch.setattr(training, "log_job_error", lambda *a, **kw: failures.append((a, kw)))
    adapter = training._MLXTrainerAdapter()
    adapter._handle_event({"type": "error", "error": "optimizer failed", "stack": "worker trace"})
    assert adapter.training_progress.error == "optimizer failed"

    adapter = training._MLXTrainerAdapter()
    adapter.training_progress.is_training = True
    adapter._pump_events(queue.Queue(), threading.Thread())
    assert failures == [
        (("MLX training", "optimizer failed"), {"stack": "worker trace"}),
        (("MLX training", "Training process exited unexpectedly"), {}),
    ]


def test_stop_and_save_without_current_checkpoint_logs_reason(monkeypatch):
    from core.training import training

    failures = []
    monkeypatch.setattr(training, "log_job_error", lambda *a: failures.append(a))
    backend = training.TrainingBackend()
    backend.current_job_id = "run1"
    backend._should_stop = True
    payload = backend._terminal_finalize_kwargs()
    assert payload["resume_blocked"]
    backend._finalize_stopped_after_escalation(watched_job_id = "run1")
    backend._finalize_stopped_after_escalation(watched_job_id = "run1")
    assert failures == [("training", payload["error_message"], "run1")]


def test_training_route_classification(monkeypatch):
    from fastapi import APIRouter
    from utils import api_errors

    router = APIRouter()

    @router.post("/start")
    def start(steps: int):
        raise HTTPException(409, detail = "busy")

    @router.put("/diffusion/dataset/{name}/caption/{filename}")
    def caption(name: str, filename: str):
        raise HTTPException(404, detail = "missing")

    app = FastAPI()
    install_api_error_handlers(app)
    for prefix in ("/api/train", "/api/train/other", "/api/training", "/other"):
        app.include_router(router, prefix = prefix)
    outer = FastAPI()
    outer.mount("/mounted", app)
    failures = []
    monkeypatch.setattr(api_errors, "log_job_error", lambda *fields: failures.append(fields))

    for client, root in (
        (TestClient(app), ""),
        (TestClient(outer), "/mounted"),
        (TestClient(app, root_path = "/proxy"), "/proxy"),
        (TestClient(app, root_path = "/proxy"), ""),
    ):
        failures.clear()
        response = client.post(root + "/api/train/start", params = {"steps": 1})
        assert (response.status_code, response.json()) == (409, {"detail": "busy"})
        assert client.put(root + "/api/train/diffusion/dataset/a/caption/b").status_code == 404
        assert (
            client.post(root + "/api/train/start", params = {"steps": "private-content"}).status_code
            == 422
        )
        for prefix in ("/api/train/other", "/other", "/api/training"):
            assert client.post(root + prefix + "/start", params = {"steps": 1}).status_code == 409
        assert client.get(root + "/api/train/start").status_code == 405
        assert [fields[0] for fields in failures] == [
            "training start",
            "diffusion caption update",
            "training start",
        ]
        assert failures[:2] == [("training start", "busy"), ("diffusion caption update", "missing")]
        assert "Request validation failed" in failures[2][1]
        assert "private-content" not in failures[2][1]


def test_existing_logged_http_error_only_emits_once(monkeypatch):
    from unittest.mock import Mock
    from utils import api_errors
    from utils.utils import log_and_http_error

    route_logger = Mock()
    new_log = Mock()
    app = FastAPI()
    install_api_error_handlers(app)
    monkeypatch.setattr(api_errors, "log_job_error", new_log)

    @app.post("/api/train/start")
    def start():
        raise log_and_http_error(ValueError("internal"), 500, "public", log = route_logger)

    response = TestClient(app).post("/api/train/start")
    assert (response.status_code, response.json()) == (500, {"detail": "public"})
    route_logger.error.assert_called_once()
    new_log.assert_not_called()


def test_closed_console_cannot_change_http_response_or_interrupt_diffusion(monkeypatch):
    from queue import Queue

    class BrokenConsole(io.StringIO):
        def write(self, text):
            raise BrokenPipeError("console closed")

    app = FastAPI()
    install_api_error_handlers(app)

    @app.post("/api/train/start")
    def start():
        raise HTTPException(409, detail = "busy", headers = {"Retry-After": "3"})

    svc = DiffusionTrainingService()
    from unittest.mock import Mock

    proc = svc._proc = Mock()
    proc.is_alive.return_value = False
    svc._state.update(active = True, status = "running")
    events = Queue()
    for event in (
        {"type": "warning", "message": "sample failed"},
        {"type": "checkpoint_failed", "message": "disk full"},
        {"type": "complete"},
    ):
        events.put(event)
    previous = structlog.get_config()
    was_configured = structlog.is_configured()
    sink = io.StringIO()
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", _TeeStream(BrokenConsole(), sink))
        try:
            LogConfig.setup_logging(env = "production", quiet_progress_bars = False)
            svc._pump_loop(events, proc)
            response = TestClient(app, raise_server_exceptions = False).post("/api/train/start")
        finally:
            if was_configured:
                structlog.configure(**previous)
            else:
                structlog.reset_defaults()
    assert svc.status()["status"] == "completed" and events.empty()
    assert (response.status_code, response.json(), response.headers["retry-after"]) == (
        409,
        {"detail": "busy"},
        "3",
    )
    assert "sample failed" in sink.getvalue() and "disk full" in sink.getvalue()
