# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from concurrent.futures import Future
import sqlite3
import time

import pytest

from storage import routines_db as db


@pytest.fixture
def routine_db(tmp_path, monkeypatch):
    path = tmp_path / "studio.db"

    def connect():
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    monkeypatch.setattr(db, "get_connection", connect)
    return path


def test_manual_run_snapshots_steps_and_prevents_overlap(routine_db):
    first = [{"kind": "recipe", "label": "Original"}]
    routine = db.save_routine(
        routine_id = None, name = "Daily dataset", steps = first, interval_minutes = 60, enabled = False
    )
    run_id = db.run_now(routine["id"])
    db.save_routine(
        routine_id = routine["id"],
        name = "Daily dataset",
        steps = [{"kind": "recipe", "label": "Edited"}],
        interval_minutes = 60,
        enabled = False,
    )

    assert db.get_run(run_id)["steps"] == first
    with pytest.raises(RuntimeError, match = "already running"):
        db.run_now(routine["id"])

    claimed = db.claim_queued_run()
    assert claimed["id"] == run_id
    assert claimed["status"] == "running"
    assert db.claim_queued_run() is None
    db.update_run(
        run_id,
        status = "completed",
        current_step = 1,
        step_statuses = [{"kind": "recipe", "label": "Original", "status": "completed"}],
    )
    assert db.get_run(run_id)["finished_at"] is not None


def test_schedule_skips_missed_intervals_and_pause_blocks_claim(routine_db):
    routine = db.save_routine(
        routine_id = None,
        name = "Frequent sync",
        steps = [{"kind": "folder_sync", "label": "Folder"}],
        interval_minutes = 15,
        enabled = True,
        next_run_at = time.time() - 3600,
    )
    run_id = db.claim_due()
    assert run_id is not None
    assert db.get_run(run_id)["trigger"] == "schedule"
    scheduled_at = db.get_routine(routine["id"])["next_run_at"]
    claimed_at = db.get_run(run_id)["created_at"]
    assert claimed_at < scheduled_at <= claimed_at + 15 * 60
    assert db.claim_due() is None

    db.claim_queued_run()
    db.update_run(run_id, status = "completed")
    with sqlite3.connect(routine_db) as conn:
        conn.execute(
            "UPDATE studio_routines SET next_run_at=? WHERE id=?", (time.time() - 1, routine["id"])
        )
    db.set_enabled(routine["id"], False)
    assert db.claim_due() is None
    resumed = db.set_enabled(routine["id"], True)
    assert resumed["next_run_at"] == resumed["updated_at"] + 15 * 60
    assert db.set_enabled(routine["id"], True)["next_run_at"] == resumed["next_run_at"]


def test_restart_preserves_queued_runs(routine_db):
    routine = db.save_routine(
        routine_id = None,
        name = "Sync",
        steps = [{"kind": "folder_sync", "label": "Folder"}],
        interval_minutes = 60,
        enabled = False,
    )
    run_id = db.run_now(routine["id"])
    db.fail_interrupted_runs()
    assert db.get_run(run_id)["status"] == "queued"
    assert db.claim_queued_run()["id"] == run_id
    db.fail_interrupted_runs()
    assert db.get_run(run_id)["status"] == "failed"


def test_missing_folder_has_actionable_error(monkeypatch):
    from core.rag import folder_sync
    from core import routines

    def missing(_folder_id, **kwargs):
        raise KeyError(_folder_id)

    monkeypatch.setattr(routines, "get_account_by_id", lambda _: object())
    monkeypatch.setattr(folder_sync, "request_sync", missing)
    with pytest.raises(RuntimeError, match = "linked folder was removed"):
        routines.RoutineSupervisor(None)._start_step({"kind": "folder_sync", "folder_id": "gone"})


def test_recipe_error_ends_run(routine_db, monkeypatch):
    from core import routines

    monkeypatch.setattr(routines, "get_account_by_id", lambda _: object())
    supervisor = routines.RoutineSupervisor(None)
    steps = [
        {"kind": "recipe", "label": "Recipe"},
        {"kind": "folder_sync", "label": "Folder"},
    ]
    routine = db.save_routine(
        routine_id = None, name = "Workflow", steps = steps, interval_minutes = 60, enabled = False
    )

    def start(step, completion):
        assert step == steps[0]
        completion.set_result({"status": "error", "error": "recipe error"})
        return "recipe-job"

    monkeypatch.setattr(supervisor, "_start_step", start)
    run_id = db.run_now(routine["id"])
    supervisor._execute("owner", db.claim_queued_run())
    result = db.get_run(run_id)
    assert result["status"] == "failed"
    assert result["error"] == "recipe error"
    assert [step["status"] for step in result["step_statuses"]] == ["failed", "pending"]
    assert db.run_now(routine["id"]) != run_id


def test_recipe_result_survives_next_job(monkeypatch):
    from core.data_recipe.jobs.constants import EVENT_JOB_COMPLETED
    from core.data_recipe.jobs.manager import JobManager
    from core.data_recipe.jobs.types import Job

    class ExitedProcess:
        def is_alive(self):
            return False

    manager = JobManager()
    job = Job(job_id = "first", status = "active", started_at = time.time())
    manager._job = job
    completion = Future()
    monkeypatch.setattr(manager, "_snapshot", lambda: (job, ExitedProcess(), object()))
    monkeypatch.setattr(manager, "_read_queue_with_timeout", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        manager,
        "_drain_queue",
        lambda _: [{"type": EVENT_JOB_COMPLETED, "artifact_path": "dataset.parquet"}],
    )
    manager._pump_loop(completion)
    manager._job = Job(job_id = "second", status = "active", started_at = time.time())
    assert completion.result(timeout = 0) == {
        "status": "completed",
        "artifact_path": "dataset.parquet",
        "error": None,
    }


def test_folder_wait_uses_requested_job(monkeypatch):
    from core.rag import folder_sync
    from core.routines import RoutineSupervisor

    supervisor = RoutineSupervisor(None)
    monkeypatch.setattr(supervisor.stop_event, "wait", lambda _: False)
    expected = {"status": "failed", "folder_id": "folder", "successor_kind": "sync"}

    def get_job(job_id):
        assert job_id == "expected"
        return expected

    monkeypatch.setattr(folder_sync, "get_job", get_job)
    assert supervisor._wait_job("expected", None) == expected


@pytest.mark.parametrize("via_api_key, expected", [(False, 200), (True, 403)])
def test_routines_require_ui_session(routine_db, via_api_key, expected):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from routes.routines import router

    app = FastAPI()
    app.include_router(router, prefix = "/routines")
    app.dependency_overrides[authenticated_via_api_key] = lambda: via_api_key
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    with TestClient(app) as client:
        assert client.get("/routines").status_code == expected


def test_routine_folder_step_requires_rag(monkeypatch):
    from fastapi import HTTPException
    from routes import rag, routines

    monkeypatch.setattr(rag.rag_db, "rag_available", lambda: False)
    payload = routines.RoutineInput(
        name = "Folder sync",
        interval_minutes = 60,
        steps = [{"kind": "folder_sync", "folder_id": "folder", "label": "Folder"}],
    )
    with pytest.raises(HTTPException) as error:
        routines.create_routine(payload)
    assert error.value.status_code == 503
