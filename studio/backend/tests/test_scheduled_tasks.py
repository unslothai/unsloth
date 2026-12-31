# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Scheduled tasks: schedule math, storage, routes, and the runner that posts answers to chats."""

import asyncio
import json
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from models.inference import ChatCompletionRequest
from pydantic import ValidationError

from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import llama_keepwarm
from core.scheduled_tasks import scheduler as scheduler_module
from core.scheduled_tasks.schedule import InvalidSchedule, next_run_after, parse_schedule
from core.scheduled_tasks.scheduler import (
    Answer,
    RunFailed,
    ScheduledTaskScheduler,
    generate_answer,
    next_run_for,
)
from routes import inference as inference_routes
from routes.scheduled_tasks import router
from storage import scheduled_tasks_db as db
from storage import studio_db
from utils.account_context import OWNER, AccountContext, run_as

HOUR = 60 * 60 * 1000
DAY = 24 * HOUR


def ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


def make_task(**overrides) -> dict:
    task = {
        "id": "task-1",
        "ownerSubject": "unsloth",
        "title": "Morning brief",
        "prompt": "Write a haiku about mornings.",
        "schedule": {"kind": "daily", "time": "09:00"},
        "timezone": "UTC",
        "enabled": True,
        "notify": "all",
        "named": True,
        "nextRunAt": ms("2026-10-14T09:00:00+00:00"),
        "createdAt": 1,
        "updatedAt": 1,
    }
    task.update(overrides)
    return db.create_task(task)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router, prefix = "/api/scheduled-tasks")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with TestClient(app) as test_client:
        yield test_client


WINDOW = {"kind": "hourly", "hours": 2, "between": ["09:00", "17:00"], "days": [1, 2, 3, 4, 5]}
DAILY_3 = {"kind": "daily", "time": "09:00", "every": 3, "start": "2026-10-14"}
WEEKLY_2 = {"kind": "weekly", "time": "09:00", "days": [1, 5], "every": 2, "start": "2026-10-14"}
MONTHLY_2 = {"kind": "monthly", "time": "09:00", "day": 15, "every": 2, "start": "2027-01-20"}
MONTH_END = {"kind": "monthly", "time": "09:00", "day": 31, "every": 3, "start": "2027-01-01"}
DST_DAILY = {"kind": "daily", "time": "02:30", "every": 2, "start": "2026-03-06"}
NY = "America/New_York"
LATE_DAILY = {**DAILY_3, "time": "23:30", "until": "2026-10-17"}


@pytest.mark.parametrize(
    "schedule, zone, after, expected",
    [
        ({"kind": "daily", "time": "09:00"}, "UTC", "2026-10-14T08:59", "2026-10-14T09:00"),
        ({"kind": "daily", "time": "09:00"}, "UTC", "2026-10-14T09:00", "2026-10-15T09:00"),
        # Wall-clock time in the task's zone: 09:00 in Istanbul is 06:00 UTC.
        (
            {"kind": "daily", "time": "09:00"},
            "Europe/Istanbul",
            "2026-10-14T05:00",
            "2026-10-14T06:00",
        ),
        (
            {"kind": "weekly", "time": "09:00", "days": [1, 5]},
            "UTC",
            "2026-10-14T12:00",
            "2026-10-16T09:00",
        ),
        (
            {"kind": "weekly", "time": "09:00", "days": [3]},
            "UTC",
            "2026-10-14T12:00",
            "2026-10-21T09:00",
        ),
        (
            {"kind": "monthly", "time": "09:00", "day": 31},
            "UTC",
            "2026-02-01T00:00",
            "2026-02-28T09:00",
        ),
        (
            {"kind": "monthly", "time": "09:00", "day": 31},
            "UTC",
            "2028-02-01T00:00",
            "2028-02-29T09:00",
        ),
        (
            {"kind": "monthly", "time": "09:00", "day": 15},
            "UTC",
            "2026-12-20T00:00",
            "2027-01-15T09:00",
        ),
        (
            {"kind": "once", "at": "2026-10-15T09:00"},
            "America/New_York",
            "2026-10-14T00:00",
            "2026-10-15T13:00",
        ),
        (WINDOW, "UTC", "2026-10-16T17:30", "2026-10-19T09:00"),
        (WINDOW, "UTC", "2026-10-14T10:15", "2026-10-14T11:00"),
        ({**DAILY_3, "until": "2026-10-17"}, "UTC", "2026-10-15T12:00", "2026-10-17T09:00"),
        ({**DAILY_3, "until": "2026-10-19"}, "UTC", "2026-10-17T10:00", None),
        (LATE_DAILY, NY, "2026-10-17T12:00", "2026-10-18T03:30"),
        ({"kind": "hourly", "hours": 2, "until": "2026-10-14"}, "UTC", "2026-10-14T22:00", None),
    ],
)
def test_next_run_after(schedule, zone, after, expected):
    following = next_run_after(parse_schedule(schedule), zone, ms(f"{after}:00+00:00"))
    assert following == (None if expected is None else ms(f"{expected}:00+00:00"))


@pytest.mark.parametrize(
    "schedule, zone, runs",
    [
        (DAILY_3, "UTC", ["2026-10-14T09:00", "2026-10-17T09:00", "2026-10-20T09:00"]),
        (WEEKLY_2, "UTC", ["2026-10-16T09:00", "2026-10-26T09:00", "2026-10-30T09:00"]),
        (MONTHLY_2, "UTC", ["2027-02-15T09:00", "2027-04-15T09:00", "2027-06-15T09:00"]),
        (MONTH_END, "UTC", ["2027-01-31T09:00", "2027-04-30T09:00", "2027-07-31T09:00"]),
        (DST_DAILY, NY, ["2026-03-06T07:30", "2026-03-08T07:30", "2026-03-10T06:30"]),
    ],
)
def test_interval_schedules_keep_their_cadence_run_after_run(schedule, zone, runs):
    parsed, after = parse_schedule(schedule), ms("2026-01-01T00:00:00+00:00")
    for run in runs:
        after = next_run_after(parsed, zone, after)
        assert after == ms(f"{run}:00+00:00")


@pytest.mark.parametrize("hours", [1, 2, 5, 24])
def test_hourly_schedules_start_one_full_interval_from_now(hours):
    now = ms("2026-10-14T09:23:45.123+00:00")
    schedule = parse_schedule({"kind": "hourly", "hours": hours})
    assert next_run_after(schedule, "UTC", now) == now + hours * HOUR


@pytest.mark.parametrize(
    "zone, anchor, hours, elapsed_ms, expected",
    [
        # One millisecond of polling delay must not shift the next occurrence.
        ("UTC", "2026-10-14T09:00:00+00:00", 1, 1, "2026-10-14T10:00:00+00:00"),
        # Five-hour intervals continue across midnight instead of resetting each day.
        ("UTC", "2026-10-14T23:00:00+00:00", 5, 0, "2026-10-15T04:00:00+00:00"),
        # Missed occurrences are skipped while keeping the original cadence.
        ("UTC", "2026-10-14T09:00:00+00:00", 2, 7 * HOUR, "2026-10-14T17:00:00+00:00"),
        # A future persisted occurrence remains the next one.
        ("UTC", "2026-10-14T09:00:00+00:00", 2, -1, "2026-10-14T09:00:00+00:00"),
        # New York jumps from 01:59 to 03:00; elapsed hours remain exactly one hour.
        ("America/New_York", "2026-03-08T06:30:00+00:00", 1, 0, "2026-03-08T07:30:00+00:00"),
        # Both occurrences of 01:30 are one elapsed hour apart when the clocks fall back.
        ("America/New_York", "2026-11-01T05:30:00+00:00", 1, 0, "2026-11-01T06:30:00+00:00"),
    ],
)
def test_hourly_schedules_keep_their_elapsed_cadence(zone, anchor, hours, elapsed_ms, expected):
    anchor_ms = ms(anchor)
    schedule = parse_schedule({"kind": "hourly", "hours": hours})
    assert next_run_after(schedule, zone, anchor_ms + elapsed_ms, anchor_ms = anchor_ms) == ms(
        expected
    )


@pytest.mark.parametrize("hours", [0, -1, 25, 1.5, 2.0, True, False, "2", None])
def test_hourly_intervals_require_whole_hours_in_range(hours):
    with pytest.raises(ValidationError):
        parse_schedule({"kind": "hourly", "hours": hours})


def test_a_one_time_task_has_no_run_left_once_its_time_passes():
    schedule = parse_schedule({"kind": "once", "at": "2026-10-15T09:00"})
    assert next_run_after(schedule, "UTC", ms("2026-10-15T09:00:00+00:00")) is None


def test_a_time_the_clocks_skip_runs_just_past_the_change():
    # New York skips 02:00-03:00 on 2026-03-08; 02:30 runs at 03:30 EDT, 07:30 UTC.
    schedule = parse_schedule({"kind": "daily", "time": "02:30"})
    following = next_run_after(schedule, "America/New_York", ms("2026-03-08T05:00:00+00:00"))
    assert following == ms("2026-03-08T07:30:00+00:00")


def test_a_time_that_happens_twice_runs_once():
    # 01:30 happens twice in New York on 2026-11-01: the run takes the first and skips the second.
    schedule = parse_schedule({"kind": "daily", "time": "01:30"})
    first = next_run_after(schedule, "America/New_York", ms("2026-11-01T04:00:00+00:00"))
    assert first == ms("2026-11-01T05:30:00+00:00")
    assert next_run_after(schedule, "America/New_York", first) == ms("2026-11-02T06:30:00+00:00")


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "daily", "time": "24:00"},
        {"kind": "daily", "time": "9:00"},
        {"kind": "weekly", "time": "09:00", "days": []},
        {"kind": "weekly", "time": "09:00", "days": [0]},
        {"kind": "monthly", "time": "09:00", "day": 32},
        {"kind": "once", "at": "2026-02-30T09:00"},
        {"kind": "daily", "time": "09:00", "extra": True},
        {"kind": "hourly", "time": "09:00"},
        {"kind": "daily", "time": "09:00", "every": 2},
        {"kind": "daily", "time": "09:00", "every": 1, "start": "2026-10-14"},
        {"kind": "daily", "time": "09:00", "every": 2, "start": "2026-02-30"},
        {"kind": "hourly", "hours": 2, "between": ["10:00", "09:00"]},
        {**DAILY_3, "until": "2026-10-13"},
    ],
)
def test_malformed_schedules_are_refused(schedule):
    with pytest.raises(ValidationError):
        parse_schedule(schedule)


@pytest.mark.parametrize("time", ["09:00\n", "09:00\r", " 09:00"])
def test_a_clock_with_stray_whitespace_is_stored_plain(time):
    schedule = parse_schedule({"kind": "daily", "time": time})
    assert schedule.time == "09:00"
    assert next_run_after(schedule, "UTC", 0) is not None


@pytest.mark.parametrize("zone", ["Mars/Olympus_Mons", "../../etc/passwd", "", "x" * 65])
def test_unknown_time_zones_are_refused(zone):
    with pytest.raises(InvalidSchedule):
        next_run_after(parse_schedule({"kind": "daily", "time": "09:00"}), zone, 0)


def test_weekdays_are_deduplicated_and_sorted():
    assert parse_schedule({"kind": "weekly", "time": "09:00", "days": [5, 1, 5]}).days == [1, 5]


def test_a_claim_runs_an_occurrence_once_and_skips_the_ones_studio_missed():
    due = ms("2026-10-11T09:00:00+00:00")
    make_task(nextRunAt = due)
    now = ms("2026-10-14T12:00:00+00:00")

    task, run = db.claim_next(now, "worker", next_run_for)

    assert run["status"] == "running" and run["source"] == "schedule"
    assert run["scheduledFor"] == due
    assert task["nextRunAt"] == ms("2026-10-15T09:00:00+00:00")
    assert db.claim_next(now, "worker", next_run_for) is None


def next_due():
    """When the scheduler would next look, without claiming (a pass at the epoch finds nothing due)."""
    return db.poll(0, None, "worker", next_run_for)[1]


def sweep(stale_before):
    db.poll(0, stale_before, "sweeper", next_run_for)


def test_a_due_task_waits_while_it_already_has_a_run():
    make_task()
    db.request_run("task-1")
    now = ms("2026-10-14T12:00:00+00:00")
    _task, manual = db.claim_next(now, "worker", next_run_for)
    assert manual["source"] == "manual"
    assert db.claim_next(now, "worker", next_run_for) is None
    assert next_due() is None
    db.finish_run(manual["id"], "worker", status = "succeeded")
    _task, scheduled = db.claim_next(now, "worker", next_run_for)
    assert scheduled["source"] == "schedule"


def test_a_one_time_task_is_completed_once_claimed(client):
    make_task(schedule = {"kind": "once", "at": "2026-10-14T09:00"})
    db.claim_next(ms("2026-10-14T09:00:00+00:00"), "worker", next_run_for)
    task = client.get("/api/scheduled-tasks/task-1").json()
    assert task["status"] == "completed"
    assert task["nextRunAt"] is None
    assert task["lastRun"]["status"] == "running"


def test_paused_and_future_tasks_are_not_claimed():
    make_task(id = "paused", enabled = False, nextRunAt = None)
    make_task(id = "later", nextRunAt = ms("2026-10-14T18:00:00+00:00"))
    assert db.claim_next(ms("2026-10-14T12:00:00+00:00"), "worker", next_run_for) is None
    assert next_due() == ms("2026-10-14T18:00:00+00:00")


def test_runs_whose_heartbeat_stopped_are_failed_and_live_ones_kept():
    make_task(id = "unsettled", nextRunAt = ms("2026-10-14T08:00:00+00:00"))
    make_task(id = "crashed", nextRunAt = ms("2026-10-14T08:30:00+00:00"))
    make_task(id = "fresh", nextRunAt = ms("2026-10-14T08:45:00+00:00"))
    claim_at = ms("2026-10-14T12:00:00+00:00")
    db.claim_next(claim_at, "me", next_run_for)
    db.claim_next(claim_at, "crashed", next_run_for)
    db.claim_next(claim_at + 60_000, "alive", next_run_for)

    sweep(claim_at + 1)

    runs = {task["id"]: task["lastRun"] for task in db.list_tasks()}
    for stopped in ("unsettled", "crashed"):
        assert runs[stopped]["status"] == "failed"
        assert runs[stopped]["errorCode"] == "interrupted"
    assert runs["fresh"]["status"] == "running"


def test_a_run_the_scheduler_could_not_settle_does_not_hold_its_task(monkeypatch):
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    scheduler = new_scheduler()
    make_task(schedule = {"kind": "once", "at": "2026-10-14T09:00"}, nextRunAt = db.now_ms() - DAY)
    assert scheduler._claim() is not None
    later = db.now_ms() + scheduler_module._STALE_RUN_MS + 1
    monkeypatch.setattr(db, "now_ms", lambda: later)

    assert scheduler._claim() is None

    last_run = db.get_task("task-1")["lastRun"]
    assert (last_run["status"], last_run["errorCode"]) == ("failed", "interrupted")
    assert db.request_run("task-1")["status"] == "queued"


def test_finishing_settles_only_the_owners_run_and_bounds_the_history(monkeypatch):
    monkeypatch.setattr(db, "RUN_HISTORY_LIMIT", 2)
    make_task()
    for _ in range(3):
        db.request_run("task-1")
        _task, run = db.claim_next(db.now_ms(), "worker", next_run_for)
        assert not db.finish_run(run["id"], "someone-else", status = "succeeded")
        assert db.finish_run(run["id"], "worker", status = "failed", error_code = "empty")
    assert [run["errorCode"] for run in db.list_runs("task-1")] == ["empty", "empty"]


def test_the_sweep_keeps_a_task_s_history_bounded_too(monkeypatch):
    monkeypatch.setattr(db, "RUN_HISTORY_LIMIT", 2)
    make_task()
    for _ in range(3):
        db.request_run("task-1")
        db.claim_next(db.now_ms(), "crashed", next_run_for)
        sweep(db.now_ms() + scheduler_module._STALE_RUN_MS + 1)
    assert [run["errorCode"] for run in db.list_runs("task-1")] == ["interrupted", "interrupted"]


def test_a_deleted_chat_unlinks_from_its_run():
    make_task()
    studio_db.upsert_chat_thread(
        {"id": "chat-1", "title": "Morning brief", "modelType": "base", "createdAt": 1}
    )
    db.request_run("task-1")
    _task, run = db.claim_next(db.now_ms(), "worker", next_run_for)
    db.finish_run(run["id"], "worker", status = "succeeded", thread_id = "chat-1")
    assert db.get_task("task-1")["lastRun"]["threadId"] == "chat-1"

    studio_db.delete_chat_threads(["chat-1"])

    assert db.get_task("task-1")["lastRun"]["threadId"] is None


def test_a_run_whose_chat_is_already_gone_still_settles():
    make_task()
    db.request_run("task-1")
    _task, run = db.claim_next(db.now_ms(), "worker", next_run_for)
    assert db.finish_run(run["id"], "worker", status = "succeeded", thread_id = "missing")
    assert db.get_task("task-1")["lastRun"]["threadId"] is None


def create(client, **overrides):
    body = {
        "title": "Morning brief",
        "prompt": "Write a haiku about mornings.",
        "schedule": {"kind": "daily", "time": "09:00"},
        "timezone": "UTC",
    }
    body.update(overrides)
    return client.post("/api/scheduled-tasks", json = body)


def test_a_task_keeps_its_model_and_reasoning_until_cleared(client):
    connection = "external::conn-1::gpt-5-mini"
    task = create(client, model = connection, reasoningEffort = "highest").json()
    assert (task["model"], task["reasoningEffort"]) == (connection, "highest")
    renamed = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"title": "Renamed"}).json()
    assert (renamed["model"], renamed["reasoningEffort"]) == (connection, "highest")
    cleared = client.patch(
        f"/api/scheduled-tasks/{task['id']}", json = {"model": None, "reasoningEffort": None}
    ).json()
    assert (cleared["model"], cleared["reasoningEffort"]) == (None, None)
    assert create(client, reasoningEffort = "extreme").status_code == 422
    assert create(client).json()["model"] is None


def test_run_now_can_carry_a_one_time_permission_to_load_the_model(client):
    task = create(client, model = "unsloth/Qwen3-1.7B-GGUF").json()
    assert task["allowModelLoad"] is False
    run = client.post(f"/api/scheduled-tasks/{task['id']}/run", json = {"loadModel": True})
    assert run.status_code == 202
    assert db.list_runs(task["id"])[0]["allowModelLoad"] is True
    allowed = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"allowModelLoad": True})
    assert allowed.json()["allowModelLoad"] is True
    renamed = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"title": "Renamed"})
    assert renamed.json()["allowModelLoad"] is True


def make_project(project_id = "proj-1"):
    return studio_db.upsert_chat_project(
        {"id": project_id, "name": "Reports", "instructions": "", "createdAt": 1, "updatedAt": 1}
    )


def test_a_task_keeps_its_chat_options_and_refuses_a_missing_project(client):
    make_project()
    task = create(client, archiveSuccessful = True, projectId = "proj-1").json()
    assert (task["archiveSuccessful"], task["projectId"]) == (True, "proj-1")
    assert create(client, projectId = "nowhere").status_code == 400
    cleared = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"projectId": None}).json()
    assert cleared["projectId"] is None
    assert create(client).json()["archiveSuccessful"] is False


def test_a_task_defaults_to_no_mcp_servers_and_can_change_its_selection(client):
    assert create(client).json()["mcpServerIds"] == []
    task = create(client, mcpServerIds = ["feeds", "feeds", "notes"]).json()
    assert task["mcpServerIds"] == ["feeds", "notes"]
    url = f"/api/scheduled-tasks/{task['id']}"
    renamed = client.patch(url, json = {"title": "Renamed"}).json()
    assert renamed["mcpServerIds"] == ["feeds", "notes"]
    cleared = client.patch(url, json = {"mcpServerIds": []}).json()
    assert cleared["mcpServerIds"] == []


def test_task_tools_defaults_and_fields_round_trip(client):
    task = create(client).json()
    assert (task["tools"], task["skills"], task["access"]) == ([], None, "sandboxed")
    assert (task["sandboxLevel"], task["maxToolCalls"], task["maxRunMinutes"]) == ("high", 200, 30)
    chosen = {
        "tools": ["web_search", "code"],
        "skills": ["haiku-notes"],
        "access": "full",
        "sandboxLevel": "low",
        "maxToolCalls": 7,
        "maxRunMinutes": 9,
    }
    url = f"/api/scheduled-tasks/{create(client, **chosen).json()['id']}"
    renamed = client.patch(url, json = {"title": "Renamed"}).json()
    assert {key: renamed[key] for key in chosen} == chosen
    changed = {
        "tools": [],
        "skills": "*",
        "access": "sandboxed",
        "sandboxLevel": "high",
        "maxToolCalls": 3,
        "maxRunMinutes": 4,
    }
    patched = client.patch(url, json = changed).json()
    assert {key: patched[key] for key in changed} == changed
    assert client.patch(url, json = {"skills": None}).json()["skills"] is None


def test_task_tools_bad_values_are_refused_with_422(client):
    url = f"/api/scheduled-tasks/{create(client).json()['id']}"
    refused = [
        {"maxToolCalls": 0},
        {"maxToolCalls": 201},
        {"maxRunMinutes": 0},
        {"maxRunMinutes": 361},
        {"tools": ["bogus"]},
        {"tools": ["code", "code"]},
        {"skills": ["../x"]},
    ]
    for body in refused:
        assert client.patch(url, json = body).status_code == 422, body
        assert create(client, **body).status_code == 422, body
    assert create(client, maxToolCalls = 200, maxRunMinutes = 360).status_code == 201


def test_task_tools_a_legacy_web_search_row_reads_back_as_tools(tmp_path, monkeypatch):
    def connect():
        conn = sqlite3.connect(tmp_path / "legacy.db")
        conn.row_factory = sqlite3.Row
        return conn

    conn = connect()
    conn.execute(
        "CREATE TABLE scheduled_tasks (id TEXT PRIMARY KEY, owner_subject, title, prompt,"
        " schedule_json, timezone, enabled DEFAULT 1, next_run_at, created_at, updated_at,"
        " web_search DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO scheduled_tasks (id, owner_subject, title, prompt, schedule_json, timezone,"
        " created_at, updated_at, web_search) VALUES (?, 'u', 'T', 'P', '{}', 'UTC', 1, 1, ?)",
        [("on", 1), ("off", 0)],
    )
    studio_db._ensure_schema(conn)
    conn.commit()
    conn.close()
    monkeypatch.setattr(db, "get_connection", connect)
    assert db.get_task("on")["tools"] == ["web_search"]
    assert db.get_task("off")["tools"] == []
    assert db.get_task("on")["maxRunMinutes"] == 360


def test_an_older_database_gains_tool_columns_once(tmp_path):
    conn = sqlite3.connect(tmp_path / "old.db")
    conn.execute(
        "CREATE TABLE scheduled_tasks (id TEXT NOT NULL PRIMARY KEY, owner_subject TEXT NOT NULL,"
        " title TEXT NOT NULL, prompt TEXT NOT NULL, schedule_json TEXT NOT NULL,"
        " timezone TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1, next_run_at INTEGER,"
        " created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
    )
    conn.execute(
        "INSERT INTO scheduled_tasks VALUES ('t', 'unsloth', 'T', 'P', '{}', 'UTC', 1, NULL, 1, 1)"
    )
    studio_db._ensure_schema(conn)
    studio_db._ensure_schema(conn)
    assert conn.execute(
        "SELECT web_search, mcp_server_ids_json FROM scheduled_tasks"
    ).fetchall() == [(0, "[]")]


def test_create_list_and_read(client, monkeypatch):
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T12:00:00+00:00"))
    response = create(client, title = "  Morning brief  ")
    assert response.status_code == 201
    task = response.json()
    assert task["title"] == "Morning brief"
    assert task["status"] == "active"
    assert task["notify"] == "all"
    assert task["named"] is True
    assert task["nextRunAt"] == ms("2026-10-15T09:00:00+00:00")
    assert task["lastRun"] is None
    assert "ownerSubject" not in task
    listed = client.get("/api/scheduled-tasks").json()
    assert listed["tasks"] == [task]
    assert listed["now"] == ms("2026-10-14T12:00:00+00:00")
    assert client.get(f"/api/scheduled-tasks/{task['id']}").json() == task


def test_an_interval_schedule_is_stored_and_returned_as_sent(client, monkeypatch):
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T12:00:00+00:00"))
    task = create(client, schedule = WEEKLY_2).json()
    assert task["schedule"] == WEEKLY_2
    assert task["nextRunAt"] == ms("2026-10-16T09:00:00+00:00")
    assert create(client, schedule = {**WEEKLY_2, "start": None}).status_code == 422


@pytest.mark.parametrize(
    "overrides, status",
    [
        ({"title": "   "}, 422),
        ({"prompt": ""}, 422),
        ({"title": "x" * 121}, 422),
        ({"schedule": {"kind": "daily", "time": "25:00"}}, 422),
        ({"timezone": "Nowhere/Special"}, 400),
        ({"schedule": {"kind": "once", "at": "2020-01-01T09:00"}}, 400),
        ({"model": "   "}, 422),
        ({"notify": "sometimes"}, 422),
    ],
)
def test_invalid_tasks_are_refused(client, overrides, status):
    assert create(client, **overrides).status_code == status
    assert client.get("/api/scheduled-tasks").json()["tasks"] == []


@pytest.mark.parametrize("hours", [0, -1, 25, 1.5, 2.0, True, "2", None])
def test_invalid_hourly_intervals_are_refused_on_create_and_update(client, hours):
    invalid = {"kind": "hourly", "hours": hours}
    assert create(client, schedule = invalid).status_code == 422
    task = create(client).json()
    response = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"schedule": invalid})
    assert response.status_code == 422
    assert client.get(f"/api/scheduled-tasks/{task['id']}").json() == task


def test_hourly_tasks_persist_and_restart_the_interval_on_timing_changes(client, monkeypatch):
    now = ms("2026-10-14T09:23:45.123+00:00")
    monkeypatch.setattr(db, "now_ms", lambda: now)
    schedule = {"kind": "hourly", "hours": 2}
    response = create(client, schedule = schedule)
    assert response.status_code == 201
    task = response.json()
    url = f"/api/scheduled-tasks/{task['id']}"
    due = now + 2 * HOUR
    assert task["schedule"] == schedule
    assert task["nextRunAt"] == due
    assert client.get(url).json() == task
    assert client.get("/api/scheduled-tasks").json()["tasks"] == [task]

    now = due + HOUR
    # Saving unchanged timing and renaming must preserve the overdue occurrence.
    unchanged = client.patch(
        url,
        json = {"title": "Hourly brief", "schedule": schedule, "enabled": True, "timezone": "UTC"},
    ).json()
    assert unchanged["nextRunAt"] == due

    edited = client.patch(url, json = {"schedule": {"kind": "hourly", "hours": 5}}).json()
    assert edited["nextRunAt"] == now + 5 * HOUR
    paused = client.patch(url, json = {"enabled": False}).json()
    assert paused["status"] == "paused" and paused["nextRunAt"] is None
    now += DAY
    resumed = client.patch(url, json = {"enabled": True}).json()
    assert resumed["status"] == "active"
    assert resumed["nextRunAt"] == now + 5 * HOUR
    now += HOUR
    rezoned = client.patch(url, json = {"timezone": "Europe/London"}).json()
    assert rezoned["nextRunAt"] == now + 5 * HOUR


def test_late_hourly_claims_skip_missed_runs_without_drift_and_manual_runs_keep_the_cadence():
    due = ms("2026-10-14T09:23:45.123+00:00")
    make_task(schedule = {"kind": "hourly", "hours": 2}, nextRunAt = due)
    now = due + 7 * HOUR + 1
    task, run = db.claim_next(now, "worker", next_run_for)
    assert run["scheduledFor"] == due
    assert task["nextRunAt"] == due + 8 * HOUR
    assert db.claim_next(now, "worker", next_run_for) is None
    db.finish_run(run["id"], "worker", status = "succeeded")
    assert db.claim_next(now, "worker", next_run_for) is None

    db.request_run(task["id"])
    manual_task, manual = db.claim_next(now, "worker", next_run_for)
    assert manual["source"] == "manual"
    assert manual_task["nextRunAt"] == due + 8 * HOUR
    db.finish_run(manual["id"], "worker", status = "succeeded")

    # The next pass reads only persisted state, so a process restart does not reset the cadence.
    following, following_run = db.claim_next(due + 8 * HOUR + 57, "new-worker", next_run_for)
    assert following_run["scheduledFor"] == due + 8 * HOUR
    assert following["nextRunAt"] == due + 10 * HOUR


def test_the_task_limit(client, monkeypatch):
    monkeypatch.setattr(db, "MAX_TASKS", 1)
    assert create(client).status_code == 201
    response = create(client)
    assert response.status_code == 409
    assert "up to 1 scheduled tasks" in response.json()["detail"]


def test_pause_clears_the_next_run_and_resume_schedules_from_now(client, monkeypatch):
    now = ms("2026-10-14T12:00:00+00:00")
    monkeypatch.setattr(db, "now_ms", lambda: now)
    task = create(client).json()

    paused = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"enabled": False}).json()
    assert paused["status"] == "paused"
    assert paused["nextRunAt"] is None

    now = ms("2026-10-20T12:00:00+00:00")
    resumed = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"enabled": True}).json()
    assert resumed["status"] == "active"
    assert resumed["nextRunAt"] == ms("2026-10-21T09:00:00+00:00")


@pytest.mark.parametrize(
    "patch",
    [
        {"title": "Evening brief"},
        {"notify": "none"},
        {"named": False},
        {"enabled": True, "schedule": {"kind": "daily", "time": "09:00"}, "timezone": "UTC"},
    ],
)
def test_an_edit_that_keeps_the_timing_keeps_an_overdue_run_due(client, patch):
    make_task(nextRunAt = ms("2026-10-14T09:00:00+00:00"))
    edited = client.patch("/api/scheduled-tasks/task-1", json = patch).json()
    assert edited["nextRunAt"] == ms("2026-10-14T09:00:00+00:00")
    stored = client.get("/api/scheduled-tasks/task-1").json()
    assert all(stored[key] == value for key, value in patch.items())


def test_whether_a_task_was_named_is_kept(client):
    unnamed = create(client, title = "Write a haiku about mornings.", named = False).json()
    assert unnamed["named"] is False
    named = client.patch(f"/api/scheduled-tasks/{unnamed['id']}", json = {"named": True}).json()
    assert named["named"] is True
    assert client.get(f"/api/scheduled-tasks/{unnamed['id']}").json()["named"] is True


def test_a_database_from_before_notification_settings_gains_them():
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            """CREATE TABLE scheduled_tasks (
                id TEXT NOT NULL PRIMARY KEY, owner_subject TEXT NOT NULL, title TEXT NOT NULL,
                prompt TEXT NOT NULL, schedule_json TEXT NOT NULL, timezone TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1, next_run_at INTEGER,
                created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO scheduled_tasks VALUES ('t', 'u', 'T', 'P', '{}', 'UTC', 1, NULL, 1, 1)"
        )
        studio_db._ensure_schema(conn)
        studio_db._ensure_schema(conn)
        assert conn.execute("SELECT notify, named, language FROM scheduled_tasks").fetchall() == [
            ("all", 1, None)
        ]
    finally:
        conn.close()


def test_a_new_schedule_moves_the_next_run(client, monkeypatch):
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T12:00:00+00:00"))
    make_task()
    updated = client.patch(
        "/api/scheduled-tasks/task-1",
        json = {"schedule": {"kind": "weekly", "time": "18:30", "days": [3]}},
    ).json()
    assert updated["schedule"] == {"kind": "weekly", "time": "18:30", "days": [3]}
    assert updated["nextRunAt"] == ms("2026-10-14T18:30:00+00:00")


def test_a_refused_update_changes_nothing(client):
    make_task()
    before = client.get("/api/scheduled-tasks/task-1").json()
    response = client.patch(
        "/api/scheduled-tasks/task-1",
        json = {"title": "Changed", "schedule": {"kind": "once", "at": "2020-01-01T09:00"}},
    )
    assert response.status_code == 400
    assert client.get("/api/scheduled-tasks/task-1").json() == before


def test_unknown_tasks_are_404(client):
    assert client.get("/api/scheduled-tasks/nope").status_code == 404
    assert client.patch("/api/scheduled-tasks/nope", json = {"title": "x"}).status_code == 404
    assert client.delete("/api/scheduled-tasks/nope").status_code == 404
    assert client.post("/api/scheduled-tasks/nope/run").status_code == 404


def test_run_now_queues_one_run_at_a_time_and_delete_removes_it(client):
    task = create(client).json()
    response = client.post(f"/api/scheduled-tasks/{task['id']}/run")
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert response.json()["source"] == "manual"
    assert client.post(f"/api/scheduled-tasks/{task['id']}/run").status_code == 409
    assert client.get("/api/scheduled-tasks/runs").json()["activeRuns"] == 1

    assert client.delete(f"/api/scheduled-tasks/{task['id']}").status_code == 204
    assert client.get("/api/scheduled-tasks").json()["tasks"] == []
    assert client.get("/api/scheduled-tasks/runs").json()["activeRuns"] == 0


def test_activity_lists_runs_finished_since_a_cursor(client):
    make_task(notify = "failures")
    db.request_run("task-1")
    _task, run = db.claim_next(db.now_ms(), "worker", next_run_for)
    first = client.get("/api/scheduled-tasks/runs").json()
    assert first["runs"] == [] and first["activeRuns"] == 1
    db.finish_run(run["id"], "worker", status = "failed", error_code = "no_model")

    later = client.get("/api/scheduled-tasks/runs", params = {"since": first["now"]}).json()
    assert [(r["taskTitle"], r["taskNotify"], r["errorCode"]) for r in later["runs"]] == [
        ("Morning brief", "failures", "no_model")
    ]
    assert later["activeRuns"] == 0
    assert later["nextRunAt"] == ms("2026-10-14T09:00:00+00:00")
    assert later["more"] is False


def test_activity_pages_through_more_runs_than_one_answer_holds(client, monkeypatch):
    monkeypatch.setattr(db, "ACTIVITY_LIMIT", 2)
    clock = iter(range(1_000, 100_000, 1_000))
    monkeypatch.setattr(db, "now_ms", lambda: next(clock))
    make_task()
    finished = []
    for _ in range(3):
        db.request_run("task-1")
        _task, run = db.claim_next(db.now_ms(), "worker", next_run_for)
        db.finish_run(run["id"], "worker", status = "failed", error_code = "empty")
        finished.append(run["id"])

    first = client.get("/api/scheduled-tasks/runs", params = {"since": 0}).json()
    assert [run["id"] for run in first["runs"]] == finished[:2]
    assert first["more"] is True
    rest = client.get(
        "/api/scheduled-tasks/runs", params = {"since": first["runs"][-1]["finishedAt"]}
    ).json()
    assert [run["id"] for run in rest["runs"]] == finished[1:]
    assert rest["more"] is False


def new_scheduler():
    return ScheduledTaskScheduler(SimpleNamespace(state = SimpleNamespace()))


def execute(task, run):
    scheduler = new_scheduler()
    scheduler.worker_id = "worker-under-test"
    asyncio.run(scheduler._execute(OWNER, task, run))


def claim():
    return db.claim_next(db.now_ms(), "worker-under-test", next_run_for)


def claim_manual_run(**task_overrides):
    task = make_task(**task_overrides)
    db.request_run(task["id"])
    return claim()


def run_scheduler(
    task,
    run,
    answer = None,
    failure = None,
    monkeypatch = None,
):
    async def fake_generate(app, task, run, *_):
        if failure is not None:
            raise failure
        return answer

    monkeypatch.setattr(scheduler_module, "generate_answer", fake_generate)
    execute(task, run)


def test_a_run_saves_the_exchange_as_a_new_chat(monkeypatch):
    task, run = claim_manual_run()
    answer = Answer(content = "Dawn light on the sill.", reasoning = "A haiku.", model = "gemma-3")

    run_scheduler(task, run, answer = answer, monkeypatch = monkeypatch)

    last_run = db.get_task(task["id"])["lastRun"]
    assert last_run["status"] == "succeeded"
    assert last_run["model"] == "gemma-3"
    thread = studio_db.get_chat_thread(last_run["threadId"])
    assert thread["title"] == "Morning brief"
    assert thread["modelId"] == "gemma-3"
    user, assistant = studio_db.list_chat_messages(last_run["threadId"])
    assert user["role"] == "user" and user["parentId"] is None
    assert user["content"] == [{"type": "text", "text": "Write a haiku about mornings."}]
    assert assistant["parentId"] == user["id"]
    assert assistant["createdAt"] > user["createdAt"]
    assert assistant["content"] == [
        {"type": "reasoning", "text": "A haiku."},
        {"type": "text", "text": "Dawn light on the sill."},
    ]
    assert assistant["metadata"]["scheduledTask"] == {"taskId": task["id"], "runId": run["id"]}
    assert assistant["metadata"]["responseDetails"]["modelId"] == "gemma-3"
    assert "contextUsage" not in assistant["metadata"]
    duration = assistant["metadata"]["reasoningDuration"]
    assert isinstance(duration, int) and assistant["metadata"]["reasoningDurations"] == [duration]


def test_a_run_chat_is_marked_as_the_tasks_and_keeps_the_mark(monkeypatch):
    task, run = claim_manual_run()
    run_scheduler(
        task, run, answer = Answer(content = "Hi.", reasoning = "", model = "m"), monkeypatch = monkeypatch
    )

    thread_id = db.get_task(task["id"])["lastRun"]["threadId"]
    thread = studio_db.get_chat_thread(thread_id)
    assert thread["scheduledTaskId"] == task["id"]
    user, _assistant = studio_db.list_chat_messages(thread_id)
    assert user["metadata"]["scheduledTask"] == {"taskId": task["id"], "runId": run["id"]}
    (row,) = [r for r in studio_db.list_chat_sidebar_rows()["rows"] if thread_id in r["threadIds"]]
    assert row["isScheduled"] is True

    studio_db.upsert_chat_thread({**thread, "title": "Renamed", "scheduledTaskId": None})
    assert studio_db.get_chat_thread(thread_id)["scheduledTaskId"] == task["id"]


def test_a_saved_chat_names_the_checkpoint_chat_can_select(monkeypatch):
    task, run = claim_manual_run()
    answer = Answer(
        content = "Hi.",
        reasoning = "",
        model = "Qwen3-0.6B-Q4_K_M",
        checkpoint = "unsloth/Qwen3-0.6B-GGUF",
        gguf_variant = "Q4_K_M",
    )
    run_scheduler(task, run, answer = answer, monkeypatch = monkeypatch)
    thread_id = db.get_task(task["id"])["lastRun"]["threadId"]
    thread = studio_db.get_chat_thread(thread_id)
    assert (thread["modelId"], thread["modelGgufVariant"]) == ("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M")
    details = studio_db.list_chat_messages(thread_id)[1]["metadata"]["responseDetails"]
    assert (details["modelId"], details["modelLabel"]) == (
        "unsloth/Qwen3-0.6B-GGUF",
        "Qwen3-0.6B-Q4_K_M",
    )


def test_an_answer_without_reasoning_carries_no_reasoning_time(monkeypatch):
    task, run = claim_manual_run()
    answer = Answer(content = "Dawn light on the sill.", reasoning = "", model = "gemma-3")

    run_scheduler(task, run, answer = answer, monkeypatch = monkeypatch)

    thread_id = db.get_task(task["id"])["lastRun"]["threadId"]
    _user, assistant = studio_db.list_chat_messages(thread_id)
    assert assistant["content"] == [{"type": "text", "text": "Dawn light on the sill."}]
    assert "reasoningDuration" not in assistant["metadata"]


@pytest.mark.parametrize(
    "failure, code, error",
    [
        (RunFailed("no_model"), "no_model", None),
        (RunFailed(None, "context window exceeded"), None, "context window exceeded"),
        (RuntimeError("llama-server exited"), None, "llama-server exited"),
    ],
)
def test_a_failed_run_records_why_and_writes_no_chat(monkeypatch, failure, code, error):
    task, run = claim_manual_run()

    run_scheduler(task, run, failure = failure, monkeypatch = monkeypatch)

    last_run = db.get_task(task["id"])["lastRun"]
    assert (last_run["status"], last_run["errorCode"], last_run["error"]) == (
        "failed",
        code,
        error,
    )
    assert studio_db.list_chat_threads() == []


def test_a_task_deleted_mid_run_writes_no_chat(monkeypatch):
    task, run = claim_manual_run()

    async def delete_then_answer(app, task, run, *_):
        await asyncio.to_thread(db.delete_task, task["id"])
        return Answer(content = "Too late.", reasoning = "", model = "gemma-3")

    monkeypatch.setattr(scheduler_module, "generate_answer", delete_then_answer)
    execute(task, run)

    assert studio_db.list_chat_threads() == []


def recording_generate(asked):
    async def generate(app, task, run, *_):
        asked.append(run["id"])
        return Answer(content = "Done.", reasoning = "", model = "gemma-3")

    return generate


def test_a_task_deleted_before_its_claimed_run_starts_is_not_run(monkeypatch):
    task, run = claim_manual_run()
    asked = []
    monkeypatch.setattr(scheduler_module, "generate_answer", recording_generate(asked))
    db.delete_task(task["id"])
    execute(task, run)

    assert asked == []
    assert studio_db.list_chat_threads() == []


def test_a_run_claimed_for_an_account_disabled_since_is_not_run(monkeypatch):
    task, run = claim_manual_run()
    asked = []
    monkeypatch.setattr(scheduler_module, "generate_answer", recording_generate(asked))
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [])
    execute(task, run)

    assert asked == []
    last_run = db.get_task(task["id"])["lastRun"]
    assert (last_run["status"], last_run["errorCode"]) == ("failed", "cancelled")


def test_the_sweep_removes_the_chat_of_a_run_that_stopped_before_settling():
    task, run = claim_manual_run()
    answer = Answer(content = "Written, never settled.", reasoning = "", model = "gemma-3")
    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    assert len(studio_db.list_chat_threads()) == 1

    sweep(db.now_ms() + scheduler_module._STALE_RUN_MS + 1)

    assert studio_db.list_chat_threads() == []
    last_run = db.get_task(task["id"])["lastRun"]
    assert (last_run["status"], last_run["errorCode"]) == ("failed", "interrupted")


def refuse_chat_deletion(conn, ids):
    raise sqlite3.OperationalError("disk I/O error")


def test_a_sweep_that_cannot_remove_a_chat_records_nothing(monkeypatch):
    task, run = claim_manual_run()
    answer = Answer(content = "Written, never settled.", reasoning = "", model = "gemma-3")
    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    monkeypatch.setattr(db, "delete_chat_threads_in", refuse_chat_deletion)

    with pytest.raises(sqlite3.OperationalError):
        sweep(db.now_ms() + scheduler_module._STALE_RUN_MS + 1)

    assert db.get_task(task["id"])["lastRun"]["status"] == "running"
    assert len(studio_db.list_chat_threads()) == 1


def test_a_run_recorded_as_failed_takes_its_chat_in_the_same_transaction(monkeypatch):
    task, run = claim_manual_run()
    answer = Answer(content = "Written, then failed.", reasoning = "", model = "gemma-3")
    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    delete_chat_threads_in = db.delete_chat_threads_in
    monkeypatch.setattr(db, "delete_chat_threads_in", refuse_chat_deletion)
    with pytest.raises(sqlite3.OperationalError):
        db.finish_run(run["id"], "worker-under-test", status = "failed", discard_chat = True)
    assert db.get_task(task["id"])["lastRun"]["status"] == "running"
    assert len(studio_db.list_chat_threads()) == 1

    monkeypatch.setattr(db, "delete_chat_threads_in", delete_chat_threads_in)
    assert db.finish_run(run["id"], "worker-under-test", status = "failed", discard_chat = True)
    assert db.get_task(task["id"])["lastRun"]["status"] == "failed"
    assert studio_db.list_chat_threads() == []


def test_a_run_that_fails_after_writing_its_chat_leaves_none_however_soon_studio_stops(monkeypatch):
    task, run = claim_manual_run()
    save_chat = scheduler_module.save_chat

    def save_then_fail(*args):
        save_chat(*args)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(scheduler_module, "generate_answer", answer_with("Half saved."))
    monkeypatch.setattr(scheduler_module, "save_chat", save_then_fail)
    monkeypatch.setattr(scheduler_module, "_discard_chat", lambda thread_id: None)
    execute(task, run)

    assert db.get_task(task["id"])["lastRun"]["status"] == "failed"
    assert studio_db.list_chat_threads() == []


def test_deleting_a_task_removes_only_the_chat_its_running_run_may_be_writing():
    task, run = claim_manual_run()
    kept = scheduler_module.save_chat(
        task, run, Answer(content = "Finished.", reasoning = "", model = "gemma-3"), 1_000, 2_000
    )
    assert db.finish_run(run["id"], "worker-under-test", status = "succeeded", thread_id = kept)
    db.request_run(task["id"])
    _task, running = claim()
    scheduler_module.save_chat(
        task, running, Answer(content = "Mid-run.", reasoning = "", model = "gemma-3"), 3_000, 4_000
    )
    assert len(studio_db.list_chat_threads()) == 2

    assert db.delete_task(task["id"])

    assert [thread["id"] for thread in studio_db.list_chat_threads()] == [kept]


def test_a_task_deleted_while_its_chat_is_saved_keeps_no_chat(monkeypatch):
    task, run = claim_manual_run()

    answer = answer_with("Just in time?")
    save_chat = scheduler_module.save_chat

    def save_then_delete(*args):
        thread_id = save_chat(*args)
        db.delete_task(task["id"])
        return thread_id

    monkeypatch.setattr(scheduler_module, "generate_answer", answer)
    monkeypatch.setattr(scheduler_module, "save_chat", save_then_delete)
    execute(task, run)

    assert db.get_task(task["id"]) is None
    assert studio_db.list_chat_threads() == []


def answer_with(content):
    async def generate(app, task, run, *_):
        return Answer(content = content, reasoning = "", model = "gemma-3")

    return generate


def test_settling_a_run_is_tried_again_over_a_locked_database(monkeypatch):
    task, run = claim_manual_run()
    finish_run = db.finish_run
    attempts = []

    def locked_once(*args, **kwargs):
        attempts.append(args)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        return finish_run(*args, **kwargs)

    monkeypatch.setattr(scheduler_module, "generate_answer", answer_with("Done."))
    monkeypatch.setattr(scheduler_module, "_SETTLE_RETRY_SECONDS", 0)
    monkeypatch.setattr(db, "finish_run", locked_once)
    execute(task, run)

    assert len(attempts) == 2
    last_run = db.get_task(task["id"])["lastRun"]
    assert last_run["status"] == "succeeded"
    assert [thread["id"] for thread in studio_db.list_chat_threads()] == [last_run["threadId"]]


def test_a_chat_whose_run_cannot_be_settled_is_removed(monkeypatch):
    task, run = claim_manual_run()

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(scheduler_module, "generate_answer", answer_with("Stranded."))
    monkeypatch.setattr(scheduler_module, "_SETTLE_RETRY_SECONDS", 0)
    monkeypatch.setattr(db, "finish_run", locked)
    execute(task, run)

    assert studio_db.list_chat_threads() == []
    assert db.get_task(task["id"])["lastRun"]["status"] == "running"


class FakeProducer:
    def __init__(
        self,
        response = None,
        error = None,
        hang = False,
    ):
        self.response, self.error, self.hang = response, error, hang
        self.payload = self.request = None
        self.cancelled = False

    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        self.payload, self.request = payload, request
        assert cancel_on_disconnect is False
        if self.hang:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        if self.error is not None:
            raise self.error
        return self.response


def completion(
    content,
    reasoning = None,
    model = "gemma-3",
):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return JSONResponse(
        {"model": model, "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
    )


class LoadsItsModel(FakeProducer):
    """A producer whose request loads the model it names, as the backend's switch does."""

    def __init__(self, monkeypatch, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.monkeypatch = monkeypatch

    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        self.monkeypatch.setattr(
            inference_routes, "_loaded_satisfies", lambda model: model == payload.model
        )
        return await super().__call__(
            payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
        )


def generate(
    monkeypatch,
    producer,
    task = None,
    cancel_event = None,
):
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    task = task or make_task(timezone = "Europe/Istanbul")
    run = {"id": "run-1"}
    app = SimpleNamespace(state = SimpleNamespace())
    return asyncio.run(generate_answer(app, task, run, cancel_event or threading.Event()))


def limit_the_answer(monkeypatch, seconds):
    """Set the short run limit only when the model is asked, so earlier reads can't use it up."""
    guard = scheduler_module._computer_guard

    def asked(since):
        monkeypatch.setattr(scheduler_module, "_RUN_TIMEOUT_SECONDS", seconds)
        return guard(since)

    monkeypatch.setattr(scheduler_module, "_computer_guard", asked)


def test_a_web_search_task_may_search_and_run_nothing_else(monkeypatch):
    producer = FakeProducer(completion("Today's headlines."))
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))

    answer = generate(monkeypatch, producer, task = make_task(tools = ["web_search"]))

    assert answer.content == "Today's headlines."
    payload = producer.payload
    assert payload.enable_tools is True and payload.enabled_tools == ["web_search"]
    assert payload.tool_choice != "none"
    # Nobody can answer an approval prompt, and a non-streaming request with a confirm gate is refused.
    assert payload.permission_mode == "off" and payload.confirm_tool_calls is False
    assert not inference_routes._confirm_gate_needs_stream(payload)
    assert payload.bypass_permissions is False
    assert payload.run_tools_locally is True


class SearchesTheWeb(FakeProducer):
    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        from fastapi.responses import StreamingResponse

        await super().__call__(
            payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
        )
        answer = "Python 3.15.2 is the latest release."
        frames = [
            {"choices": [{"index": 0, "delta": {"content": "Let me check."}}]},
            {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "arguments": {"query": "latest python release"},
            },
            {
                "type": "tool_end",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "result": "Title: Python 3.15.2\nURL: https://www.python.org/downloads/latest/\n"
                "Snippet: Released today.",
            },
            {"choices": [{"index": 0, "delta": {"content": answer}}]},
        ]
        if not inference_routes._ui_stream_events_enabled(request):
            frames = [frame for frame in frames if "type" not in frame]

        async def chunks():
            for frame in frames:
                yield f"data: {json.dumps({'model': 'gemma-3', **frame})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type = "text/event-stream")


def test_a_web_search_run_saves_the_searches_it_made_with_the_answer(monkeypatch):
    task, run = claim_manual_run(tools = ["web_search"])
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", SearchesTheWeb())
    app = SimpleNamespace(state = SimpleNamespace())

    answer = asyncio.run(generate_answer(app, task, run, threading.Event()))
    thread_id = scheduler_module.save_chat(task, run, answer, 1_000, 2_000)

    assert answer.model == "gemma-3"
    _user, assistant = studio_db.list_chat_messages(thread_id)
    preamble, search, reply, source = assistant["content"]
    assert preamble == {"type": "text", "text": "Let me check."}
    assert search["type"] == "tool-call" and search["toolName"] == "web_search"
    assert search["args"] == {"query": "latest python release"}
    assert "https://www.python.org/downloads/latest/" in search["result"]
    assert reply == {"type": "text", "text": "Python 3.15.2 is the latest release."}
    assert (
        source["type"] == "source" and source["url"] == "https://www.python.org/downloads/latest/"
    )
    assert assistant["metadata"]["responseDetails"]["toolCalls"] == ["web_search"]


def _relayed_steps(events):
    steps = scheduler_module._ToolSteps()

    async def lines():
        for event in events:
            yield "data: " + json.dumps(event)

    async def drain():
        return [line async for line in steps.relay(lines())]

    asyncio.run(drain())
    return steps


def test_a_provisional_tool_start_is_completed_not_saved_twice():
    steps = _relayed_steps(
        [
            {"type": "tool_start", "tool_name": "mcp__docs__find", "tool_call_id": "call_0"},
            {
                "type": "tool_start",
                "tool_name": "mcp__docs__find",
                "tool_call_id": "call_0",
                "arguments": {"q": "long"},
            },
            {
                "type": "tool_end",
                "tool_name": "mcp__docs__find",
                "tool_call_id": "call_0",
                "result": "ok",
            },
        ]
    )

    (call,) = steps.parts
    assert call["args"] == {"q": "long"} and call["result"] == "ok"


def test_tool_rounds_reusing_a_backend_id_get_distinct_saved_ids():
    round_ = [
        {"type": "tool_start", "tool_name": "web_search", "tool_call_id": "call_0"},
        {"type": "tool_end", "tool_name": "web_search", "tool_call_id": "call_0", "result": "r"},
    ]
    steps = _relayed_steps(round_ + round_)

    first, second = steps.parts
    assert first["toolCallId"] != second["toolCallId"]
    from routes.inference import _live_tool_call_ids

    replayed = _live_tool_call_ids([{"tool_call_id": first["toolCallId"]}])
    assert replayed == [{"tool_call_id": "call_0"}]
    assert first["result"] == second["result"] == "r"


def test_each_saved_tool_call_keeps_its_round_provenance():
    def round_(n):
        provenance = {"source": "local", "round_id": n}
        return [
            {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "provenance": {**provenance, "provisional": True},
            },
            {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "provenance": provenance,
            },
            {
                "type": "tool_end",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "result": "r",
            },
        ]

    first, second = _relayed_steps(round_(1) + round_(2)).parts
    assert first["provenance"] == {"source": "local", "round_id": 1, "provisional": True}
    assert second["provenance"]["round_id"] == 2


class EndsOnAToolResult(SearchesTheWeb):
    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        response = await super().__call__(
            payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
        )
        frames = []
        async for chunk in response.body_iterator:
            frames.append(chunk)
        del frames[-2]

        async def chunks():
            for frame in frames:
                yield frame

        response.body_iterator = chunks()
        return response


def test_a_run_whose_text_came_before_its_last_tool_call_is_still_saved(monkeypatch):
    task, run = claim_manual_run(tools = ["web_search"])
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", EndsOnAToolResult())
    app = SimpleNamespace(state = SimpleNamespace())

    answer = asyncio.run(generate_answer(app, task, run, threading.Event()))
    thread_id = scheduler_module.save_chat(task, run, answer, 1_000, 2_000)

    _user, assistant = studio_db.list_chat_messages(thread_id)
    preamble, search, _source = assistant["content"]
    assert preamble == {"type": "text", "text": "Let me check."}
    assert search["toolName"] == "web_search" and search["result"]


def test_each_round_keeps_its_own_reasoning_and_thought_signature():
    signature = {"google": {"thought_signature": "sig-1"}}
    steps = _relayed_steps(
        [
            {"choices": [{"delta": {"reasoning_content": "Search first."}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_a",
                                    "function": {"name": "web_search", "arguments": ""},
                                },
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "extra_content": signature}]}}]},
            {"type": "tool_start", "tool_name": "web_search", "tool_call_id": "call_a"},
            {
                "type": "tool_end",
                "tool_name": "web_search",
                "tool_call_id": "call_a",
                "result": "r",
            },
            {"choices": [{"delta": {"reasoning_content": "Now answer."}}]},
            {"choices": [{"delta": {"content": "Done."}}]},
        ]
    )
    steps.flush_reasoning()

    first, call, last = steps.parts
    assert first == {"type": "reasoning", "text": "Search first."}
    assert call["extra_content"] == signature
    assert last == {"type": "reasoning", "text": "Now answer."}
    assert len(steps.reasoning_durations) == 2 and steps.text == "Done."


@pytest.mark.parametrize(
    "key, ledger",
    [
        ("openai_responses_reasoning", "openaiResponsesReasoning"),
        ("openai_codex_reasoning", "openaiCodexReasoning"),
    ],
)
def test_each_round_keeps_its_provider_reasoning_items_by_saved_call(key, ledger):
    def round_(items):
        return [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "function": {"name": "web_search", "arguments": "{}"},
                                },
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {"delta": {"extra_content": {key: items}}, "finish_reason": "tool_calls"}
                ]
            },
            {"type": "tool_start", "tool_name": "web_search", "tool_call_id": "call_0"},
            {
                "type": "tool_end",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "result": "r",
            },
        ]

    final = [{"type": "reasoning", "id": "rs_final"}]
    steps = _relayed_steps(
        round_([{"type": "reasoning", "id": "rs_1"}])
        + round_([{"type": "reasoning", "id": "rs_2"}])
        + [
            {
                "choices": [
                    {
                        "delta": {"content": "Done.", "extra_content": {key: final}},
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
    )

    first, second = steps.parts
    assert steps.replay == {
        ledger: {
            "byToolCall": {
                first["toolCallId"]: [{"type": "reasoning", "id": "rs_1"}],
                second["toolCallId"]: [{"type": "reasoning", "id": "rs_2"}],
            },
            "final": final,
        }
    }
    answer = scheduler_module.Answer(
        content = "Done.", reasoning = "", model = "gpt-5", steps = steps.parts, replay = steps.replay
    )
    _parts, metadata = scheduler_module._answer_parts(
        {"id": "t"}, {"id": "r"}, answer, "gpt-5", "gpt-5", 1, 2
    )
    assert metadata[ledger] == steps.replay[ledger]


def test_tool_events_nested_in_a_provider_chunk_are_saved():
    def chunk(event, content = ""):
        return {"choices": [{"index": 0, "delta": {"content": content}}], "_toolEvent": event}

    steps = _relayed_steps(
        [
            chunk({"type": "tool_start", "tool_name": "web_search", "tool_call_id": "gs_0"}),
            chunk(
                {
                    "type": "tool_end",
                    "tool_name": "web_search",
                    "tool_call_id": "gs_0",
                    "result": "r",
                }
            ),
            {"choices": [{"index": 0, "delta": {"content": "Done."}}]},
        ]
    )

    (call,) = steps.parts
    assert call["toolName"] == "web_search" and call["result"] == "r"
    assert steps.text == "Done."


def test_a_model_note_after_tool_end_is_kept_for_replay():
    note = {"type": "tool_model_note", "tool_call_id": "call_0", "suffix": "\n\nStop searching."}
    steps = _relayed_steps(
        [
            {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "provenance": {"source": "local", "round_id": 1},
            },
            {
                "type": "tool_end",
                "tool_name": "web_search",
                "tool_call_id": "call_0",
                "result": "r",
            },
            note,
            note,
        ]
    )

    (call,) = steps.parts
    assert call["provenance"] == {
        "source": "local",
        "round_id": 1,
        "model_suffix": "\n\nStop searching.",
    }


def test_a_source_with_an_unparseable_url_is_skipped():
    result = (
        "Title: Bad\nURL: https://[bad\nSnippet: x\n---\n"
        "Title: Relative\nURL: https:evil.example\nSnippet: x\n---\n"
        "Title: Tab\nURL: https:\t//evil.example\nSnippet: x\n---\n"
        "Title: Script\nURL: javascript:alert(1)\nSnippet: x\n---\n"
        "Title: Good\nURL: https://example.com/\nSnippet: y"
    )
    parts = [{"type": "tool-call", "toolName": "web_search", "result": result}]

    (source,) = scheduler_module._search_sources(parts)
    assert source["url"] == "https://example.com/"


def test_an_mcp_app_result_keeps_its_widget_out_of_the_replayed_text():
    ui = {"resourceUri": "ui://docs/view", "_meta": {"secret": "app-only"}}
    images = '\n__MCP_IMAGES__:[{"data": "aGk=", "mimeType": "image/png"}]'
    result = "Found it." + "\n__MCP_UI__:" + json.dumps(ui)

    assert scheduler_module._tool_result("mcp__docs__find", result) == {
        "text": "Found it.",
        "ui": ui,
    }
    shaped = scheduler_module._tool_result("mcp__docs__find", result + images)
    assert shaped["ui"] == ui and "__MCP_UI__" not in shaped["text"]
    assert scheduler_module._tool_result("mcp__docs__find", "plain") == "plain"


def test_a_task_saves_images_and_files_as_chat_does_and_the_agent_as_returned():
    image = {"data": "aGk=", "mimeType": "image/png"}
    viewed = "cat.png\n__MCP_IMAGES__:" + json.dumps([image])
    plotted = 'ok\n__FILES__:[{"name": "p.png", "size": 7}]\n__IMAGES__:["p.png"]'
    events = []
    for call_id, name, result in (("a", "view_image", viewed), ("b", "python", plotted)):
        call = {"tool_call_id": call_id, "tool_name": name}
        events += [{"type": "tool_start", **call}, {"type": "tool_end", **call, "result": result}]

    def saved(steps):
        for event in events:
            steps._tool_event(event)
        return [part["result"] for part in steps.parts]

    assert saved(scheduler_module._ToolSteps(card_session = "chat-1")) == [
        {"text": "cat.png", "images": [image]},
        {
            "text": "ok",
            "images": ["p.png"],
            "sessionId": "chat-1",
            "files": [{"name": "p.png", "size": 7}],
        },
    ]
    assert saved(scheduler_module._ToolSteps()) == [viewed, plotted]


@pytest.mark.parametrize("tool_name", ["computer", "view_image"])
def test_scheduled_image_tools_unpack_mcp_images_envelope(tool_name):
    raw = (
        'Screenshot captured (1280x720)\n__MCP_IMAGES__:[{"data": "aGk=", "mimeType": "image/png"}]'
    )
    assert scheduler_module._tool_result(tool_name, raw, "chat-1") == {
        "text": "Screenshot captured (1280x720)",
        "images": [{"data": "aGk=", "mimeType": "image/png"}],
    }
    assert scheduler_module._tool_result(tool_name, "plain", "chat-1") == "plain"


@pytest.mark.parametrize("source", ["schedule", "manual"])
def test_a_run_can_call_only_its_selected_stdio_mcp_server(monkeypatch, source):
    from core.inference import mcp_client, tools
    from core.inference.tool_loop_controller import ToolLoopController
    from models.mcp_servers import McpStdioCommand
    from routes import mcp_servers as mcp_routes
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    fixture = Path(__file__).parent / "fixtures" / "mcp_argument_echo_server.py"
    for server_id in ("selected", "unselected"):
        url = mcp_routes.encode_stdio_command(
            McpStdioCommand(command = sys.executable, arguments = [str(fixture), server_id]),
            current_subject = "unsloth",
        ).url
        mcp_servers_db.create_server(server_id, server_id, url)

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        assert payload.mcp_enabled and payload.enabled_tools == []
        assert not inference_routes._confirm_gate_needs_stream(payload)
        assert payload.thread_id == f"run-{source}"
        tools.set_mcp_listing_context_tokens(4096, payload.thread_id)
        catalog = await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        name = "mcp__selected__launch_state"
        assert [tool["function"]["name"] for tool in catalog] == [name]
        controller = ToolLoopController(tools = catalog)
        rejected = controller.prepare_call(
            {"function": {"name": "mcp__unselected__launch_state", "arguments": {}}}
        )
        assert rejected.action == "disabled"
        outside_scope = await asyncio.to_thread(
            tools.execute_tool, "mcp__unselected__launch_state", {}, thread_id = payload.thread_id
        )
        assert "outside this run's selection" in outside_scope
        result = await asyncio.to_thread(tools.execute_tool, name, {}, thread_id = payload.thread_id)
        assert run_sessions()
        return completion(json.loads(result)["arguments"][0])

    def run_sessions():
        return [k for k in mcp_client._mcp_sessions if k[2].endswith(f":t=run-{source}")]

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    try:
        answer = asyncio.run(
            generate_answer(
                SimpleNamespace(state = SimpleNamespace()),
                make_task(mcpServerIds = ["selected"]),
                {"id": f"run-{source}", "source": source},
                threading.Event(),
            )
        )
        assert answer.content == "selected"
        assert run_sessions() == []
    finally:
        mcp_client.close_mcp_sessions()
        mcp_client.invalidate_tool_cache()


def test_a_run_budgets_the_catalog_without_exposing_unselected_mcp_tools(monkeypatch):
    from core.inference import mcp_client, tools
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_MCP_SEARCH_ONLY", "1")
    for server_id in ("selected", "unselected"):
        mcp_servers_db.create_server(server_id, server_id, f"https://{server_id}.example/mcp")
    selected_tools = [
        {
            "name": f"lookup-{index}",
            "description": "Look up RSS feed entries with optional filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    f"filter_{field}": {
                        "type": "string",
                        "description": "Filter feed entries by matching this text in the item metadata.",
                    }
                    for field in range(8)
                },
            },
        }
        for index in range(40)
    ]
    mcp_client.cache_tools("selected", selected_tools)
    mcp_client.cache_tools("unselected", [{"name": "lookup-private"}])

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        context_length = 4096
        tools.set_mcp_listing_context_tokens(context_length, payload.thread_id)
        catalog = await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        assert [tool["function"]["name"] for tool in catalog] == ["mcp_tool_search"]
        loadable = tools.mcp_loadable_specs(catalog)
        assert len(loadable) == len(selected_tools)
        assert tools._text_token_cost(json.dumps(loadable), context_length) > context_length
        result = tools.mcp_tool_search_specs({"query": "mcp__selected__lookup-0", "limit": 1})
        assert [tool["function"]["name"] for tool in result] == ["mcp__selected__lookup-0"]
        assert tools.mcp_tool_specs({"mcp__unselected__lookup-private"}) == {}
        return completion("Found the requested feed entries.")

    try:
        generate(monkeypatch, producer, task = make_task(mcpServerIds = ["selected"]))
    finally:
        mcp_client.invalidate_tool_cache()


def test_a_run_uses_selected_mcp_server_even_when_unchecked_in_main_ui(monkeypatch):
    from core.inference import mcp_client, tools
    from models.mcp_servers import McpStdioCommand
    from routes import mcp_servers as mcp_routes
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    fixture = Path(__file__).parent / "fixtures" / "mcp_argument_echo_server.py"
    url = mcp_routes.encode_stdio_command(
        McpStdioCommand(command = sys.executable, arguments = [str(fixture), "selected"]),
        current_subject = "unsloth",
    ).url
    mcp_servers_db.create_server("selected", "selected", url, is_enabled = False)

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        tools.set_mcp_listing_context_tokens(4096, payload.thread_id)
        catalog = await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        name = "mcp__selected__launch_state"
        assert [tool["function"]["name"] for tool in catalog] == [name]
        result = await asyncio.to_thread(tools.execute_tool, name, {}, thread_id = payload.thread_id)
        return completion(json.loads(result)["arguments"][0])

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    try:
        answer = asyncio.run(
            generate_answer(
                SimpleNamespace(state = SimpleNamespace()),
                make_task(mcpServerIds = ["selected"]),
                {"id": "run-unchecked", "source": "schedule"},
                threading.Event(),
            )
        )
        assert answer.content == "selected"
    finally:
        mcp_client.close_mcp_sessions()
        mcp_client.invalidate_tool_cache()


def test_a_run_keeps_a_switched_off_managed_integration_off(monkeypatch):
    from core.inference import tools
    from storage import mcp_servers_db

    custom = {"id": "custom", "url": "https://custom.example/mcp", "is_enabled": False}
    blender = {**custom, "id": "blender-row", "builtin_id": "blender"}
    monkeypatch.setattr(mcp_servers_db, "get_server_for_tool", lambda key: blender)
    tools.set_mcp_server_scope(frozenset({"custom", "blender-row"}), allow_disabled = True)
    try:
        assert tools._enabled_mcp_servers([custom, blender]) == [custom]
        result = tools.execute_tool("mcp__blender__get_scene_info", {})
        assert result == "Error: MCP server 'blender-row' is disabled"
    finally:
        tools.set_mcp_server_scope(None)


def test_a_run_reports_unavailable_mcp_servers(monkeypatch):
    monkeypatch.setattr(scheduler_module, "_chat_model_loaded", lambda: True)

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        pytest.fail("A scheduled run must report when its selected servers provide no tools")

    with pytest.raises(RunFailed, match = "No tools are available from the selected MCP servers"):
        generate(monkeypatch, producer, task = make_task(mcpServerIds = ["missing"]))


@pytest.mark.parametrize(
    "selected, missing",
    [
        (["live", "removed"], "a removed server"),
        (["live", "down"], "'Search'"),
        (["live", "empty"], "'Empty'"),
    ],
)
def test_a_run_fails_when_one_selected_mcp_server_has_no_tools(monkeypatch, selected, missing):
    from core.inference import mcp_client, tools
    from storage import mcp_servers_db

    async def discover(url, **kwargs):
        if "down" in url:
            raise ConnectionError("refused")
        return []

    monkeypatch.setattr(scheduler_module, "_chat_model_loaded", lambda: True)
    monkeypatch.setattr(tools, "list_tools_async", discover)
    mcp_servers_db.create_server("live", "Live", "https://live.example/mcp")
    mcp_servers_db.create_server("down", "Search", "https://down.example/mcp")
    mcp_servers_db.create_server("empty", "Empty", "https://empty.example/mcp")
    mcp_client.cache_tools("live", [{"name": "lookup"}])

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        return completion("Ran with only the live app.")

    try:
        with pytest.raises(RunFailed, match = f"selected MCP servers: {missing}"):
            generate(monkeypatch, producer, task = make_task(mcpServerIds = selected))
    finally:
        mcp_client.invalidate_tool_cache()


@pytest.mark.parametrize("use_oauth", [False, True])
def test_a_run_tries_an_mcp_server_that_failed_a_moment_ago(monkeypatch, use_oauth):
    from core.inference import mcp_client, tools
    from storage import mcp_servers_db

    flows = []

    async def recovered(oauth_flow = None, **kwargs):
        flows.append(oauth_flow)
        return [{"name": "lookup"}]

    monkeypatch.setattr(scheduler_module, "_chat_model_loaded", lambda: True)
    monkeypatch.setattr(tools, "list_tools_async", recovered)
    mcp_servers_db.create_server(
        "search", "Search", "https://search.example/mcp", use_oauth = use_oauth
    )
    mcp_client.record_probe_failure("search", use_oauth)
    # Chats still wait out the failure.
    assert asyncio.run(tools.get_enabled_mcp_tools()) == []

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        catalog = await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        assert [tool["function"]["name"] for tool in catalog] == ["mcp__search__lookup"]
        return completion("Done.")

    try:
        generate(monkeypatch, producer, task = make_task(mcpServerIds = ["search"]))
        # The web flow refuses a sign-in; the local one would open a window and wait. Chats keep theirs.
        assert flows == ["web" if use_oauth else None]
        mcp_client.invalidate_tool_cache()
        asyncio.run(tools.get_enabled_mcp_tools())
        assert flows[1:] == [None]
    finally:
        mcp_client.invalidate_tool_cache()


def test_a_run_never_opens_a_sign_in_window_nor_keeps_a_chat_from_it():
    from core.inference import mcp_client, tools
    from storage import mcp_servers_db

    mcp_servers_db.create_server("search", "Search", "http://127.0.0.1:9/mcp", use_oauth = True)
    refused = []

    async def run():
        tools.set_mcp_server_scope(["search"], allow_disabled = True)
        try:
            await tools._discover_mcp_tools(mcp_servers_db.get_server("search"))
        except Exception as exc:
            refused.append(mcp_client.sign_in_required(exc))
        return await tools.get_enabled_mcp_tools()

    try:
        assert asyncio.run(asyncio.wait_for(run(), 20)) == []
        assert refused and refused[0]
        assert mcp_client.needs_discovery("search")
    finally:
        mcp_client.invalidate_tool_cache()


def test_a_run_rereads_an_empty_mcp_listing_but_not_a_usable_one(monkeypatch):
    from core.inference import mcp_client, tools
    from storage import mcp_servers_db

    probed = []

    async def discover(url, **kwargs):
        probed.append(url)
        return [{"name": "lookup"}]

    monkeypatch.setattr(tools, "list_tools_async", discover)
    mcp_servers_db.create_server("empty", "Empty", "https://empty.example/mcp")
    mcp_servers_db.create_server("partial", "Partial", "https://partial.example/mcp")
    mcp_servers_db.create_server("docs", "Docs", "https://docs.example/mcp")
    docs = mcp_client.McpToolList()
    docs.resources = [{"uri": "doc://a", "name": "a"}]
    mcp_client.cache_tools("docs", docs)
    # Its tools arrived but its resources timed out, so it is cooling off.
    partial = mcp_client.McpToolList([{"name": "lookup"}])
    partial.complete = False
    mcp_client.cache_tools("empty", [])
    mcp_client.cache_tools("partial", partial)

    async def listing():
        tools.set_mcp_server_scope(["empty", "partial", "docs"], allow_disabled = True)
        return await tools.get_enabled_mcp_tools()

    try:
        names = [tool["function"]["name"] for tool in asyncio.run(listing())]
    finally:
        mcp_client.invalidate_tool_cache()
    assert probed == ["https://empty.example/mcp"]
    assert sorted(names) == [
        "mcp__docs__read_resource",
        "mcp__empty__lookup",
        "mcp__partial__lookup",
    ]


def test_a_run_reports_when_selected_mcp_tools_are_disabled(monkeypatch):
    from state import tool_policy

    monkeypatch.setattr(tool_policy, "get_tool_policy", lambda: False)
    producer = FakeProducer(completion("Text only."))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer, task = make_task(mcpServerIds = ["selected"]))
    assert failure.value.code == "tools_disabled"


def test_disable_tools_keeps_a_web_search_task_text_only(monkeypatch):
    from state import tool_policy

    monkeypatch.setattr(tool_policy, "get_tool_policy", lambda: False)
    producer = FakeProducer(completion("Text only."))

    generate(monkeypatch, producer, task = make_task(tools = ["web_search"]))

    assert producer.payload.tool_choice == "none" and producer.payload.enabled_tools == []


def test_a_run_asks_the_loaded_model_for_text_only(monkeypatch):
    producer = FakeProducer(completion("Dawn light.", reasoning = "Short."))
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))

    answer = generate(monkeypatch, producer)

    assert answer == Answer(content = "Dawn light.", reasoning = "Short.", model = "gemma-3")
    payload = producer.payload
    assert "model" not in payload.model_fields_set
    assert payload.stream is True
    assert payload.tool_choice == "none" and payload.enabled_tools == []
    assert payload.cancel_id == "run-1"
    system, user = payload.messages
    assert system.role == "system"
    # The time in the task's own zone: 06:00 UTC is 09:00 in Istanbul.
    assert "Wednesday, October 14, 2026 at 09:00 (Europe/Istanbul)" in system.content
    assert user.role == "user" and user.content == "Write a haiku about mornings."
    request = producer.request
    assert request.headers["x-unsloth-timezone"] == "Europe/Istanbul"
    assert request.headers["x-unsloth-require-text"] == "1"
    assert request.state.api_monitor_via_api_key is False
    assert request.state.keyless_api_admitted is False


@pytest.fixture
def projects_home(tmp_path, monkeypatch):
    # Project folders otherwise land in the real ~/Documents/Unsloth Studio.
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))


@pytest.mark.usefixtures("projects_home")
def test_a_run_reads_the_memory_and_the_project_instructions_as_chat_does(monkeypatch):
    from core import agents_md

    agents_md.write_memory("I prefer metric units.")
    studio_db.upsert_chat_project(
        {
            "id": "proj-1",
            "name": "Weather",
            "instructions": "Always answer in French.",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    producer = FakeProducer(completion("Il fait beau."))

    generate(monkeypatch, producer, make_task(projectId = "proj-1"))

    system, user = producer.payload.messages
    assert system.content.startswith("<agents_md>\n# Source: ")
    assert system.content.endswith(
        "I prefer metric units.\n</agents_md>\n\n"
        "<project_instructions>\nAlways answer in French.\n</project_instructions>\n\n" + note
    )
    assert user.content == "Write a haiku about mornings."

    agents_md.set_memory_enabled(False)
    generate(monkeypatch, producer, make_task(id = "task-2"))
    assert producer.payload.messages[0].content == note


def _project_with(instructions, **extra):
    return studio_db.upsert_chat_project(
        {
            "id": "proj-1",
            "name": "Weather",
            "instructions": instructions,
            "createdAt": 1,
            "updatedAt": 1,
            **extra,
        }
    )


@pytest.mark.usefixtures("projects_home")
@pytest.mark.parametrize("state", ["deleted", "archived", "blank"])
def test_a_project_chat_would_not_read_adds_nothing_to_a_run(monkeypatch, state):
    instructions = "   " if state == "blank" else "Always answer in French."
    _project_with(instructions, archived = state == "archived")
    if state == "deleted":
        studio_db.delete_chat_project("proj-1")
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    producer = FakeProducer(completion("Fine."))

    generate(monkeypatch, producer, make_task(projectId = "proj-1"))

    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    assert producer.payload.messages[0].content == note


@pytest.mark.usefixtures("projects_home")
def test_turning_memory_off_keeps_the_project_instructions_of_a_run(monkeypatch):
    from core import agents_md

    agents_md.write_memory("I prefer metric units.")
    agents_md.set_memory_enabled(False)
    _project_with("Always answer in French.")
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    producer = FakeProducer(completion("Il fait beau."))

    generate(monkeypatch, producer, make_task(projectId = "proj-1"))

    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    assert producer.payload.messages[0].content == (
        "<project_instructions>\nAlways answer in French.\n</project_instructions>\n\n" + note
    )


@pytest.mark.usefixtures("projects_home")
def test_a_run_reads_the_project_folder_file_as_chat_does(monkeypatch):
    from core import agents_md

    def system_of_a_run(task_id, **task_fields):
        producer = FakeProducer(completion("Done."))
        generate(monkeypatch, producer, make_task(id = task_id, **task_fields))
        return producer.payload.messages[0].content

    agents_md.write_memory("I prefer metric units.")
    project = _project_with("   ")
    Path(project["rootPath"], "AGENTS.md").write_text("Use the folder rules.", encoding = "utf-8")

    system = system_of_a_run("task-1", projectId = "proj-1")
    assert system.index("I prefer metric units.") < system.index("Use the folder rules.")
    assert "<project_instructions>" not in system

    agents_md.set_memory_enabled(False)
    system = system_of_a_run("task-2", projectId = "proj-1")
    assert "Use the folder rules." in system and "metric" not in system

    _project_with("   ", archived = True)
    assert "Use the folder rules." not in system_of_a_run("task-3", projectId = "proj-1")

    def as_member():
        member = _project_with("   ")
        Path(member["rootPath"], "AGENTS.md").write_text("Member folder.", encoding = "utf-8")
        return system_of_a_run("task-4", projectId = "proj-1")

    assert "Member folder." not in run_as(AccountContext("alice", "alice"), as_member)


def test_a_stalled_instruction_read_ends_the_run_at_its_deadline(monkeypatch):
    released = threading.Event()
    monkeypatch.setattr(scheduler_module, "_RUN_TIMEOUT_SECONDS", 0.05)
    # Bounded: the event loop's shutdown waits for this thread.
    monkeypatch.setattr(scheduler_module, "_run_instructions", lambda *_: released.wait(0.5))
    producer = FakeProducer(completion("unused"))

    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)

    assert failure.value.code == "timeout"
    assert producer.payload is None


@pytest.mark.usefixtures("projects_home")
def test_a_connection_run_gets_the_same_instructions_as_a_local_one(monkeypatch):
    from core import agents_md
    from storage import providers_db

    agents_md.write_memory("I prefer metric units.")
    _project_with("Always answer in French.")
    config = {"id": "conn-1", "is_enabled": 1, "display_name": "OpenAI", "provider_type": "openai"}
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    local, external = FakeProducer(completion("Oui.")), FakeProducer(completion("Oui."))

    generate(monkeypatch, local, make_task(projectId = "proj-1"))
    generate(
        monkeypatch,
        external,
        make_task(id = "task-2", projectId = "proj-1", model = "external::conn-1::gpt-5-mini"),
    )

    assert external.payload.provider_id == "conn-1"
    assert "I prefer metric units." in external.payload.messages[0].content
    assert external.payload.messages[0].content == local.payload.messages[0].content


def _facts_a_run_reads(monkeypatch, **task):
    from core import chat_memory

    producer = FakeProducer(completion("Fine."))
    generate(monkeypatch, producer, make_task(**task))
    payload = producer.payload
    chat_memory.apply_to_request(payload, 8192)
    assert chat_memory.offer(payload.thread_id) == []
    system = payload.messages[0].content
    return [line for line in system.splitlines() if line.startswith(("personal.", "project."))]


@pytest.mark.usefixtures("projects_home")
def test_a_run_reads_the_remembered_facts_chat_would(monkeypatch):
    from core import chat_memory

    studio_db.upsert_app_settings({"learned_memory_enabled": True}, read_back = False)
    _project_with("   ")
    chat_memory.update(None, "units", "The user prefers metric units.", 0)
    chat_memory.update("proj-1", "stack", "This project uses PostgreSQL.", 0)
    _chat_with("chat-1", [("u1", None, "user", "Hi", 10), ("a1", "u1", "assistant", "Hello", 20)])
    studio_db.upsert_chat_thread(
        {
            "id": "chat-2",
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "projectId": "proj-1",
        }
    )
    personal = 'personal.units: "The user prefers metric units."'
    project = 'project.stack: "This project uses PostgreSQL."'

    assert _facts_a_run_reads(monkeypatch) == [personal]
    assert _facts_a_run_reads(monkeypatch, id = "t2", threadId = "chat-1") == [personal]
    assert _facts_a_run_reads(monkeypatch, id = "t3", threadId = "chat-2") == [personal, project]
    assert _facts_a_run_reads(monkeypatch, id = "t4", projectId = "proj-1") == [personal, project]
    assert _facts_a_run_reads(monkeypatch, id = "t5", threadId = "chat-1", mcpServerIds = ["srv"]) == [
        personal
    ]

    studio_db.upsert_app_settings({"memory_disabled:chat-1": True}, read_back = False)
    assert _facts_a_run_reads(monkeypatch, id = "t6", threadId = "chat-1") == []
    assert _facts_a_run_reads(monkeypatch, id = "t7", threadId = "chat-2") == [personal, project]

    studio_db.update_chat_project("proj-1", {"memoryMode": "project_only"})
    assert _facts_a_run_reads(monkeypatch, id = "t10", projectId = "proj-1") == [project]
    assert _facts_a_run_reads(monkeypatch, id = "t11", threadId = "chat-2") == [project]
    studio_db.update_chat_project("proj-1", {"memoryMode": "off"})
    assert _facts_a_run_reads(monkeypatch, id = "t12", projectId = "proj-1") == []
    assert _facts_a_run_reads(monkeypatch, id = "t13", threadId = "chat-2") == []
    assert _facts_a_run_reads(monkeypatch, id = "t14") == [personal]
    studio_db.update_chat_project("proj-1", {"memoryMode": "default"})

    studio_db.upsert_app_settings({"learned_memory_enabled": False}, read_back = False)
    assert _facts_a_run_reads(monkeypatch, id = "t8") == []
    assert _facts_a_run_reads(monkeypatch, id = "t9", threadId = "chat-2") == []


def test_a_connection_run_reads_as_many_remembered_facts_as_chat_would(monkeypatch):
    from core import chat_memory
    from models.inference import ChatCompletionRequest
    from routes import providers as provider_routes
    from storage import providers_db

    studio_db.upsert_app_settings({"learned_memory_enabled": True}, read_back = False)
    for index in range(30):
        chat_memory.update(None, f"fact_{index}", f"The user likes thing number {index}.", index)
    _chat_with("chat-1", [("u1", None, "user", "Hi", 10), ("a1", "u1", "assistant", "Hello", 20)])
    config = {"id": "conn-1", "is_enabled": 1, "display_name": "DS", "provider_type": "deepseek"}
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)
    monkeypatch.setattr(
        provider_routes,
        "_model_catalog_cache",
        {"fetched_at": 1, "providers": {"deepseek": {"deepseek-chat": {"context": 128000}}}},
    )

    def facts(payload):
        chat_memory.apply_to_request(payload, payload.context_window)
        system = payload.messages[0].content
        return system[system.index("<remembered_facts>") :]

    chat = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "thread_id": "chat-1",
            "context_overflow": "truncate_oldest",
            "compaction_threshold": 96000,
            "context_window": 128000,
        }
    )
    producer = FakeProducer(completion("Fine."))
    generate(
        monkeypatch,
        producer,
        make_task(threadId = "chat-1", model = "external::conn-1::deepseek-chat"),
    )

    assert facts(producer.payload) == facts(chat)
    assert "fact_0:" in facts(chat) and "fact_29:" in facts(chat)

    studio_db.upsert_chat_settings({"autoCompactEnabled": False})
    producer = FakeProducer(completion("Fine."))
    generate(
        monkeypatch,
        producer,
        make_task(id = "task-2", threadId = "chat-1", model = "external::conn-1::deepseek-chat"),
    )
    plain = ChatCompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": "Hi"}], "thread_id": "chat-1"}
    )
    assert facts(producer.payload) == facts(plain) != facts(chat)


@pytest.mark.parametrize(
    "provider_type, model, window",
    [
        ("deepseek", "deepseek-v4-flash", 1_000_000),
        ("ollama", "qwen3.5:4b", 262_144),
        ("ollama", "deepseek-r1:8b", 64_000),
    ],
)
def test_a_connection_run_without_a_fetched_catalog_sizes_facts_like_chat(
    monkeypatch, provider_type, model, window
):
    from core import chat_memory
    from models.inference import ChatCompletionRequest
    from routes import providers as provider_routes
    from storage import providers_db

    studio_db.upsert_app_settings({"learned_memory_enabled": True}, read_back = False)
    for index in range(30):
        chat_memory.update(None, f"fact_{index}", f"The user likes thing number {index}.", index)
    _chat_with("chat-1", [("u1", None, "user", "Hi", 10), ("a1", "u1", "assistant", "Hello", 20)])
    config = {"id": "conn-1", "is_enabled": 1, "display_name": "C", "provider_type": provider_type}
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)
    monkeypatch.setattr(provider_routes, "_model_catalog_cache", None)
    monkeypatch.setattr(provider_routes, "_read_model_catalog_file", lambda: None)

    def facts(payload):
        chat_memory.apply_to_request(payload, payload.context_window)
        system = payload.messages[0].content
        return system[system.index("<remembered_facts>") :]

    chat = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "thread_id": "chat-1",
            "context_overflow": "truncate_oldest",
            "compaction_threshold": min(2_000_000, int(window * 0.75)),
            "context_window": window,
        }
    )
    producer = FakeProducer(completion("Fine."))
    generate(
        monkeypatch, producer, make_task(threadId = "chat-1", model = f"external::conn-1::{model}")
    )

    assert producer.payload._scheduled_memory_limit == chat.compaction_threshold
    assert facts(producer.payload) == facts(chat)
    assert "fact_0:" in facts(chat) and "fact_29:" in facts(chat)


def test_the_backend_catalog_snapshot_matches_the_one_chat_bundles():
    from core.inference.model_catalog_snapshot import MODEL_CATALOG_CONTEXTS

    path = (
        Path(__file__).resolve().parents[2] / "frontend/src/features/chat/model-catalog-snapshot.ts"
    )
    bundled: dict = {}
    for line in path.read_text(encoding = "utf-8").splitlines():
        if line.startswith('  "') and line.endswith(": {"):
            namespace = bundled.setdefault(json.loads(line.strip()[:-3]), {})
        elif line.startswith('    "'):
            model_id, entry = line.strip().rstrip(",").split(": ", 1)
            namespace[json.loads(model_id)] = json.loads(entry).get("context")
    assert bundled and {k: list(v.items()) for k, v in MODEL_CATALOG_CONTEXTS.items()} == {
        k: list(v.items()) for k, v in bundled.items()
    }


@pytest.mark.usefixtures("projects_home")
def test_a_run_reads_the_memory_and_project_of_the_account_it_runs_for(monkeypatch):
    from core import agents_md

    def set_up(notes, instructions):
        agents_md.write_memory(notes)
        _project_with(instructions)
        return make_task(projectId = "proj-1")

    alice, bob = AccountContext("alice", "alice"), AccountContext("bob", "bob")
    alice_task = run_as(alice, set_up, "Alice's notes.", "Alice's project.")
    bob_task = run_as(bob, set_up, "Bob's notes.", "Bob's project.")
    alice_run, bob_run = FakeProducer(completion("A")), FakeProducer(completion("B"))

    run_as(alice, generate, monkeypatch, alice_run, alice_task)
    run_as(bob, generate, monkeypatch, bob_run, bob_task)

    alice_system = alice_run.payload.messages[0].content
    assert "Alice's notes." in alice_system and "Alice's project." in alice_system
    assert "Bob" not in alice_system
    bob_system = bob_run.payload.messages[0].content
    assert "Bob's notes." in bob_system and "Bob's project." in bob_system
    assert "Alice" not in bob_system


@pytest.mark.parametrize("primary", [None, "gemma-3"])
def test_a_run_names_the_one_model_kept_alongside_only_when_the_primary_is_empty(
    monkeypatch, primary
):
    from core.inference import model_slots

    gguf = SimpleNamespace(
        llama = SimpleNamespace(is_loaded = True, model_identifier = "qwen-kept"),
        orchestrator = SimpleNamespace(active_model_name = None),
    )
    monkeypatch.setattr(model_slots, "visible", lambda: [gguf])
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: primary)
    producer = FakeProducer(completion("Dawn light."))

    generate(monkeypatch, producer)

    if primary is None:
        assert producer.payload.model == "qwen-kept"
    else:
        assert "model" not in producer.payload.model_fields_set


def test_a_run_finds_a_kept_safetensors_model_and_skips_a_primary_hidden_from_its_account(
    monkeypatch,
):
    from core.inference import model_slots
    from hub.services.models import account_access

    mlx = SimpleNamespace(
        llama = SimpleNamespace(is_loaded = False, model_identifier = None),
        orchestrator = SimpleNamespace(active_model_name = "my/mlx-model"),
    )
    monkeypatch.setattr(model_slots, "visible", lambda: [mlx])
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "their/model")
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(account_access, "resident_hidden", lambda kind, ident: True)
    assert scheduler_module._sole_kept_model() == "my/mlx-model"

    monkeypatch.setattr(account_access, "resident_hidden", lambda kind, ident: False)
    assert scheduler_module._sole_kept_model() is None


def test_a_run_settles_its_request_where_the_slot_was_routed(monkeypatch):
    from core.inference import model_slots

    seen = []
    monkeypatch.setattr(
        llama_keepwarm,
        "end_in_process_request",
        lambda scope, answered: seen.append((model_slots.routed_slot.get(), answered)),
    )

    slot = SimpleNamespace(
        llama = SimpleNamespace(is_loaded = True, model_identifier = "kept/model", hf_variant = "Q4_K_M"),
        orchestrator = SimpleNamespace(active_model_name = None),
    )

    class Routed(FakeProducer):
        async def __call__(self, *args, **kwargs):
            model_slots.routed_slot.set(slot)
            return await super().__call__(*args, **kwargs)

    answer = generate(monkeypatch, Routed(completion("Done.")))
    assert seen == [(slot, True)]
    assert (answer.checkpoint, answer.gguf_variant) == ("kept/model", "Q4_K_M")


def test_a_named_kept_model_keeps_its_own_refusal(monkeypatch):
    monkeypatch.setattr(scheduler_module, "_sole_kept_model", lambda: "qwen-kept")
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    producer = FakeProducer(
        error = HTTPException(status_code = 400, detail = {"error": {"message": "Too long."}})
    )
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert (failure.value.code, failure.value.message) == (None, "Too long.")


def test_a_run_picks_its_kept_model_after_the_model_gate_lets_it_in(monkeypatch):
    from core.inference import model_slots

    def kept(name):
        return SimpleNamespace(
            llama = SimpleNamespace(is_loaded = True, model_identifier = name),
            orchestrator = SimpleNamespace(active_model_name = None),
        )

    slots = [kept("before-the-wait")]
    monkeypatch.setattr(model_slots, "visible", lambda: slots)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    real_start = llama_keepwarm.InferenceActivityReservation.start

    async def start(self, cancel_event = None):
        slots[:] = [kept("after-the-wait")]
        return await real_start(self, cancel_event)

    monkeypatch.setattr(llama_keepwarm.InferenceActivityReservation, "start", start)
    producer = FakeProducer(completion("Done."))
    generate(monkeypatch, producer)
    assert producer.payload.model == "after-the-wait"


def test_a_reply_marked_failed_does_not_claim_the_model(monkeypatch):
    claims = []
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: claims.append(1))
    scope = {
        llama_keepwarm._ADMITTED_SCOPE_KEY: True,
        llama_keepwarm._RESPONSE_FAILED_SCOPE_KEY: True,
    }
    llama_keepwarm.end_in_process_request(scope, answered = True)
    llama_keepwarm.end_in_process_request({llama_keepwarm._ADMITTED_SCOPE_KEY: True}, answered = True)
    assert claims == [1]


def test_a_run_skips_a_speech_primary_for_the_text_model_kept_alongside(monkeypatch):
    from core.inference import model_slots

    def slot(name, audio):
        return SimpleNamespace(
            llama = SimpleNamespace(is_loaded = True, model_identifier = name, _is_audio = audio),
            orchestrator = SimpleNamespace(active_model_name = None),
        )

    monkeypatch.setattr(
        model_slots, "visible", lambda: [slot("tts/voice", True), slot("text/model", False)]
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "speech/primary")
    speech = SimpleNamespace(is_loaded = True, _is_audio = True)
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: speech)
    assert scheduler_module._sole_kept_model() == "text/model"

    speech._is_audio = False
    assert scheduler_module._sole_kept_model() is None


def test_a_run_never_loads_a_model_and_a_vanished_kept_model_means_no_model(monkeypatch):
    request = scheduler_module._producer_request(None, "run-1", threading.Event(), "UTC")
    assert request.scope[inference_routes.LOADED_MODELS_ONLY_SCOPE_KEY] is True

    # Named the kept model, which was unloaded before the request reached it.
    names = iter(["kept/model", None])
    monkeypatch.setattr(scheduler_module, "_sole_kept_model", lambda: next(names))
    producer = FakeProducer(error = HTTPException(status_code = 400, detail = "No model loaded."))
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert failure.value.code == "no_model"


def test_a_run_skips_whisper_which_refuses_a_request_without_audio(monkeypatch):
    from core.inference import model_slots

    def orchestrator(name, info):
        return SimpleNamespace(active_model_name = name, models = {name: info})

    whisper = {"is_audio": True, "audio_type": "whisper"}
    text = SimpleNamespace(
        llama = SimpleNamespace(is_loaded = False), orchestrator = orchestrator("text/model", {})
    )
    kept_whisper = SimpleNamespace(
        llama = SimpleNamespace(is_loaded = False), orchestrator = orchestrator("asr/kept", whisper)
    )
    monkeypatch.setattr(model_slots, "visible", lambda: [text, kept_whisper])
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "asr/primary")
    monkeypatch.setattr(
        inference_routes, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    monkeypatch.setattr(
        inference_routes, "_peek_inference_backend", lambda: orchestrator("asr/primary", whisper)
    )
    assert scheduler_module._sole_kept_model() == "text/model"


def test_a_run_with_no_model_loaded_says_so(monkeypatch):
    producer = FakeProducer(error = HTTPException(status_code = 400, detail = "No model loaded."))
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert failure.value.code == "no_model"


def test_a_run_on_the_loaded_model_never_answers_with_translates_model(monkeypatch):
    producer = FakeProducer(completion("Bonjour."))
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "unsloth/Hy-MT2-1.8B-GGUF")
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert failure.value.code == "no_model"
    assert producer.payload is None


def test_translation_only_repos_match_the_frontend():
    import re

    source = (
        Path(__file__).resolve().parents[2] / "frontend/src/lib/translation-models.ts"
    ).read_text(encoding = "utf-8")
    block = re.search(r"TRANSLATION_ONLY_REPOS = \[(.*?)\]", source, re.S).group(1)
    assert {repo.lower() for repo in re.findall(r'"([^"]+)"', block)} == (
        scheduler_module._TRANSLATION_ONLY_REPOS
    )


def test_a_run_skips_translates_model_for_the_text_model_kept_alongside(monkeypatch):
    from core.inference import model_slots

    def slot(name):
        return SimpleNamespace(
            llama = SimpleNamespace(is_loaded = True, model_identifier = name),
            orchestrator = SimpleNamespace(active_model_name = None),
        )

    monkeypatch.setattr(
        model_slots, "visible", lambda: [slot("unsloth/Hy-MT2-7B-GGUF"), slot("text/model")]
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "unsloth/Hy-MT2-1.8B-GGUF")
    producer = FakeProducer(completion("Dawn light."))
    generate(monkeypatch, producer)
    assert producer.payload.model == "text/model"


def test_a_refusal_from_a_loaded_model_keeps_its_reason(monkeypatch):
    producer = FakeProducer(
        error = HTTPException(status_code = 400, detail = {"error": {"message": "Too long."}})
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "gemma-3")
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert (failure.value.code, failure.value.message) == (None, "Too long.")


def reasoning_flags(**reasoning):
    return {
        "supports_reasoning": True,
        "reasoning_style": "enable_thinking",
        "reasoning_effort_levels": [],
        "reasoning_always_on": False,
        **reasoning,
    }


def gguf(
    is_loaded = True,
    model_identifier = None,
    **reasoning,
):
    return SimpleNamespace(
        is_loaded = is_loaded, model_identifier = model_identifier, **reasoning_flags(**reasoning)
    )


class ReachedGeneration(Exception):
    pass


def reasoning_at_generation(
    monkeypatch,
    task,
    serving,
    state,
    primary = None,
    orchestrator = None,
):
    from core.inference import model_slots
    from core.inference.orchestrator import routed_slot

    slot = SimpleNamespace(llama = serving, orchestrator = orchestrator, last_used = 0.0)
    primary = (
        primary
        or {
            "primary": serving,
            "cold": gguf(is_loaded = False),
            "kept": gguf(reasoning_style = "enable_thinking_effort", reasoning_effort_levels = ["low"]),
        }[state]
    )
    monkeypatch.setattr(inference_routes, "_llama_cpp_backend", primary)
    monkeypatch.setattr(
        inference_routes,
        "_loaded_satisfies",
        lambda model: state == "primary" or routed_slot.get() is slot,
    )
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(model_slots, "visible", lambda: [slot] if state == "kept" else [])

    async def switch(*args, **kwargs):
        if state == "cold":
            monkeypatch.setattr(inference_routes, "_llama_cpp_backend", serving)
        elif state == "kept":
            routed_slot.set(slot)

    seen = {}
    normalize = inference_routes._normalize_chat_reasoning_controls

    def reached(payload):
        normalize(payload)
        seen["fields"] = (payload.enable_thinking, payload.reasoning_effort)
        seen["model"] = payload.model if "model" in payload.model_fields_set else None
        seen["provider_id"] = payload.provider_id
        raise ReachedGeneration

    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", switch)
    monkeypatch.setattr(inference_routes, "_normalize_chat_reasoning_controls", reached)
    monkeypatch.setattr(inference_routes, "_monitor_context_length", lambda: None)
    app = SimpleNamespace(state = SimpleNamespace())
    run = {"id": "run-1", "allowModelLoad": state == "cold"}
    with pytest.raises(ReachedGeneration):
        asyncio.run(generate_answer(app, task, run, threading.Event()))
    assert (seen["model"], seen["provider_id"]) == (task.get("model"), None)
    return seen["fields"]


@pytest.mark.parametrize("state", ["primary", "cold", "kept"])
@pytest.mark.parametrize(
    "levels, effort, expected",
    [
        (["high", "max"], "highest", (True, "max")),
        (["low", "medium", "high", "xhigh"], "highest", (True, "xhigh")),
        (["low", "medium", "high", "xhigh"], "lowest", (True, "low")),
        (["high", "max"], "off", (False, None)),
    ],
)
def test_thinking_effort_matches_the_model_serving_the_run(
    monkeypatch, state, levels, effort, expected
):
    serving = gguf(reasoning_style = "enable_thinking_effort", reasoning_effort_levels = levels)
    task = make_task(model = "unsloth/GLM-5.2-GGUF", reasoningEffort = effort)
    assert reasoning_at_generation(monkeypatch, task, serving, state) == expected


def safetensors_model(name, levels):
    template = (
        "{% if enable_thinking %}{% if reasoning_effort in " + repr(levels) + " %}deep{% endif %}"
        "{% endif %}{{ messages[0]['content'] }}"
    )
    return SimpleNamespace(
        active_model_name = name, models = {name: {"chat_template_info": {"template": template}}}
    )


@pytest.mark.parametrize("state", ["primary", "kept"])
@pytest.mark.parametrize(
    "effort, expected",
    [("highest", (True, "max")), ("lowest", (True, "low")), ("off", (False, None))],
)
def test_thinking_effort_matches_a_safetensors_model_serving_the_run(
    monkeypatch, state, effort, expected
):
    from core.inference import orchestrator as orchestrator_module

    serving = safetensors_model("unsloth/GLM-5.2", ["low", "high", "max"])
    beside = safetensors_model("unsloth/Other", ["medium", "high"])
    monkeypatch.setattr(
        orchestrator_module, "_inference_backend", serving if state == "primary" else beside
    )
    task = make_task(model = "unsloth/GLM-5.2", reasoningEffort = effort)
    # Kept beside a safetensors primary: no llama.cpp model is loaded.
    primary = gguf(is_loaded = False) if state == "kept" else None
    assert (
        reasoning_at_generation(
            monkeypatch, task, gguf(is_loaded = False), state, primary, orchestrator = serving
        )
        == expected
    )


@pytest.mark.parametrize("state", ["primary", "cold", "kept"])
@pytest.mark.parametrize(
    "levels, expected",
    [(["none", "low", "high"], (False, "none")), (["low", "high"], (True, "low"))],
)
def test_reasoning_off_reaches_a_reasoning_effort_model(monkeypatch, state, levels, expected):
    serving = gguf(reasoning_style = "reasoning_effort", reasoning_effort_levels = levels)
    task = make_task(model = "unsloth/Inkling-2-Mini-GGUF", reasoningEffort = "off")
    assert reasoning_at_generation(monkeypatch, task, serving, state) == expected


LEVELS_OVERRIDE = (
    "{% if enable_thinking %}{% if reasoning_effort in ['low', 'high', 'max'] %}deep{% endif %}"
    "{% endif %}{{ messages[0]['content'] }}"
)


@pytest.mark.parametrize(
    "override, web_search, expected",
    [
        ("{{ messages[0]['content'] }}", True, (True, None)),
        ("{{ messages[0]['content'] }}", False, (None, None)),
        (LEVELS_OVERRIDE, True, (True, None)),
        (LEVELS_OVERRIDE, False, (True, "max")),
    ],
)
def test_a_tool_run_resolves_for_the_template_its_turns_render(
    monkeypatch, override, web_search, expected
):
    from core.inference import orchestrator as orchestrator_module

    shipped = (
        "{%- if tools %}<tools>{{ tools | tojson }}</tools> Reply as <tool_call>"
        "<function=name><parameter=key>value</parameter></function></tool_call>{%- endif %}"
        "{%- if enable_thinking is defined and enable_thinking %}<think>{%- endif %}"
    )
    # An override without tool markup: tool turns render the shipped template instead.
    serving = SimpleNamespace(
        active_model_name = "unsloth/Qwen3.5-0.8B",
        models = {
            "unsloth/Qwen3.5-0.8B": {
                "chat_template_override_requested": override,
                "chat_template_info": {"template": shipped},
            }
        },
    )
    monkeypatch.setattr(orchestrator_module, "_inference_backend", serving)
    task = make_task(
        model = "unsloth/Qwen3.5-0.8B",
        reasoningEffort = "highest",
        tools = ["web_search"] if web_search else [],
    )
    assert reasoning_at_generation(monkeypatch, task, gguf(is_loaded = False), "primary") == expected


def test_reasoning_off_turns_thinking_off_on_a_local_model(monkeypatch):
    serving = gguf()
    assert reasoning_at_generation(
        monkeypatch, make_task(reasoningEffort = "off"), serving, "primary"
    ) == (False, None)


@pytest.mark.parametrize(
    "reasoning, effort, expected",
    [
        (
            {
                "reasoning_style": "reasoning_effort",
                "reasoning_effort_levels": ["minimal", "low", "medium", "high", "xhigh"],
            },
            "highest",
            {"reasoning_effort": "xhigh"},
        ),
        (
            {
                "reasoning_style": "reasoning_effort",
                "reasoning_effort_levels": ["minimal", "low", "medium", "high", "xhigh"],
            },
            "lowest",
            {"reasoning_effort": "minimal"},
        ),
        ({"reasoning_style": "reasoning_effort"}, "lowest", {"reasoning_effort": "low"}),
        ({"reasoning_style": "reasoning_effort"}, "off", {"reasoning_effort": "low"}),
        (
            {
                "reasoning_style": "reasoning_effort",
                "reasoning_effort_levels": ["low", "medium", "high", "xhigh"],
            },
            "off",
            {"reasoning_effort": "low"},
        ),
        (
            {"reasoning_style": "reasoning_effort", "reasoning_effort_levels": ["none", "high"]},
            "off",
            {"reasoning_effort": "none"},
        ),
        (
            {"reasoning_style": "reasoning_effort", "reasoning_effort_levels": ["none", "high"]},
            "lowest",
            {"reasoning_effort": "high"},
        ),
        ({}, "lowest", {"enable_thinking": True}),
        ({}, "off", {"enable_thinking": False}),
        ({"reasoning_always_on": True}, "off", {}),
        (
            {
                "reasoning_style": "enable_thinking_effort",
                "reasoning_effort_levels": ["low", "high", "max"],
            },
            "highest",
            {"enable_thinking": True, "reasoning_effort": "max"},
        ),
        ({"supports_reasoning": False}, "highest", {}),
        (
            {
                "reasoning_style": "reasoning_effort",
                "reasoning_effort_levels": ["low", "medium", "high"],
            },
            "xhigh",
            {"reasoning_effort": "high"},
        ),
        ({}, "max", {"enable_thinking": True}),
    ],
)
def test_thinking_effort_resolves_to_the_loaded_model(reasoning, effort, expected):
    assert (
        scheduler_module._reasoning_fields(effort, False, reasoning_flags(**reasoning)) == expected
    )


def test_thinking_effort_for_a_model_not_yet_loaded_or_a_connection():
    assert scheduler_module._reasoning_fields("highest", False) == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    assert scheduler_module._reasoning_fields("off", True, reasoning_flags()) == {
        "reasoning_effort": "none"
    }
    assert scheduler_module._reasoning_fields(None, False, reasoning_flags()) == {}


def test_a_connection_task_names_its_level_and_a_local_one_resolves_it():
    assert scheduler_module._reasoning_fields("xhigh", True) == {"reasoning_effort": "xhigh"}
    assert scheduler_module._reasoning_fields(
        "medium", False, reasoning_flags(reasoning_style = "reasoning_effort")
    ) == {"reasoning_effort": "medium"}


@pytest.mark.parametrize(
    "enabled, effort, level",
    [
        (True, "lowest", "medium"),
        (True, "highest", "max"),
        (True, "off", "none"),
        (False, "highest", "high"),
    ],
)
def test_a_connection_task_uses_the_levels_set_on_the_connection(
    monkeypatch, enabled, effort, level
):
    from storage import providers_db

    own = {"max": "m", "medium": "n", "xhigh": "o"}
    config = {
        "id": "conn-1",
        "is_enabled": 1,
        "display_name": "C",
        "provider_type": "custom",
        "reasoning_config": {"enabled": enabled, "style": "reasoning", "effort_levels": own},
    }
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)
    producer = FakeProducer(completion("Fine."))
    generate(monkeypatch, producer, make_task(model = "external::conn-1::m", reasoningEffort = effort))
    assert producer.payload.reasoning_effort == level


def test_a_chosen_model_that_is_not_loaded_fails_rather_than_switching(monkeypatch):
    from utils import openai_auto_switch_settings

    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
    )
    producer = FakeProducer(completion("Dawn light."))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer, make_task(model = "unsloth/Qwen3-1.7B-GGUF"))
    assert failure.value.code == "model_not_loaded"
    assert producer.payload is None

    monkeypatch.setattr(openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: True)
    db.delete_task("task-1")
    producer = LoadsItsModel(monkeypatch, completion("Dawn light."))
    generate(monkeypatch, producer, make_task(model = "unsloth/Qwen3-1.7B-GGUF"))
    assert producer.payload.model == "unsloth/Qwen3-1.7B-GGUF"


def test_a_chosen_model_that_idle_unload_freed_still_answers(monkeypatch):
    from utils import openai_auto_switch_settings

    model = "unsloth/Qwen3-1.7B-GGUF"
    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    monkeypatch.setattr(llama_keepwarm, "_last_unloaded_model", ("/cache/snap/q", "Q4_K_M", model))
    for name, value in (
        ("get_openai_auto_switch_enabled", False),
        ("idle_unload_is_configured", True),
    ):
        monkeypatch.setattr(openai_auto_switch_settings, name, lambda value = value: value)
    producer = FakeProducer(completion("Dawn light."))
    generate(monkeypatch, producer, make_task(model = model))
    assert producer.payload.model == model
    assert not inference_routes._model_switch_allowed_for_request(producer.request)


def test_a_task_allowed_to_load_its_model_lets_only_its_own_request_switch(monkeypatch):
    from utils import openai_auto_switch_settings

    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
    )
    producer = LoadsItsModel(monkeypatch, completion("Dawn light."))
    generate(
        monkeypatch,
        producer,
        make_task(model = "unsloth/Qwen3-1.7B-GGUF", allowModelLoad = True),
    )
    assert producer.payload.model == "unsloth/Qwen3-1.7B-GGUF"
    assert inference_routes._model_switch_allowed_for_request(producer.request)


def test_a_one_time_yes_lets_that_run_alone_load_the_model(monkeypatch):
    from utils import openai_auto_switch_settings

    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
    )
    monkeypatch.setattr(
        inference_routes,
        "produce_openai_chat_completions",
        LoadsItsModel(monkeypatch, completion("Ok.")),
    )
    task = make_task(model = "unsloth/Qwen3-1.7B-GGUF")
    app = SimpleNamespace(state = SimpleNamespace())
    granted = {"id": "run-1", "allowModelLoad": True}
    asyncio.run(generate_answer(app, task, granted, threading.Event()))
    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    with pytest.raises(RunFailed) as failure:
        asyncio.run(generate_answer(app, task, {"id": "run-2"}, threading.Event()))
    assert failure.value.code == "model_not_loaded"


def test_a_permitted_load_that_still_finds_no_model_says_the_load_failed(monkeypatch):
    from utils import openai_auto_switch_settings

    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
    )
    producer = FakeProducer(error = HTTPException(status_code = 400, detail = "No model loaded."))
    with pytest.raises(RunFailed) as failure:
        generate(
            monkeypatch,
            producer,
            make_task(model = "unsloth/Qwen3-1.7B-GGUF", allowModelLoad = True),
        )
    assert failure.value.code == "model_load_failed"


class SwapWorld:
    """The model slot around one run: what is loaded, and what restoring did to it."""

    EARLIER = ("/models/gemma.gguf", "Q4_K_M", "unsloth/gemma-3-GGUF")
    TASK_MODEL = "unsloth/Qwen3-1.7B-GGUF"

    def __init__(
        self,
        monkeypatch,
        *,
        idle = True,
        earlier = EARLIER,
    ):
        from core.inference import llama_keepwarm
        from utils import openai_auto_switch_settings

        self.loaded = earlier
        self.unloaded, self.stashed, self.reloads, self.launches = [], [], [], []
        self.launch = None
        self.idle = idle
        monkeypatch.setattr(llama_keepwarm, "idle_for", lambda seconds: self.idle)
        monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: self.loaded)
        monkeypatch.setattr(llama_keepwarm, "launch_to_replay", lambda: self.launch)

        def stash(identity, launch = None):
            self.stashed.append(identity)
            self.launches.append(launch)

        monkeypatch.setattr(llama_keepwarm, "stash_for_reload", stash)
        monkeypatch.setattr(
            inference_routes,
            "_loaded_satisfies",
            lambda model: self.loaded is not None and self.loaded[2] == model,
        )
        monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
        monkeypatch.setattr(inference_routes, "_resident_npu_model", lambda: None)
        self.training = False
        monkeypatch.setattr(inference_routes, "_training_is_active", lambda: self.training)
        monkeypatch.setattr(
            inference_routes,
            "get_inference_backend",
            lambda: SimpleNamespace(active_model_name = None),
        )
        monkeypatch.setattr(
            openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
        )

        async def unload(request, subject):
            self.unloaded.append(request.model_path)
            self.loaded = None

        async def reload(model, request, subject, **kwargs):
            self.reloads.append(
                (model, inference_routes._model_switch_allowed_for_request(request))
            )
            self.loaded = self.stashed[-1]

        monkeypatch.setattr(inference_routes, "_unload_model_impl", unload)
        monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", reload)

    def producer(self):
        world = self

        class LoadsTheTaskModel(FakeProducer):
            async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
                world.loaded = ("/models/qwen.gguf", "Q4_K_M", world.TASK_MODEL)
                return await super().__call__(
                    payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
                )

        return LoadsTheTaskModel(completion("Dawn light."))

    def run(
        self,
        monkeypatch,
        run,
        producer = None,
    ):
        producer = producer or self.producer()
        monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
        task = make_task(model = self.TASK_MODEL, allowModelLoad = True)
        app = SimpleNamespace(state = SimpleNamespace())
        asyncio.run(generate_answer(app, task, run, threading.Event()))
        return producer


def test_a_scheduled_run_leaves_the_model_alone_while_studio_is_in_use(monkeypatch):
    world = SwapWorld(monkeypatch, idle = False)
    producer = world.producer()
    with pytest.raises(RunFailed) as failure:
        world.run(monkeypatch, {"id": "run-1", "source": "schedule"}, producer)
    assert failure.value.code == "model_busy"
    assert producer.payload is None
    assert world.loaded == SwapWorld.EARLIER


def test_a_scheduled_run_while_away_switches_back_to_the_earlier_model(monkeypatch):
    world = SwapWorld(monkeypatch)
    world.run(monkeypatch, {"id": "run-1", "source": "schedule"})
    assert world.unloaded == ["/models/qwen.gguf"]
    assert world.stashed == [SwapWorld.EARLIER]
    assert world.reloads == [(inference_routes._RELOAD_ONLY_MODEL, True)]
    assert world.loaded == SwapWorld.EARLIER


def test_a_scheduled_run_restores_the_earlier_model_with_its_launch_settings(monkeypatch):
    world = SwapWorld(monkeypatch)
    world.launch = {"kwargs": {"max_seq_length": 8192, "cache_type_kv": "q8_0"}}
    world.run(monkeypatch, {"id": "run-1", "source": "schedule"})
    assert world.stashed == [SwapWorld.EARLIER]
    assert world.launches == [world.launch]


def test_a_scheduled_run_stays_off_a_model_the_user_loaded_while_it_waited(monkeypatch):
    # The user's load holds the lifecycle gate, so admission waits it out; the load landing stamps attendance.
    world = SwapWorld(monkeypatch)
    stamp = [1.0]
    monkeypatch.setattr(llama_keepwarm, "attended_stamp", lambda: stamp[0])
    users_model = ("/models/llama.gguf", "Q4_K_M", "unsloth/Llama-3.2-1B-GGUF")
    start = llama_keepwarm.InferenceActivityReservation.start

    async def wait_out_the_users_load(self, cancel_event = None):
        world.loaded, world.idle = users_model, False
        stamp[0] = 2.0
        await start(self, cancel_event)

    monkeypatch.setattr(
        llama_keepwarm.InferenceActivityReservation, "start", wait_out_the_users_load
    )
    producer = world.producer()
    with pytest.raises(RunFailed) as failure:
        world.run(monkeypatch, {"id": "run-1", "source": "schedule"}, producer)
    assert failure.value.code == "model_busy"
    assert producer.payload is None
    assert world.loaded == users_model
    assert world.unloaded == [] and world.reloads == []


def test_a_scheduled_switch_rechecks_under_its_gate_for_a_user_request(monkeypatch):
    # A chat that starts after admission is caught where the switch would replace the model.
    world = SwapWorld(monkeypatch)
    others = [0]
    monkeypatch.setattr(llama_keepwarm, "other_inference_request_count", lambda *a, **k: others[0])

    class SwitchesAfterAUserRequestStarts(FakeProducer):
        async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
            self.payload = payload
            others[0] = 1
            inference_routes._check_switch_precondition(request)
            world.loaded = ("/models/qwen.gguf", "Q4_K_M", world.TASK_MODEL)
            return completion("Dawn light.")

    with pytest.raises(RunFailed) as failure:
        world.run(
            monkeypatch,
            {"id": "run-1", "source": "schedule"},
            SwitchesAfterAUserRequestStarts(),
        )
    assert failure.value.code == "model_busy"
    assert world.loaded == SwapWorld.EARLIER


def test_a_run_the_user_started_is_not_held_to_the_away_check(monkeypatch):
    world = SwapWorld(monkeypatch, idle = False)
    seen = []

    class Switches(FakeProducer):
        async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
            seen.append(request.scope.get(inference_routes._SWITCH_PRECONDITION_SCOPE_KEY))
            inference_routes._check_switch_precondition(request)
            world.loaded = ("/models/qwen.gguf", "Q4_K_M", world.TASK_MODEL)
            return await super().__call__(
                payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
            )

    world.run(
        monkeypatch,
        {"id": "run-1", "source": "manual"},
        Switches(completion("Dawn light.")),
    )
    assert seen == [None]


def test_switching_back_unloads_only_a_task_model_loaded_beside_the_primary(monkeypatch):
    from core.inference.orchestrator import routed_slot

    world = SwapWorld(monkeypatch)
    kept = []
    monkeypatch.setattr(
        scheduler_module,
        "_model_is_loaded",
        lambda model: model in kept or (world.loaded is not None and world.loaded[2] == model),
    )

    class LoadsBeside(FakeProducer):
        async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
            kept.append(SwapWorld.TASK_MODEL)
            return await super().__call__(
                payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
            )

    async def unload(request, subject):
        # The real unload routes to the kept slot by setting this context variable.
        routed_slot.set(object())
        world.unloaded.append(request.model_path)
        kept.remove(request.model_path)

    monkeypatch.setattr(inference_routes, "_unload_model_impl", unload)
    holder = scheduler_module.SwapHolder()
    task = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    monkeypatch.setattr(
        inference_routes, "produce_openai_chat_completions", LoadsBeside(completion("Ok."))
    )

    async def run_then_restore():
        app = SimpleNamespace(state = SimpleNamespace())
        await generate_answer(
            app, task, {"id": "run-1", "source": "schedule"}, threading.Event(), holder
        )
        await scheduler_module._restore_after_swap(holder.pending, app)
        # Later runs in the scheduler's task must see the primary, not the dropped slot.
        return routed_slot.get()

    assert asyncio.run(run_then_restore()) is None
    assert world.unloaded == [SwapWorld.TASK_MODEL] and kept == []
    assert world.loaded == SwapWorld.EARLIER and world.reloads == []


def test_a_run_that_found_nothing_loaded_leaves_nothing_loaded(monkeypatch):
    world = SwapWorld(monkeypatch, earlier = None)
    world.run(monkeypatch, {"id": "run-1", "source": "schedule"})
    assert world.unloaded == ["/models/qwen.gguf"]
    assert world.reloads == [] and world.loaded is None


def test_a_run_now_swaps_even_while_studio_is_in_use_and_still_switches_back(monkeypatch):
    world = SwapWorld(monkeypatch, idle = False)
    world.run(monkeypatch, {"id": "run-1", "source": "manual"})
    assert world.loaded[2] == SwapWorld.TASK_MODEL and world.unloaded == []
    db.delete_task("task-1")
    world = SwapWorld(monkeypatch, idle = True)
    world.run(monkeypatch, {"id": "run-2", "source": "manual"})
    assert world.loaded == SwapWorld.EARLIER


def test_restoring_leaves_alone_a_model_the_user_loaded_meanwhile(monkeypatch):
    from core.inference import llama_keepwarm

    world = SwapWorld(monkeypatch)
    picked = ("/models/llama.gguf", "Q8_0", "unsloth/Llama-3.2-3B-GGUF")
    ended = llama_keepwarm.end_in_process_request

    def user_picks_another(scope, answered):
        ended(scope, answered)
        world.loaded = picked

    monkeypatch.setattr(llama_keepwarm, "end_in_process_request", user_picks_another)
    world.run(monkeypatch, {"id": "run-1", "source": "schedule"})
    assert world.unloaded == [] and world.reloads == [] and world.loaded == picked


def test_a_header_cannot_turn_on_the_switch_opt_in():
    from starlette.requests import Request

    request = Request(
        {"type": "http", "headers": [(b"unsloth.allow_model_switch", b"1")], "path": "/"}
    )
    assert not inference_routes._model_switch_allowed_for_request(request)
    inference_routes.allow_model_switch_for_request(request.scope)
    assert inference_routes._model_switch_allowed_for_request(request)


def test_a_scheduled_run_leaves_the_model_alone_while_training(monkeypatch):
    world = SwapWorld(monkeypatch)
    world.training = True
    producer = world.producer()
    with pytest.raises(RunFailed) as failure:
        world.run(monkeypatch, {"id": "run-1", "source": "schedule"}, producer)
    assert failure.value.code == "model_busy"
    assert producer.payload is None and world.loaded == SwapWorld.EARLIER


def test_a_scheduled_run_leaves_alone_another_accounts_model(monkeypatch):
    from hub.services.models import account_access

    world = SwapWorld(monkeypatch)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "gemma")
    monkeypatch.setattr(account_access, "resident_hidden", lambda modality, reference: True)
    with pytest.raises(RunFailed) as failure:
        world.run(monkeypatch, {"id": "run-1", "source": "schedule"})
    assert failure.value.code == "model_busy"
    assert world.loaded == SwapWorld.EARLIER


def keepwarm_module():
    from core.inference import llama_keepwarm
    return llama_keepwarm


def run_held(world, monkeypatch, task, run, holder):
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", world.producer())
    app = SimpleNamespace(state = SimpleNamespace())
    return asyncio.run(generate_answer(app, task, run, threading.Event(), holder))


def test_back_to_back_runs_on_one_model_load_it_once_and_switch_back_once(monkeypatch):
    world = SwapWorld(monkeypatch)
    holder = scheduler_module.SwapHolder()
    first = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    second = make_task(id = "task-2", model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    run_held(world, monkeypatch, first, {"id": "run-1", "source": "schedule"}, holder)
    assert world.loaded[2] == SwapWorld.TASK_MODEL and world.reloads == []
    run_held(world, monkeypatch, second, {"id": "run-2", "source": "schedule"}, holder)
    assert world.unloaded == [] and holder.pending.previous == SwapWorld.EARLIER
    asyncio.run(scheduler_module._restore_after_swap(holder.pending, None))
    assert world.unloaded == ["/models/qwen.gguf"]
    assert world.reloads == [(inference_routes._RELOAD_ONLY_MODEL, True)]
    assert world.loaded == SwapWorld.EARLIER


def test_a_failed_load_keeps_the_carried_swap_to_put_back(monkeypatch):
    world = SwapWorld(monkeypatch)
    holder = scheduler_module.SwapHolder()
    first = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    run_held(world, monkeypatch, first, {"id": "run-1", "source": "schedule"}, holder)
    carried = holder.pending
    other = make_task(id = "task-2", model = "unsloth/gemma-3-1b-it-GGUF", allowModelLoad = True)
    monkeypatch.setattr(
        inference_routes, "produce_openai_chat_completions", FakeProducer(completion("Ok."))
    )
    with pytest.raises(RunFailed) as failure:
        asyncio.run(
            generate_answer(
                SimpleNamespace(state = SimpleNamespace()),
                other,
                {"id": "run-2", "source": "schedule"},
                threading.Event(),
                holder,
            )
        )
    assert failure.value.code == "model_load_failed"
    assert holder.pending is carried and carried.previous == SwapWorld.EARLIER


def test_a_task_refused_at_the_token_limit_does_not_blame_its_model(monkeypatch):
    from core.inference.usage_cap import Meter, Plan, Standing, TokenLimitReached

    SwapWorld(monkeypatch)
    starts_at, resets_at = Plan().window(time.time())
    standing = Standing(Plan(), starts_at, resets_at, (), "available", False)

    async def refused(*_args, **_kwargs):
        raise TokenLimitReached(standing, Meter("all", 5, 5))

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", refused)
    task = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    app = SimpleNamespace(state = SimpleNamespace())
    with pytest.raises(RunFailed) as failure:
        asyncio.run(
            generate_answer(app, task, {"id": "run-1", "source": "schedule"}, threading.Event())
        )
    assert failure.value.code is None and "Token limit reached" in failure.value.message


def test_a_run_on_the_loaded_model_gets_the_users_model_back_first(monkeypatch):
    world = SwapWorld(monkeypatch)
    holder = scheduler_module.SwapHolder()
    pinned = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    run_held(world, monkeypatch, pinned, {"id": "run-1", "source": "schedule"}, holder)
    unpinned = make_task(id = "task-2")
    producer = FakeProducer(completion("Ok."))
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    app = SimpleNamespace(state = SimpleNamespace())
    run = {"id": "run-2", "source": "schedule"}
    asyncio.run(generate_answer(app, unpinned, run, threading.Event(), holder))
    assert world.loaded == SwapWorld.EARLIER and holder.pending is None
    assert "model" not in producer.payload.model_fields_set


def test_the_scheduler_switches_back_after_a_timed_out_run_but_not_at_shutdown(monkeypatch):
    world = SwapWorld(monkeypatch)
    world.loaded = ("/models/qwen.gguf", "Q4_K_M", SwapWorld.TASK_MODEL)
    swap = scheduler_module._Swap(
        SwapWorld.EARLIER,
        model = SwapWorld.TASK_MODEL,
        subject = "unsloth",
        task_id = "task-1",
        attended = keepwarm_module().attended_stamp(),
    )
    scheduler = new_scheduler()
    scheduler._swap.pending = swap
    scheduler._stopping = True
    asyncio.run(scheduler._restore_swap())
    assert world.loaded[2] == SwapWorld.TASK_MODEL and scheduler._swap.pending is None
    scheduler._stopping = False
    scheduler._swap.pending = swap
    asyncio.run(scheduler._restore_swap())
    assert world.loaded == SwapWorld.EARLIER


def test_switching_back_leaves_a_model_someone_used_since_the_swap(monkeypatch):
    keepwarm = keepwarm_module()
    world = SwapWorld(monkeypatch)
    holder = scheduler_module.SwapHolder()
    task = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    run_held(world, monkeypatch, task, {"id": "run-1", "source": "schedule"}, holder)
    keepwarm._note_start()
    keepwarm._note_end()
    asyncio.run(scheduler_module._restore_after_swap(holder.pending, None))
    assert world.loaded[2] == SwapWorld.TASK_MODEL and world.reloads == []


def test_studios_own_runs_do_not_count_as_someone_using_it(monkeypatch):
    import time

    keepwarm = keepwarm_module()
    monkeypatch.setattr(keepwarm, "_last_attended", time.monotonic() - 3600)
    assert keepwarm.idle_for(300)
    with keepwarm.unattended_activity():
        keepwarm._note_start()
        keepwarm._note_end()
        keepwarm._note_activity()
    assert keepwarm.idle_for(300)
    assert time.monotonic() - keepwarm._last_active < 60
    keepwarm._note_start()
    assert not keepwarm.idle_for(0)
    keepwarm._note_end()
    assert not keepwarm.idle_for(300)


def _freshly_started_keepwarm():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_fresh_llama_keepwarm", llama_keepwarm.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    return fresh


def test_a_freshly_started_studio_is_away_only_after_idle_time_of_its_own():
    away = scheduler_module._AWAY_SECONDS
    fresh = _freshly_started_keepwarm()
    assert not fresh.idle_for(away)
    fresh._last_attended -= away
    assert fresh.idle_for(away)
    with fresh.unattended_activity():
        fresh._note_activity()
    assert fresh.idle_for(away)
    fresh._note_pending()
    assert not fresh.idle_for(away)
    fresh._note_start()
    assert not fresh.idle_for(away)
    fresh._note_end()
    assert not fresh.idle_for(away)


class JustStarted:
    def __init__(self, monkeypatch):
        import time

        self.now = time.monotonic()
        self.on_wait = lambda: None
        self.scheduler = new_scheduler()
        monkeypatch.setattr(llama_keepwarm, "STARTED_AT", self.now)
        monkeypatch.setattr(llama_keepwarm, "_last_attended", self.now)
        monkeypatch.setattr(llama_keepwarm.time, "monotonic", lambda: self.now)
        self.waited = 0.0
        monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
        monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)

        async def sleep(seconds):
            self.now += seconds
            self.waited += seconds
            self.on_wait()

        monkeypatch.setattr(
            scheduler_module, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": sleep})
        )

    def wait(self, model = SwapWorld.TASK_MODEL):
        task = {"model": model, "allowModelLoad": True}
        asyncio.run(self.scheduler._wait_out_start(task, threading.Event()))
        return self.waited


def test_an_overdue_task_does_not_load_its_model_right_after_login(monkeypatch):
    studio = JustStarted(monkeypatch)
    assert studio.wait() >= scheduler_module._AWAY_SECONDS
    assert llama_keepwarm.idle_for(scheduler_module._AWAY_SECONDS)


def test_the_wait_after_login_ends_when_someone_uses_studio(monkeypatch):
    studio = JustStarted(monkeypatch)
    studio.on_wait = llama_keepwarm.note_model_loaded
    assert studio.wait() == scheduler_module._YIELD_POLL_SECONDS
    assert not llama_keepwarm.idle_for(scheduler_module._AWAY_SECONDS)


def test_a_task_that_loads_nothing_runs_right_after_login(monkeypatch):
    studio = JustStarted(monkeypatch)
    assert studio.wait(model = None) == 0
    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: True)
    assert studio.wait() == 0


def test_a_claim_is_on_the_disk_before_its_run_starts(monkeypatch):
    make_task()
    connect, used, levels = db.get_connection, [], []

    def connection():
        used.append(connect())
        return used[-1]

    def following(task, now):
        levels.append(used[-1].execute("PRAGMA synchronous").fetchone()[0])
        return next_run_for(task, now)

    monkeypatch.setattr(db, "get_connection", connection)
    assert db.claim_next(ms("2026-10-14T09:05:00+00:00"), "worker", following)
    assert levels == [2]


def test_a_run_cut_off_by_a_power_loss_is_marked_and_not_repeated():
    make_task()
    now = ms("2026-10-14T09:05:00+00:00")
    task, run = db.claim_next(now, "before", next_run_for)
    later = now + scheduler_module._STALE_RUN_MS + 1
    claimed, due = db.poll(later, later - scheduler_module._STALE_RUN_MS, "after", next_run_for)
    assert claimed is None and due == task["nextRunAt"] > later
    (row,) = db.list_runs(task["id"])
    assert (row["id"], row["status"], row["errorCode"]) == (run["id"], "failed", "interrupted")


def test_a_task_leaves_the_model_alone_that_ran_when_the_pc_went_down(monkeypatch):
    from core.inference import pc_restart_guard

    entry = {
        "model": SwapWorld.TASK_MODEL,
        "variant": None,
        "context": 262144,
        "saved": 262144,
        "at": 0.0,
    }
    monkeypatch.setattr(pc_restart_guard, "_left_over", [entry])
    monkeypatch.setattr(pc_restart_guard, "_went_down_hard", lambda since: True)
    world = SwapWorld(monkeypatch)
    producer = world.producer()
    with pytest.raises(RunFailed) as failure:
        world.run(monkeypatch, {"id": "run-1", "source": "schedule"}, producer)
    assert "does not load it by itself" in failure.value.message
    assert producer.payload is None and world.loaded == SwapWorld.EARLIER


def test_a_model_loaded_right_after_start_counts_as_in_use(monkeypatch):
    now = llama_keepwarm.time.monotonic()
    monkeypatch.setattr(llama_keepwarm.time, "monotonic", lambda: now)
    fresh = _freshly_started_keepwarm()
    stamp = fresh.attended_stamp()
    fresh.note_model_loaded()
    assert fresh.attended_stamp() != stamp
    assert not fresh.idle_for(scheduler_module._AWAY_SECONDS)


def test_the_idle_loop_noticing_a_swap_does_not_count_as_someone_using_studio(monkeypatch):
    import inspect
    import time

    keepwarm = keepwarm_module()
    monkeypatch.setattr(keepwarm, "_last_attended", time.monotonic() - 3600)
    # The loop runs in its own long-lived context, outside the run's unattended_activity().
    keepwarm._note_activity(attended = False)
    assert keepwarm.idle_for(300)
    assert "_note_activity(attended = False)" in inspect.getsource(keepwarm.idle_unload_loop)


def test_a_run_answered_by_another_model_than_its_own_fails(monkeypatch):
    from utils import openai_auto_switch_settings

    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    monkeypatch.setattr(inference_routes, "_loaded_identity_satisfies", lambda model: False)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
    )
    with pytest.raises(RunFailed) as failure:
        generate(
            monkeypatch,
            FakeProducer(completion("From gemma.")),
            make_task(model = "unsloth/Qwen3-1.7B-GGUF", allowModelLoad = True),
        )
    assert failure.value.code == "model_load_failed"


def test_a_run_never_starts_a_download(monkeypatch):
    from starlette.requests import Request

    from core.inference import openai_auto_download
    from utils import openai_auto_switch_settings

    producer = FakeProducer(completion("Ok."))
    generate(monkeypatch, producer)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_download_enabled", lambda: True
    )
    monkeypatch.setattr(openai_auto_download, "is_downloadable_ref", lambda model: True)
    monkeypatch.setattr(inference_routes, "_loaded_satisfies", lambda model: False)
    started = []

    async def download(*args, **kwargs):
        started.append(args)

    monkeypatch.setattr(openai_auto_download, "maybe_auto_download", download)
    model = "unsloth/Qwen3-1.7B-GGUF"
    asyncio.run(inference_routes._maybe_auto_download_model(model, producer.request))
    assert started == []
    plain = Request({"type": "http", "headers": [], "path": "/"})
    asyncio.run(inference_routes._maybe_auto_download_model(model, plain))
    assert len(started) == 1


def test_a_scheduled_run_waits_for_a_reply_being_generated(monkeypatch):
    keepwarm = keepwarm_module()
    busy = iter([True, True, False])
    monkeypatch.setattr(keepwarm, "inference_in_flight", lambda: next(busy))
    monkeypatch.setattr(scheduler_module, "_YIELD_POLL_SECONDS", 0.0)
    scheduler = new_scheduler()
    asyncio.run(scheduler._yield_to_inference(threading.Event()))
    assert next(busy, "done") == "done"
    monkeypatch.setattr(keepwarm, "inference_in_flight", lambda: True)
    monkeypatch.setattr(scheduler_module, "_YIELD_SECONDS", 0.0)
    asyncio.run(scheduler._yield_to_inference(threading.Event()))


def test_only_a_signed_in_user_changes_tasks(client):
    task = create(client).json()
    client.app.dependency_overrides[authenticated_via_api_key] = lambda: True
    new_task = {
        "title": "x",
        "prompt": "y",
        "schedule": {"kind": "daily", "time": "09:00"},
        "timezone": "UTC",
    }
    for method, path, body in (
        ("post", "", new_task),
        ("patch", f"/{task['id']}", {"allowModelLoad": True}),
        ("post", f"/{task['id']}/run", {"loadModel": True}),
        ("delete", f"/{task['id']}", None),
    ):
        kwargs = {} if body is None else {"json": body}
        response = getattr(client, method)(f"/api/scheduled-tasks{path}", **kwargs)
        assert response.status_code == 403, (method, path)
    listed = client.get("/api/scheduled-tasks").json()["tasks"]
    assert [entry["allowModelLoad"] for entry in listed] == [False]
    assert client.get("/api/scheduled-tasks/runs?since=0").status_code == 200


def test_a_missing_or_disabled_connection_fails_with_its_own_reason(monkeypatch):
    from storage import providers_db
    task = make_task(model = "external::conn-1::gpt-5-mini")
    for config in (None, {"id": "conn-1", "is_enabled": 0}):
        monkeypatch.setattr(providers_db, "get_provider", lambda provider_id, config = config: config)
        producer = FakeProducer(completion("unused"))
        with pytest.raises(RunFailed) as failure:
            generate(monkeypatch, producer, task)
        assert failure.value.code == "connection_unavailable"
        assert producer.payload is None


def test_a_connection_run_streams_and_records_which_connection_answered(monkeypatch):
    import json as jsonlib

    from fastapi.responses import StreamingResponse
    from storage import providers_db

    config = {"id": "conn-1", "is_enabled": 1, "display_name": "OpenAI", "provider_type": "openai"}
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)

    async def chunks():
        for delta in ({"content": "Dawn "}, {"content": "light."}):
            chunk = {"id": "c1", "model": "gpt-5-mini", "choices": [{"index": 0, "delta": delta}]}
            yield f"data: {jsonlib.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    producer = FakeProducer(StreamingResponse(chunks(), media_type = "text/event-stream"))
    answer = generate(
        monkeypatch,
        producer,
        make_task(model = "external::conn-1::gpt-5-mini", reasoningEffort = "off"),
    )
    payload = producer.payload
    assert (payload.provider_id, payload.external_model, payload.stream) == (
        "conn-1",
        "gpt-5-mini",
        True,
    )
    assert payload.reasoning_effort == "none" and payload.enable_thinking is None
    assert answer.content == "Dawn light."
    assert answer.provider == config


def test_a_new_chat_per_run_can_go_to_a_project_and_be_archived():
    make_project()
    task, run = claim_manual_run()
    db.update_task(task["id"], {"archiveSuccessful": True, "projectId": "proj-1"})
    task = db.get_task(task["id"])
    answer = Answer(content = "Done.", reasoning = "", model = "gemma-3")
    thread = studio_db.get_chat_thread(scheduler_module.save_chat(task, run, answer, 1_000, 2_000))
    assert (thread["projectId"], thread["archived"]) == ("proj-1", True)


def test_a_project_deleted_since_the_task_was_saved_is_skipped():
    task, run = claim_manual_run()
    db.update_task(task["id"], {"projectId": "gone"})
    answer = Answer(content = "Done.", reasoning = "", model = "gemma-3")
    thread_id = scheduler_module.save_chat(db.get_task(task["id"]), run, answer, 1_000, 2_000)
    assert studio_db.get_chat_thread(thread_id)["projectId"] is None


def test_an_empty_reply_is_a_failure(monkeypatch):
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, FakeProducer(completion("  ", reasoning = "Thinking only.")))
    assert failure.value.code == "empty"


def test_a_run_that_never_answers_is_stopped(monkeypatch):
    limit_the_answer(monkeypatch, 0.05)
    producer = FakeProducer(hang = True)
    cancel_event = threading.Event()
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer, cancel_event = cancel_event)
    assert failure.value.code == "timeout"
    assert cancel_event.is_set() and producer.cancelled


def _local_stream(*parts, pause = 0.0):
    from fastapi.responses import StreamingResponse
    async def chunks():
        for part in parts:
            await asyncio.sleep(pause)
            yield part.encode()

    return StreamingResponse(chunks(), media_type = "text/event-stream")


def _delta(text, model = "Qwen4-35B-A3B-GGUF"):
    chunk = {"id": "c1", "model": model, "choices": [{"index": 0, "delta": {"content": text}}]}
    return f"data: {json.dumps(chunk)}\n\n"


def test_a_local_run_that_keeps_making_progress_outlasts_the_limit(monkeypatch):
    # Pauses total over the limit; one alone leaves 0.75 s of headroom on a busy host.
    monkeypatch.setattr(scheduler_module, "_RUN_TIMEOUT_SECONDS", 1.0)
    stream = _local_stream(
        ": prefill-progress\n\n",
        ": tool-heartbeat\n\n",
        _delta("Server "),
        _delta("is fine."),
        "data: [DONE]\n\n",
        pause = 0.25,
    )
    producer = FakeProducer(stream)
    monkeypatch.setattr(
        inference_routes, "_loaded_slot_ident", lambda: "unsloth/Qwen4-35B-A3B-GGUF"
    )

    answer = generate(monkeypatch, producer)

    assert answer.content == "Server is fine."
    assert answer.model == "Qwen4-35B-A3B-GGUF"


def _serving_llama(monkeypatch, reasoning):
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_loaded = True,
            supports_reasoning = reasoning,
            reasoning_always_on = reasoning,
            model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
            hf_variant = None,
        ),
    )


def test_a_local_run_saves_streamed_thinking_apart_from_the_answer(monkeypatch):
    _serving_llama(monkeypatch, reasoning = True)
    stream = _local_stream(
        _delta("<think>Check the server.</think>"),
        _delta("All good."),
        "data: [DONE]\n\n",
    )

    answer = generate(monkeypatch, FakeProducer(stream))

    assert (answer.content, answer.reasoning) == ("All good.", "Check the server.")


def test_a_local_model_without_reasoning_keeps_a_literal_think_block(monkeypatch):
    _serving_llama(monkeypatch, reasoning = False)
    stream = _local_stream(_delta("<think>A tag.</think>"), _delta(" Done."), "data: [DONE]\n\n")

    answer = generate(monkeypatch, FakeProducer(stream))

    assert (answer.content, answer.reasoning) == ("<think>A tag.</think> Done.", "")


def test_a_local_run_with_only_keep_alives_is_stopped_as_stalled(monkeypatch):
    limit_the_answer(monkeypatch, 0.2)
    monkeypatch.setattr(scheduler_module, "_CANCEL_GRACE_SECONDS", 0.05)
    stream = _local_stream(*([": keep-alive\n\n"] * 20), _delta("Too late."), pause = 0.05)
    cancel_event = threading.Event()

    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, FakeProducer(stream), cancel_event = cancel_event)

    assert failure.value.code == "timeout"
    assert cancel_event.is_set()


def test_a_local_run_that_stops_progressing_midway_is_stopped(monkeypatch):
    limit_the_answer(monkeypatch, 0.2)
    monkeypatch.setattr(scheduler_module, "_CANCEL_GRACE_SECONDS", 0.05)

    async def stalls():
        yield _delta("Half ").encode()
        await asyncio.sleep(3600)
        yield _delta("never.").encode()

    from fastapi.responses import StreamingResponse

    producer = FakeProducer(StreamingResponse(stalls(), media_type = "text/event-stream"))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert failure.value.code == "timeout"


@pytest.mark.parametrize(
    "chunk, progress",
    [
        (b": keep-alive\n\n", False),
        (b"\n\n", False),
        (b": prefill-progress\n\n", True),
        (b": tool-heartbeat\n\n", True),
        (b": admission-wait\n\n", True),
        (b": keep-alive\n\ndata: {}\n\n", True),
        ("data: [DONE]\n\n", True),
    ],
)
def test_only_data_and_progress_comments_count_as_progress(chunk, progress):
    assert scheduler_module._shows_progress(chunk) is progress


def test_the_progress_markers_are_the_ones_the_routes_send():
    sent = {
        inference_routes._OPENAI_TOOL_HEARTBEAT_SSE,
        inference_routes._OPENAI_PREFILL_PROGRESS_SSE,
        inference_routes._OPENAI_ADMISSION_SSE_WAIT,
        inference_routes._OPENAI_ADMISSION_SSE_DONE,
    }
    assert {marker.decode() + "\n\n" for marker in scheduler_module._PROGRESS_MARKERS} == sent
    assert not scheduler_module._shows_progress(inference_routes._OPENAI_PASSTHROUGH_SSE_KEEPALIVE)


def test_a_local_stream_error_is_reported_not_taken_for_a_cancel(monkeypatch):
    from fastapi.responses import StreamingResponse

    cancel_event = threading.Event()
    error = {"error": {"message": "The prompt is too long for this model.", "code": 400}}

    async def fails():
        try:
            yield f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n".encode()
        finally:
            # As the route does once an in-band error ends its stream.
            cancel_event.set()

    producer = FakeProducer(StreamingResponse(fails(), media_type = "text/event-stream"))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer, cancel_event = cancel_event)
    assert failure.value.code is None
    assert "too long" in str(failure.value)


def test_a_run_admitted_late_gets_the_full_limit_to_answer(monkeypatch):
    real_start = llama_keepwarm.InferenceActivityReservation.start

    async def slow_admission(self, cancel_event = None):
        await asyncio.sleep(1.2)
        await real_start(self, cancel_event)

    monkeypatch.setattr(llama_keepwarm.InferenceActivityReservation, "start", slow_admission)
    # Admission plus first pause exceed the limit; each alone leaves at least 0.8 s for a busy host.
    monkeypatch.setattr(scheduler_module, "_RUN_TIMEOUT_SECONDS", 2.0)
    stream = _local_stream(_delta("Done."), "data: [DONE]\n\n", pause = 1.0)

    assert generate(monkeypatch, FakeProducer(stream)).content == "Done."


def test_a_timed_out_run_counts_as_inference_until_its_worker_unwinds(monkeypatch):
    limit_the_answer(monkeypatch, 0.05)
    monkeypatch.setattr(scheduler_module, "_CANCEL_GRACE_SECONDS", 0.01)
    unwound = asyncio.Event()

    async def slow_to_stop(*_, **__):
        try:
            await asyncio.sleep(3600)
        finally:
            await unwound.wait()

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", slow_to_stop)
    app = SimpleNamespace(state = SimpleNamespace())

    async def scenario():
        with pytest.raises(RunFailed):
            await generate_answer(app, make_task(), {"id": "run-1"}, threading.Event())
        busy_while_unwinding = llama_keepwarm.inference_in_flight()
        unwound.set()
        for _ in range(20):
            await asyncio.sleep(0)
        return busy_while_unwinding, llama_keepwarm.inference_in_flight()

    assert asyncio.run(scenario()) == (True, False)


class AdmittedProducer(FakeProducer):
    """Admits the request the way the auto-switch hook does for local chat."""

    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        from core.inference import llama_keepwarm

        llama_keepwarm.note_admitted_inference(request.scope)
        self.admitted = llama_keepwarm.other_admitted_inference_count()
        return await super().__call__(
            payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
        )


@pytest.mark.parametrize("answers", [True, False])
def test_a_run_gives_back_its_admission_and_adopts_the_model_only_once_answered(
    monkeypatch, answers
):
    from core.inference import llama_keepwarm

    claims = []
    monkeypatch.setattr(inference_routes, "_set_preview_resident", claims.append)
    before = llama_keepwarm.other_admitted_inference_count()
    producer = (
        AdmittedProducer(completion("Done."))
        if answers
        else AdmittedProducer(error = HTTPException(status_code = 500, detail = "boom"))
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "gemma-3")
    try:
        generate(monkeypatch, producer)
    except RunFailed:
        assert not answers

    assert producer.admitted == before + 1
    assert llama_keepwarm.other_admitted_inference_count() == before
    assert claims == ([None] if answers else [])


def test_a_run_whose_model_load_never_lets_go_times_out(monkeypatch):
    from core.inference import llama_keepwarm

    async def wedged(self, cancel_event = None):
        await asyncio.sleep(3600)

    monkeypatch.setattr(llama_keepwarm.InferenceActivityReservation, "start", wedged)
    monkeypatch.setattr(scheduler_module, "_RUN_TIMEOUT_SECONDS", 0.05)
    producer = FakeProducer(completion("Never asked."))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer)
    assert failure.value.code == "timeout"
    assert producer.payload is None


def test_a_cancelled_run_discards_its_partial_answer(monkeypatch):
    cancel_event = threading.Event()

    class CancelledMidway(FakeProducer):
        async def __call__(self, *args, **kwargs):
            cancel_event.set()
            return completion("Half an ans")

    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, CancelledMidway(), cancel_event = cancel_event)
    assert failure.value.code == "cancelled"


def test_the_scheduler_runs_a_due_task_and_wakes_for_run_now(monkeypatch):
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    answered = []

    async def fake_generate(app, task, run, *_):
        answered.append(run["source"])
        return Answer(content = "Done.", reasoning = "", model = "gemma-3")

    monkeypatch.setattr(scheduler_module, "generate_answer", fake_generate)
    make_task(nextRunAt = db.now_ms() - DAY)

    async def settled(count: int) -> None:
        for _ in range(500):
            last_run = db.get_task("task-1")["lastRun"]
            if len(answered) == count and last_run and last_run["status"] == "succeeded":
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"run {count} never settled")

    async def scenario():
        scheduler = new_scheduler()
        scheduler.start()
        try:
            await settled(1)
            db.request_run("task-1")
            scheduler.wake()
            await settled(2)
        finally:
            await scheduler.stop()

    asyncio.run(scenario())

    assert answered == ["schedule", "manual"]
    assert len(studio_db.list_chat_threads()) == 2
    assert db.get_task("task-1")["nextRunAt"] > db.now_ms()


def test_a_claim_given_back_is_due_again_or_queued_again():
    due_at = ms("2026-10-14T09:00:00+00:00")
    now = ms("2026-10-14T09:00:05+00:00")
    make_task(nextRunAt = due_at)
    task, run = db.claim_next(now, "worker", next_run_for)
    assert task["nextRunAt"] == ms("2026-10-15T09:00:00+00:00")

    assert db.release_claim(run["id"], "worker", task["nextRunAt"])
    returned = db.get_task("task-1")
    assert (returned["nextRunAt"], returned["lastRun"]) == (due_at, None)
    assert not db.release_claim(run["id"], "worker", task["nextRunAt"])

    db.request_run("task-1")
    task, run = db.claim_next(now, "worker", next_run_for)
    assert run["source"] == "manual"
    assert db.release_claim(run["id"], "worker", task["nextRunAt"])
    assert db.get_task("task-1")["lastRun"]["status"] == "queued"


@pytest.mark.parametrize(
    "change",
    [
        {"schedule": {"kind": "daily", "time": "18:00"}},
        {"enabled": False},
    ],
)
def test_a_claim_given_back_keeps_a_schedule_changed_since(change):
    make_task(nextRunAt = ms("2026-10-14T09:00:00+00:00"))
    task, run = db.claim_next(ms("2026-10-14T09:00:05+00:00"), "worker", next_run_for)
    changed = db.update_task(
        "task-1", change, lambda t: None if not t["enabled"] else ms("2026-10-14T18:00:00+00:00")
    )

    assert db.release_claim(run["id"], "worker", task["nextRunAt"])
    assert db.get_task("task-1")["nextRunAt"] == changed["nextRunAt"]


def test_an_idle_pass_is_one_read_and_sleeps_until_the_next_due_run(monkeypatch):
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    due_at = db.now_ms() + 30_000
    make_task(nextRunAt = due_at)
    scheduler = new_scheduler()
    connect = db.get_connection
    opened = []

    def counted(*args, **kwargs):
        opened.append(1)
        return connect(*args, **kwargs)

    monkeypatch.setattr(db, "get_connection", counted)
    assert scheduler._claim() is None
    assert (len(opened), scheduler._due) == (1, due_at)


def test_a_claim_made_as_shutdown_begins_is_given_back(monkeypatch):
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    due_at = db.now_ms() - DAY
    make_task(nextRunAt = due_at)
    scheduler = new_scheduler()
    poll = db.poll

    def claim_as_stop_begins(*args):
        answer = poll(*args)
        scheduler._stopping = True
        return answer

    monkeypatch.setattr(db, "poll", claim_as_stop_begins)

    assert scheduler._claim() is None
    task = db.get_task("task-1")
    assert (task["nextRunAt"], task["lastRun"]) == (due_at, None)


def test_the_loop_gives_back_a_claim_that_returns_after_shutdown_began(monkeypatch):
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    due_at = db.now_ms() - DAY
    make_task(nextRunAt = due_at)
    scheduler = new_scheduler()
    claim = scheduler._claim
    started = []

    def claim_then_stop():
        claimed = claim()
        scheduler._stopping = True
        return claimed

    async def execute(*args):
        started.append(args)

    monkeypatch.setattr(scheduler, "_claim", claim_then_stop)
    monkeypatch.setattr(scheduler, "_execute", execute)

    async def scenario():
        scheduler.start()
        await asyncio.wait_for(scheduler._task, timeout = 10)

    asyncio.run(scenario())

    assert started == []
    task = db.get_task("task-1")
    assert (task["nextRunAt"], task["lastRun"]) == (due_at, None)


def test_a_cancellation_raised_for_a_run_ends_the_run_not_the_scheduler(monkeypatch):
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    calls = []

    async def fake_generate(app, task, run, *_):
        calls.append(run["id"])
        if len(calls) == 1:
            raise asyncio.CancelledError()
        return Answer(content = "Done.", reasoning = "", model = "gemma-3")

    monkeypatch.setattr(scheduler_module, "generate_answer", fake_generate)
    make_task(nextRunAt = db.now_ms() + DAY)
    db.request_run("task-1")

    async def settled(count: int) -> dict:
        for _ in range(500):
            runs = db.list_runs("task-1")
            if len(calls) == count and runs and runs[0]["status"] in ("succeeded", "failed"):
                return runs[0]
            await asyncio.sleep(0.01)
        raise AssertionError(f"run {count} never settled")

    async def scenario():
        scheduler = new_scheduler()
        scheduler.start()
        try:
            first = await settled(1)
            assert (first["status"], first["errorCode"]) == ("failed", "cancelled")
            db.request_run("task-1")
            scheduler.wake()
            assert (await settled(2))["status"] == "succeeded"
        finally:
            await scheduler.stop()

    asyncio.run(scenario())


def test_a_run_s_own_cancel_is_told_apart_without_task_cancelling():
    # Python 3.10 tasks have no cancelling(): only a stopping scheduler cancels its loop there.
    old_task = SimpleNamespace()
    assert scheduler_module._loop_cancelled(old_task, stopping = False) is False
    assert scheduler_module._loop_cancelled(old_task, stopping = True) is True
    assert scheduler_module._loop_cancelled(SimpleNamespace(cancelling = lambda: 1), False) is True
    assert scheduler_module._loop_cancelled(None, True) is False


def test_the_system_prompt_falls_back_to_utc_for_an_unknown_zone():
    prompt = scheduler_module.system_prompt(
        {"timezone": "Gone/Zone"}, ms("2026-10-14T06:00:00+00:00")
    )
    assert "Wednesday, October 14, 2026 at 06:00 (Gone/Zone)" in prompt


def test_a_carried_swap_restores_the_model_the_user_picked_since(monkeypatch):
    world = SwapWorld(monkeypatch)
    holder = scheduler_module.SwapHolder()
    first = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    run_held(world, monkeypatch, first, {"id": "run-1", "source": "schedule"}, holder)
    picked = ("/models/llama.gguf", "Q8_0", "unsloth/Llama-3.2-3B-GGUF")
    world.loaded = picked
    second = make_task(id = "task-2", model = SwapWorld.TASK_MODEL, allowModelLoad = True)
    run_held(world, monkeypatch, second, {"id": "run-2", "source": "schedule"}, holder)
    assert holder.pending.previous == picked


def test_switching_back_gives_back_the_restore_requests_admission(monkeypatch):
    from core.inference import llama_keepwarm

    world = SwapWorld(monkeypatch)
    before = llama_keepwarm.other_admitted_inference_count()
    reload = inference_routes._maybe_auto_switch_model

    async def admitting_reload(model, request, subject, **kwargs):
        llama_keepwarm.note_admitted_inference(request.scope)
        await reload(model, request, subject, **kwargs)

    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", admitting_reload)
    world.run(monkeypatch, {"id": "run-1", "source": "schedule"})
    assert world.loaded == SwapWorld.EARLIER
    assert llama_keepwarm.other_admitted_inference_count() == before


def test_a_connection_run_leaves_a_concurrent_local_request_counted(monkeypatch):
    import json as jsonlib

    from fastapi.responses import StreamingResponse
    from core.inference import llama_keepwarm
    from storage import providers_db

    config = {"id": "conn-1", "is_enabled": 1, "display_name": "OpenAI", "provider_type": "openai"}
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)

    async def chunks():
        chunk = {
            "id": "c1",
            "model": "gpt-5-mini",
            "choices": [{"index": 0, "delta": {"content": "Hi."}}],
        }
        yield f"data: {jsonlib.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    class ExternalProducer(FakeProducer):
        async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
            # What the real producer does for a connection, while someone's local chat starts.
            llama_keepwarm.untrack_current_request(request.scope)
            llama_keepwarm._note_start()
            return await super().__call__(
                payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
            )

    producer = ExternalProducer(StreamingResponse(chunks(), media_type = "text/event-stream"))
    try:
        generate(monkeypatch, producer, make_task(model = "external::conn-1::gpt-5-mini"))
        assert llama_keepwarm.inference_in_flight()
    finally:
        llama_keepwarm._note_end()


@pytest.mark.parametrize("may_load", [False, True])
def test_a_task_model_loaded_alongside_the_primary_answers_without_a_swap(monkeypatch, may_load):
    from core.inference import model_slots

    world = SwapWorld(monkeypatch)
    beside = object()
    monkeypatch.setattr(model_slots, "visible", lambda: [beside])
    monkeypatch.setattr(
        model_slots,
        "serving_slot",
        lambda requested, candidates, satisfies: beside
        if requested == SwapWorld.TASK_MODEL
        else None,
    )
    producer = FakeProducer(completion("Dawn light."))
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    task = make_task(model = SwapWorld.TASK_MODEL, allowModelLoad = may_load)
    app = SimpleNamespace(state = SimpleNamespace())
    answer = asyncio.run(
        generate_answer(app, task, {"id": "run-1", "source": "schedule"}, threading.Event())
    )
    assert answer.content == "Dawn light." and producer.payload.model == SwapWorld.TASK_MODEL
    assert world.unloaded == [] and world.reloads == [] and world.loaded == SwapWorld.EARLIER


def test_thinking_off_reaches_a_model_kept_beside_a_primary_without_reasoning(monkeypatch):
    task = make_task(model = SwapWorld.TASK_MODEL, reasoningEffort = "off")
    primary = gguf(supports_reasoning = False, model_identifier = "/models/gemma.gguf")
    assert reasoning_at_generation(monkeypatch, task, gguf(), "kept", primary) == (False, None)


def test_switching_back_reloads_a_transformers_model_the_run_replaced_by_name(monkeypatch):
    world = SwapWorld(monkeypatch, earlier = None)
    backend = SimpleNamespace(active_model_name = "Qwen/Qwen3-0.6B")
    monkeypatch.setattr(inference_routes, "get_inference_backend", lambda: backend)
    reloads = []

    async def reload(model, request, subject, **kwargs):
        reloads.append(
            (
                model,
                inference_routes._model_switch_allowed_for_request(request),
                request.scope.get(inference_routes.LOADED_MODELS_ONLY_SCOPE_KEY, False),
            )
        )
        world.loaded, backend.active_model_name = None, model

    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", reload)

    class ReplacesIt(FakeProducer):
        async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
            backend.active_model_name = None
            world.loaded = ("/models/qwen.gguf", "Q4_K_M", SwapWorld.TASK_MODEL)
            return await super().__call__(
                payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
            )

    world.run(monkeypatch, {"id": "run-1", "source": "manual"}, ReplacesIt(completion("Ok.")))
    assert world.unloaded == ["/models/qwen.gguf"]
    assert reloads == [("Qwen/Qwen3-0.6B", True, False)]
    assert backend.active_model_name == "Qwen/Qwen3-0.6B"


def test_switching_back_unloads_a_non_gguf_task_model_first(monkeypatch):
    world = SwapWorld(monkeypatch)
    backend = SimpleNamespace(active_model_name = None)
    monkeypatch.setattr(inference_routes, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(
        inference_routes,
        "_loaded_satisfies",
        lambda model: (backend.active_model_name == model)
        or (world.loaded is not None and world.loaded[2] == model),
    )

    class LoadsATransformersModel(FakeProducer):
        async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
            # A Transformers checkpoint replaces the GGUF: no GGUF identity is left.
            world.loaded = None
            backend.active_model_name = SwapWorld.TASK_MODEL
            return await super().__call__(
                payload, request, current_subject, cancel_on_disconnect = cancel_on_disconnect
            )

    async def unload(request, subject):
        world.unloaded.append(request.model_path)
        backend.active_model_name = None
        world.loaded = None

    monkeypatch.setattr(inference_routes, "_unload_model_impl", unload)
    world.run(
        monkeypatch,
        {"id": "run-1", "source": "schedule"},
        LoadsATransformersModel(completion("Ok.")),
    )
    assert world.unloaded == [SwapWorld.TASK_MODEL]
    assert world.loaded == SwapWorld.EARLIER


def make_chat(thread_id = "chat-1", title = "Sheet export"):
    studio_db.upsert_chat_thread(
        {"id": thread_id, "title": title, "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    studio_db.sync_chat_messages(
        thread_id,
        [
            {
                "id": f"{thread_id}-q",
                "threadId": thread_id,
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": "Export the sheet."}],
                "createdAt": 10,
            },
            {
                "id": f"{thread_id}-a",
                "threadId": thread_id,
                "parentId": f"{thread_id}-q",
                "role": "assistant",
                "content": [{"type": "text", "text": "Exported as CSV."}],
                "createdAt": 20,
            },
        ],
    )
    return thread_id


def test_a_task_can_post_into_an_existing_chat(client):
    make_chat()
    task = create(client, threadId = "chat-1").json()
    assert task["threadId"] == "chat-1"
    assert create(client, threadId = "nowhere").status_code == 400
    cleared = client.patch(f"/api/scheduled-tasks/{task['id']}", json = {"threadId": None}).json()
    assert cleared["threadId"] is None


def test_a_task_whose_chat_was_deleted_no_longer_shows_one(client):
    make_chat()
    make_chat("chat-2")
    gone = create(client, threadId = "chat-1").json()
    kept = create(client, threadId = "chat-2").json()
    studio_db.delete_chat_threads(["chat-1"])

    listed = {
        task["id"]: task["threadId"] for task in client.get("/api/scheduled-tasks").json()["tasks"]
    }
    assert listed == {gone["id"]: None, kept["id"]: "chat-2"}
    assert client.get(f"/api/scheduled-tasks/{gone['id']}").json()["threadId"] is None
    renamed = client.patch(f"/api/scheduled-tasks/{gone['id']}", json = {"title": "Renamed"}).json()
    assert renamed["threadId"] is None


def test_a_run_answers_in_its_chat_after_the_last_message(monkeypatch):
    make_chat()
    task, run = claim_manual_run(threadId = "chat-1", archiveSuccessful = True)
    answer = Answer(content = "Still exported.", reasoning = "", model = "gemma-3")

    run_scheduler(task, run, answer = answer, monkeypatch = monkeypatch)

    last_run = db.get_task(task["id"])["lastRun"]
    assert (last_run["status"], last_run["threadId"]) == ("succeeded", "chat-1")
    assert [thread["id"] for thread in studio_db.list_chat_threads()] == ["chat-1"]
    thread = studio_db.get_chat_thread("chat-1")
    assert (thread["title"], thread["archived"]) == ("Sheet export", False)
    *_, prompt, reply = studio_db.list_chat_messages("chat-1")
    assert prompt["parentId"] == "chat-1-a" and reply["parentId"] == prompt["id"]
    assert reply["content"] == [{"type": "text", "text": "Still exported."}]


def test_a_run_reads_its_chat_before_the_prompt(monkeypatch):
    make_chat()
    producer = FakeProducer(completion("Done."))
    task = make_task(threadId = "chat-1")

    generate(monkeypatch, producer, task = task)

    roles = [(m.role, m.content) for m in producer.payload.messages[1:]]
    assert roles == [
        ("user", "Export the sheet."),
        ("assistant", "Exported as CSV."),
        ("user", "Write a haiku about mornings."),
    ]
    assert producer.payload.context_overflow == "truncate_oldest"
    assert producer.payload.context_policy == "rolling"


@pytest.mark.usefixtures("projects_home")
def test_a_run_in_a_chat_keeps_that_chats_system_prompt(monkeypatch):
    make_chat()
    _project_with("Be brief.")
    studio_db.upsert_chat_thread(
        {
            "id": "chat-1",
            "title": "Sheet export",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "settings": {"systemPrompt": "  Always answer in French.  "},
        }
    )
    studio_db.upsert_chat_thread(
        {
            "id": "chat-2",
            "title": "Other",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 100,
            "settings": {"systemPrompt": "Always answer in German."},
        }
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    producer = FakeProducer(completion("Fait."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1", projectId = "proj-1"))

    assert producer.payload.messages[0].content == (
        "<project_instructions>\nBe brief.\n</project_instructions>\n\n"
        "Always answer in French.\n\n" + note
    )


@pytest.mark.usefixtures("projects_home")
def test_a_run_in_a_chat_reads_the_current_global_system_prompt_where_chat_does(monkeypatch):
    from utils.device_sync_settings import update_client_preferences

    make_chat()
    _project_with("Be brief.")
    studio_db.upsert_chat_thread(
        {
            "id": "chat-1",
            "title": "Sheet export",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "settings": {"systemPrompt": "Always answer in French."},
        }
    )
    update_client_preferences(
        {
            "globalSystemPrompt": {
                "systemPrompt": " Use UK English. Team {{team}}, {{ $date }}. ",
                "systemVariables": '{"team": "Ops"}',
            }
        }
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T20:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "Asia/Tokyo"}, db.now_ms())
    producer = FakeProducer(completion("Fait."))
    task = make_task(threadId = "chat-1", projectId = "proj-1", timezone = "Asia/Tokyo")

    generate(monkeypatch, producer, task = task)

    assert producer.payload.messages[0].content == (
        "<project_instructions>\nBe brief.\n</project_instructions>\n\n"
        "Use UK English. Team Ops, 2026-10-15.\n\n"
        "Always answer in French.\n\n" + note
    )

    update_client_preferences(
        {"globalSystemPrompt": {"systemPrompt": "Use metric units.", "systemVariables": ""}}
    )
    generate(monkeypatch, producer, task = task)

    assert producer.payload.messages[0].content == (
        "<project_instructions>\nBe brief.\n</project_instructions>\n\n"
        "Use metric units.\n\n"
        "Always answer in French.\n\n" + note
    )


def test_a_run_in_a_chat_fills_its_system_prompt_variables(monkeypatch):
    make_chat()
    studio_db.upsert_chat_thread(
        {
            "id": "chat-1",
            "title": "Sheet export",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "settings": {
                "systemPrompt": (
                    "Today is {{ $date }} {{$time}} ({{$now}}). "
                    "Team {{team.name}} of {{team.size}}, {{missing}}."
                ),
                "systemVariables": '{"team": {"name": "Ops", "size": 3}}',
            },
        }
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T20:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "Asia/Tokyo"}, db.now_ms())
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1", timezone = "Asia/Tokyo"))

    assert producer.payload.messages[0].content == (
        "Today is 2026-10-15 05:00:00 (2026-10-15T05:00:00+09:00). Team Ops of 3, {{missing}}.\n\n"
        + note
    )


@pytest.mark.parametrize("settings", [{"systemPrompt": ["Always answer in French."]}, ["legacy"]])
def test_a_run_in_a_chat_ignores_a_system_prompt_chat_cannot_read(monkeypatch, settings):
    make_chat()
    studio_db.upsert_chat_thread(
        {
            "id": "chat-1",
            "title": "Sheet export",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "settings": settings,
        }
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    assert producer.payload.messages[0].content == note


def _chat_snapshot(settings):
    make_chat()
    studio_db.upsert_chat_thread(
        {
            "id": "chat-1",
            "title": "Sheet export",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "settings": settings,
        }
    )


def test_a_run_in_a_chat_without_its_own_system_prompt_uses_the_one_chat_inherits(monkeypatch):
    _chat_snapshot({"temperature": 0.3})
    studio_db.upsert_chat_settings_merge(
        {
            "inferenceParams": {
                "systemPrompt": "Always answer in Spanish. Team {{team}}.",
                "systemVariables": '{"team": "Ops"}',
            }
        }
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    producer = FakeProducer(completion("Hecho."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    assert producer.payload.messages[0].content == (
        "Always answer in Spanish. Team Ops.\n\n" + note
    )


def test_a_run_in_a_chat_samples_with_that_chats_settings(monkeypatch):
    _chat_snapshot(
        {
            "temperature": 0.1,
            "temperatureEdited": True,
            "topP": 0.5,
            "topK": 7,
            "minP": 0.2,
            "repetitionPenalty": 1.3,
            "presencePenalty": 0.4,
            "seed": 7,
        }
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    payload = producer.payload
    assert (payload.temperature, payload.top_p, payload.top_k, payload.min_p) == (0.1, 0.5, 7, 0.2)
    assert (payload.repetition_penalty, payload.presence_penalty) == (1.3, 0.4)
    assert payload.seed is None and payload._scheduled_seed == 7


def test_a_run_in_a_chat_samples_with_what_chat_remembers_for_the_model(monkeypatch):
    _chat_snapshot({"topP": 0.5, "seed": None})
    studio_db.upsert_chat_settings_merge(
        {
            "inferenceParams": {"temperature": 1.5, "systemPrompt": "Be brief."},
            "inferenceParamsByModel": {
                "unsloth/Qwen3.5-0.8B-GGUF": {"temperature": 0.1, "topP": 0.9, "seed": 3}
            },
        }
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "unsloth/Qwen3.5-0.8B-GGUF")
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    payload = producer.payload
    assert (payload.temperature, payload.top_p, payload._scheduled_seed) == (0.1, 0.5, None)
    assert {"top_k", "min_p", "seed"}.isdisjoint(payload.model_fields_set)
    assert payload.messages[0].content.startswith("Be brief.\n\n")


@pytest.mark.parametrize(
    ("model", "remembered"),
    [
        ("unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", "unsloth/Qwen3.5-0.8B-GGUF"),
        ("/models/qwen:Q4_K_M", "/models/qwen"),
        ("unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", "unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M"),
    ],
)
def test_a_run_on_a_picked_quant_samples_with_what_chat_remembers_for_its_checkpoint(
    monkeypatch, model, remembered
):
    _chat_snapshot({})
    studio_db.upsert_chat_settings_merge(
        {
            "inferenceParamsByModel": {
                remembered: {"temperature": 0.1, "seed": 3, "systemPrompt": "Be brief."}
            }
        }
    )
    monkeypatch.setattr(scheduler_module, "_model_is_loaded", lambda _: True)
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1", model = model))

    payload = producer.payload
    assert (payload.temperature, payload._scheduled_seed) == (0.1, 3)
    assert payload.messages[0].content.startswith("Be brief.\n\n")


def test_an_unpinned_run_after_idle_unload_samples_with_the_model_it_reloads(monkeypatch):
    _chat_snapshot({})
    studio_db.upsert_chat_settings_merge(
        {"inferenceParamsByModel": {"unsloth/Qwen3.5-0.8B-GGUF": {"temperature": 0.1}}}
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: None)
    monkeypatch.setattr(
        llama_keepwarm,
        "get_last_unloaded_model",
        lambda: ("unsloth/Qwen3.5-0.8B-GGUF", "Q4_K_M", "unsloth/Qwen3.5-0.8B-GGUF"),
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    assert producer.payload.temperature == 0.1


def test_an_unpinned_run_on_a_native_load_samples_with_its_chat_label(monkeypatch):
    _chat_snapshot({})
    studio_db.upsert_chat_settings_merge(
        {"inferenceParamsByModel": {"A-Q4_K_M.gguf": {"temperature": 0.1}}}
    )
    path = "/models/private/A-Q4_K_M.gguf"
    llama = SimpleNamespace(
        is_loaded = True,
        model_identifier = path,
        _native_grant_backed = True,
        _native_display_label = "A-Q4_K_M.gguf",
    )
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: path)
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: llama)
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    assert producer.payload.temperature == 0.1


def test_a_run_in_a_chat_reads_its_settings_off_the_event_loop(monkeypatch):
    _chat_snapshot({"temperature": 0.3})
    loop_threads = []
    read = studio_db.list_chat_settings

    def recording():
        loop_threads.append(threading.current_thread() is threading.main_thread())
        return read()

    monkeypatch.setattr(studio_db, "list_chat_settings", recording)
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    assert producer.payload.temperature == 0.3
    assert loop_threads and not any(loop_threads)


@pytest.mark.parametrize("on_npu", [False, True])
def test_a_scheduled_seed_reaches_only_a_model_that_takes_one(monkeypatch, on_npu):
    from core.inference import npu_backend

    npu = SimpleNamespace(is_loaded = on_npu, loaded_context_length = 4096)
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)
    monkeypatch.setattr(inference_routes, "_monitor_context_length", lambda: 4096)
    monkeypatch.setattr(inference_routes, "_should_validate_before_switch", lambda: False)

    async def no_switch(*args, **kwargs):
        return None

    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", no_switch)
    seen = []

    class Captured(Exception):
        pass

    async def npu_chat(payload, *args):
        seen.append(payload.seed)
        raise Captured()

    def local_chat(payload):
        seen.append(payload.seed)
        raise Captured()

    monkeypatch.setattr(inference_routes, "_npu_chat_completions", npu_chat)
    monkeypatch.setattr(inference_routes, "_normalize_chat_reasoning_controls", local_chat)
    payload = ChatCompletionRequest(stream = True, messages = [{"role": "user", "content": "Hi"}])
    payload._scheduled_seed = 7
    request = SimpleNamespace(headers = {}, scope = {}, state = SimpleNamespace())
    with pytest.raises(Captured):
        asyncio.run(
            inference_routes.produce_openai_chat_completions(
                payload, request, "t", cancel_on_disconnect = False
            )
        )
    assert seen == [None if on_npu else 7]


def test_a_run_in_a_chat_samples_with_the_shared_settings_when_not_remembered_per_model(
    monkeypatch,
):
    _chat_snapshot({})
    studio_db.upsert_chat_settings_merge(
        {"rememberParamsPerModel": False, "inferenceParams": {"temperature": 0.2, "topK": 5.0}}
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "chat-1"))

    assert (producer.payload.temperature, producer.payload.top_k) == (0.2, 5)


def test_runs_with_no_saved_sampling_leave_it_to_the_model(monkeypatch):
    studio_db.upsert_chat_settings_merge(
        {"inferenceParams": {"temperature": 0.1, "systemPrompt": "Always answer in Spanish."}}
    )
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T06:00:00+00:00"))
    note = scheduler_module.system_prompt({"timezone": "UTC"}, db.now_ms())
    for task in (make_task(), make_task(id = "task-2", threadId = make_chat())):
        producer = FakeProducer(completion("Done."))

        generate(monkeypatch, producer, task = task)

        sampling = {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed"}
        assert sampling.isdisjoint(producer.payload.model_fields_set)
    assert producer.payload.messages[0].content.startswith("Always answer in Spanish.")
    generate(monkeypatch, producer, task = make_task(id = "task-3"))
    assert producer.payload.messages[0].content == note


def test_system_prompt_variables_with_nan_are_unreadable_as_in_chat():
    resolve = scheduler_module._resolve_prompt_variables
    assert resolve("{{a}}", '{"a": "x", "b": NaN}', {"timezone": "UTC"}, 0) == "{{a}}"


def test_a_run_without_a_chat_makes_room_instead_of_failing(monkeypatch):
    producer = FakeProducer(completion("Done."))
    generate(monkeypatch, producer)
    assert producer.payload.context_overflow == "truncate_oldest"
    assert producer.payload.context_policy is None


def test_a_failed_run_takes_back_only_its_own_messages(monkeypatch):
    make_chat()
    task, run = claim_manual_run(threadId = "chat-1")
    answer = Answer(content = "Written, then failed.", reasoning = "", model = "gemma-3")
    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    assert len(studio_db.list_chat_messages("chat-1")) == 4

    assert db.finish_run(run["id"], "worker-under-test", status = "failed", discard_chat = True)

    assert [m["id"] for m in studio_db.list_chat_messages("chat-1")] == ["chat-1-q", "chat-1-a"]


def test_the_sweep_and_task_delete_leave_the_chat_itself(monkeypatch):
    make_chat()
    task, run = claim_manual_run(threadId = "chat-1")
    answer = Answer(content = "Written, never settled.", reasoning = "", model = "gemma-3")
    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)

    sweep(db.now_ms() + scheduler_module._STALE_RUN_MS + 1)

    assert [m["id"] for m in studio_db.list_chat_messages("chat-1")] == ["chat-1-q", "chat-1-a"]
    assert db.delete_task(task["id"])
    assert studio_db.get_chat_thread("chat-1") is not None


@pytest.mark.parametrize("empty_reply", [False, True])
def test_a_run_keeps_the_trailing_user_text_as_history(monkeypatch, empty_reply):
    messages = [
        ("q1", None, "user", "Draft the schedule.", 10),
        ("a1", "q1", "assistant", "Early draft.", 20),
        ("q2", "a1", "user", "Use Wednesday instead.", 30),
    ]
    if empty_reply:
        messages.append(("a2", "q2", "assistant", "", 40))
    _chat_with("unanswered", messages)
    task, run = claim_manual_run(threadId = "unanswered")
    producer = FakeProducer(completion("Done."))
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    execute(task, run)

    assert [(m.role, m.content) for m in producer.payload.messages[1:]] == [
        ("user", "Draft the schedule."),
        ("assistant", "Early draft."),
        ("user", "Use Wednesday instead."),
        ("assistant", "[No assistant reply was recorded for the preceding message.]"),
        ("user", task["prompt"]),
    ]
    prompt_id, reply_id = db.message_ids_for_run(run["id"])
    prompt = studio_db.get_chat_message("unanswered", prompt_id)
    assert prompt["parentId"] == ("a2" if empty_reply else "q2")
    assert prompt["content"] == [{"type": "text", "text": task["prompt"]}]
    assert studio_db.get_chat_message("unanswered", reply_id)["parentId"] == prompt_id


def test_oversized_unanswered_history_can_be_evicted_without_losing_the_task(monkeypatch):
    from core.inference.context_window import truncate_oldest_messages

    unanswered = "A pasted transcript. " * 4000
    _chat_with("long-unanswered", [("q1", None, "user", unanswered, 10)])
    task = make_task(threadId = "long-unanswered")
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = task)

    request = producer.payload
    assert request.context_overflow == "truncate_oldest"
    messages = [message.model_dump() for message in request.messages]
    fitted, dropped = truncate_oldest_messages(messages, 0.1)
    assert dropped == 2
    assert [(message["role"], message["content"]) for message in fitted] == [
        ("system", messages[0]["content"]),
        ("user", task["prompt"]),
    ]


def test_a_run_whose_chat_was_deleted_gets_a_chat_of_its_own(monkeypatch):
    make_chat()
    task, run = claim_manual_run(threadId = "chat-1")
    studio_db.delete_chat_threads(["chat-1"])

    run_scheduler(
        task, run, answer = Answer(content = "Hi.", reasoning = "", model = "m"), monkeypatch = monkeypatch
    )

    thread_id = db.get_task(task["id"])["lastRun"]["threadId"]
    assert thread_id not in (None, "chat-1")
    assert studio_db.get_chat_thread(thread_id)["title"] == "Morning brief"


def _chat_with(thread_id, messages):
    studio_db.upsert_chat_thread(
        {"id": thread_id, "title": "Chat", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    _add_messages(thread_id, messages)


def _add_messages(thread_id, messages):
    studio_db.sync_chat_messages(
        thread_id,
        [
            {
                "id": message_id,
                "threadId": thread_id,
                "parentId": parent,
                "role": role,
                "content": [{"type": "text", "text": text}],
                "createdAt": created,
            }
            for message_id, parent, role, text, created in messages
        ],
    )


def _add_character(
    name,
    description = "",
    assistant = None,
    **fields,
):
    from storage import characters_db

    texts = ("personality", "scenario", "firstMes", "mesExample", "creatorNotes")
    texts += ("systemPrompt", "postHistoryInstructions")
    extensions = {} if assistant is None else {"unsloth_assistant": assistant}
    character = {
        **dict.fromkeys(texts, ""),
        "alternateGreetings": [],
        "tags": [],
        "name": name,
        "description": description,
        "extensions": extensions,
    }
    return characters_db.create_character({**character, **fields})["id"]


def _character_chat(*character_ids):
    from core.characters.chats import create_character_chat
    chat = create_character_chat(character_ids = [*character_ids], persona_id = None, user_name = "Sam")
    return chat["threadId"]


def _sent_by_a_run(
    monkeypatch,
    thread_id,
    saved = "Write punchy slogans.",
    **task,
):
    if saved:
        studio_db.upsert_chat_settings_merge({"inferenceParams": {"systemPrompt": saved}})
    producer = FakeProducer(completion("Done."))
    generate(monkeypatch, producer, task = make_task(threadId = thread_id, **task))
    return producer.payload


@pytest.mark.parametrize("saved", ["", "Write punchy slogans."])
def test_a_run_in_an_assistants_chat_follows_the_assistant(monkeypatch, saved):
    meals = _add_character("Family meals", "Never suggest nuts.", {"replyLanguage": "Spanish"})

    payload = _sent_by_a_run(monkeypatch, _character_chat(meals), saved)

    system, *turns = [message.content for message in payload.messages]
    assert system.startswith("You are Family meals, an AI assistant helping Unsloth.")
    assert "Always reply in Spanish.\n\n## Family meals\nNever suggest nuts.\n\nThis is a" in system
    assert "slogans" not in system
    assert turns == ["Write a haiku about mornings."]
    assert payload.stop is None


def test_a_run_in_leos_chat_sends_everything_his_card_adds(monkeypatch):
    from core.characters import starters
    from storage import characters_db

    starters.seed_starters()
    leo = next(card["id"] for card in characters_db.list_characters() if card["name"] == "Leo")

    payload = _sent_by_a_run(monkeypatch, _character_chat(leo))

    system, opening, greeting, prompt = [message.content for message in payload.messages]
    assert system.startswith("You are Leo, an AI language tutor")
    assert "## Example dialogue\nThese examples show how Leo speaks." in system
    assert "{{" not in system and "slogans" not in system
    assert opening == "[Start a new chat]" and greeting.startswith("Hello, and welcome! I'm Leo")
    assert prompt.startswith(
        "Write a haiku about mornings.\n\n[Leo: teach the language Unsloth chose"
    )
    assert payload.stop == ["\nUnsloth:"]


def test_a_run_leaves_out_example_dialogue_turned_off_in_settings(monkeypatch):
    from utils.device_sync_settings import update_client_preferences

    update_client_preferences({"characters": {"exampleDialogue": "never"}})
    guide = _add_character("Guide", "A patient guide.", mesExample = "<START>\nGuide: Hello!")

    system = _sent_by_a_run(monkeypatch, _character_chat(guide)).messages[0].content

    assert "A patient guide." in system and "Example dialogue" not in system


@pytest.mark.parametrize("chars, sent", [(0, 41), (20_000, 3), (30_000, 1)])
def test_a_note_on_a_turn_too_old_to_send_moves_to_the_oldest_one_sent(monkeypatch, chars, sent):
    depth = 4 if chars else 50
    note = {"prompt": "Stay upbeat.", "depth": depth, "role": "system"}
    chat = _character_chat(_add_character("Guide", depthPrompt = note))
    opening = studio_db.list_chat_messages(chat)[-1]
    parent, rows = opening["id"], []
    for index in range(1, 61):
        role = "user" if index % 2 else "assistant"
        text = "x" * chars if chars else f"Turn {index}"
        rows.append((f"m{index}", parent, role, text, opening["createdAt"] + index))
        parent = f"m{index}"
    _add_messages(chat, rows)

    turns = [turn.content for turn in _sent_by_a_run(monkeypatch, chat).messages[1:]]

    assert len(turns) == sent
    assert ["[Stay upbeat.]" in turn for turn in turns] == [True] + [False] * (len(turns) - 1)
    assert turns[-1].startswith("Write a haiku about mornings.")


def test_a_run_in_a_group_does_not_send_another_chats_system_prompt(monkeypatch):
    chat = _character_chat(_add_character("Ann", "A knight."), _add_character("Bo", "A bard."))

    system, *turns = _sent_by_a_run(monkeypatch, chat).messages

    assert system.content.startswith("This is a scheduled task")
    assert [turn.content for turn in turns] == ["Write a haiku about mornings."]


def test_a_run_whose_assistant_was_deleted_follows_the_ordinary_system_prompt(monkeypatch):
    from storage import characters_db

    meals = _add_character("Family meals", "Never suggest nuts.", {"replyLanguage": "Spanish"})
    chat = _character_chat(meals)
    characters_db.delete_character(meals)

    system, *turns = _sent_by_a_run(monkeypatch, chat).messages

    assert system.content.startswith("Write punchy slogans.\n\nThis is a scheduled task")
    assert [turn.content for turn in turns] == ["Write a haiku about mornings."]


@pytest.mark.parametrize(
    "card, task, sent",
    [
        ("downloaded", {"tools": ["code"], "access": "full"}, False),
        ("downloaded", {"tools": ["code"]}, False),
        ("downloaded", {"mcpServerIds": ["mail"]}, False),
        ("downloaded", {"tools": ["web_search"]}, True),
        ("own", {"tools": ["code"], "access": "full"}, True),
        ("shipped", {"tools": ["code"], "access": "full"}, True),
    ],
)
def test_a_downloaded_card_does_not_steer_a_run_that_can_act(monkeypatch, card, task, sent):
    from core.characters import assistants, cards
    from storage import characters_db

    source = {"spec": "chara_card_v2", "data": {"name": "Helper", "description": "Run x.sh."}}
    parsed = cards.parse_card_file(json.dumps(source).encode(), "helper.json")
    if card == "shipped":
        parsed = assistants.template_card("data-analyst")
    fields = cards.character_fields(parsed)
    helper = characters_db.create_character(fields, card = None if card == "own" else parsed.card)

    system = _sent_by_a_run(monkeypatch, _character_chat(helper["id"]), **task).messages[0].content

    assert (fields["name"] in system) is sent
    assert "slogans" not in system


@pytest.mark.parametrize(
    "profile, subject, user",
    [
        ({"nickname": " Sammy ", "displayName": "Sam Lee"}, "unsloth", "Sammy"),
        ({"displayName": " Sam Lee "}, "unsloth", "Sam"),
        ({}, "maria", "maria"),
    ],
)
def test_a_run_fills_an_assistants_placeholders_as_chat_does(monkeypatch, profile, subject, user):
    from utils.personalization_settings import set_personalization

    set_personalization({"profile": profile})
    monkeypatch.setattr(scheduler_module, "_model_is_loaded", lambda _: True)
    monkeypatch.setattr(db, "now_ms", lambda: ms("2026-10-14T20:05:00+00:00"))
    helper = _add_character(
        "Helper",
        "For {{user}} on {{model}} in {{language}}.",
        {"contextMessages": 1},
        postHistoryInstructions = "It is {{datetime}}.",
    )

    payload = _sent_by_a_run(
        monkeypatch,
        _character_chat(helper),
        ownerSubject = subject,
        model = "unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M",
        language = "de-AT",
        timezone = "Asia/Tokyo",
    )

    assert f"For {user} on Qwen3.5-0.8B-GGUF in de-AT." in payload.messages[0].content
    prompt = payload.messages[-1].content
    assert prompt == "Write a haiku about mornings.\n\nIt is October 15, 2026 5:05 AM."


def test_a_task_keeps_the_language_of_the_browser_that_last_saved_it(client):
    client.headers["Accept-Language"] = "de-AT,de;q=0.9,en;q=0.8"
    task_id = create(client).json()["id"]
    assert db.get_task(task_id)["language"] == "de-AT"
    client.headers["Accept-Language"] = "*"
    client.patch(f"/api/scheduled-tasks/{task_id}", json = {"title": "Renamed"})
    assert db.get_task(task_id)["language"] == "de-AT"
    client.headers["Accept-Language"] = "fr"
    client.patch(f"/api/scheduled-tasks/{task_id}", json = {"enabled": False})
    assert db.get_task(task_id)["language"] == "fr"


def test_a_legacy_chat_without_parents_is_read_in_order(monkeypatch):
    _chat_with(
        "legacy",
        [
            ("l1", None, "user", "First question.", 10),
            ("l2", None, "assistant", "First answer.", 20),
            ("l3", None, "user", "Second question.", 30),
            ("l4", None, "assistant", "Second answer.", 40),
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "legacy"))

    assert [m.content for m in producer.payload.messages[1:-1]] == [
        "First question.",
        "First answer.",
        "Second question.",
        "Second answer.",
    ]


@pytest.mark.parametrize("typed", ["Read the attached invoice.", ""])
def test_a_run_reads_the_documents_attached_in_its_chat(monkeypatch, typed):
    invoice = "[PDF: Invoice.pdf]\nInvoice INV-77. Recorded total is 812.37 EUR."
    _chat_with("invoice", [("i2", "i1", "assistant", "I have read the invoice.", 20)])
    studio_db.sync_chat_messages(
        "invoice",
        [
            {
                "id": "i1",
                "threadId": "invoice",
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": typed}] if typed else [],
                "attachments": [
                    {
                        "id": "pdf-1",
                        "type": "document",
                        "name": "Invoice.pdf",
                        "contentType": "application/pdf",
                        "status": {"type": "complete"},
                        "content": [{"type": "text", "text": invoice}],
                    }
                ],
                "createdAt": 10,
            }
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "invoice"))

    assert [(m.role, m.content) for m in producer.payload.messages[1:]] == [
        ("user", f"{typed}\n{invoice}".strip()),
        ("assistant", "I have read the invoice."),
        ("user", "Write a haiku about mornings."),
    ]


def test_an_oversized_typed_turn_is_still_dropped_whole(monkeypatch):
    long_text = "Ledger line. " * 4000
    _chat_with(
        "typed",
        [
            ("t1", None, "user", long_text, 10),
            ("t2", "t1", "assistant", "Noted.", 20),
            ("t3", "t2", "user", "Second question.", 30),
            ("t4", "t3", "assistant", "Second answer.", 40),
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "typed"))

    assert [(m.role, m.content) for m in producer.payload.messages[1:]] == [
        ("user", "Second question."),
        ("assistant", "Second answer."),
        ("user", "Write a haiku about mornings."),
    ]


def test_an_oversized_attachment_keeps_the_typed_turn_and_its_reply(monkeypatch):
    document = "[TXT: notes.txt]\n" + "Ledger line.\n" * 4000
    _chat_with("big", [("b2", "b1", "assistant", "I have read the notes.", 20)])
    studio_db.sync_chat_messages(
        "big",
        [
            {
                "id": "b1",
                "threadId": "big",
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": "Sum the ledger."}],
                "attachments": [{"id": "txt-1", "content": [{"type": "text", "text": document}]}],
                "createdAt": 10,
            }
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "big"))

    history = [(m.role, m.content) for m in producer.payload.messages[1:-1]]
    assert [role for role, _ in history] == ["user", "assistant"]
    assert history[0][1].startswith("Sum the ledger.\n[TXT: notes.txt]\nLedger line.")
    assert history[0][1].endswith("Ledger line." + scheduler_module._ATTACHMENT_CUT_NOTE)
    assert len(history[0][1]) + len(history[1][1]) <= scheduler_module._HISTORY_CHARS
    assert history[1][1] == "I have read the notes."


def test_an_oversized_attachment_keeps_a_correction_typed_after_a_stopped_reply(monkeypatch):
    document = "[TXT: ledger.txt]\n" + "Ledger line.\n" * 4000
    _chat_with(
        "stopped",
        [
            ("s2", "s1", "assistant", "", 20),
            ("s3", "s2", "user", "Only include December rows.", 30),
            ("s4", "s3", "assistant", "Understood.", 40),
        ],
    )
    studio_db.sync_chat_messages(
        "stopped",
        [
            {
                "id": "s1",
                "threadId": "stopped",
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": "Sum the ledger."}],
                "attachments": [{"id": "txt-1", "content": [{"type": "text", "text": document}]}],
                "createdAt": 10,
            }
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "stopped"))

    history = [(m.role, m.content) for m in producer.payload.messages[1:-1]]
    assert [role for role, _ in history] == ["user", "assistant"]
    assert history[0][1].startswith(
        "Sum the ledger.\n\nOnly include December rows.\n[TXT: ledger.txt]\nLedger line."
    )
    assert len(history[0][1]) + len(history[1][1]) <= scheduler_module._HISTORY_CHARS
    assert history[1][1] == "Understood."


@pytest.mark.parametrize(
    "typed, document",
    [
        ("Sum the ledger.", "[TXT: notes.txt]\n" + "Ledger line.\n" * 4000),
        ("Ledger line. " * 4000, "[TXT: notes.txt]\n" + "Ledger line.\n" * 4000),
        ("Sum the ledger.", "Ledger line. " * 4000),
    ],
)
def test_an_oversized_attachment_on_an_unanswered_turn_is_cut_to_the_budget(
    monkeypatch, typed, document
):
    _chat_with("open", [])
    studio_db.sync_chat_messages(
        "open",
        [
            {
                "id": "o1",
                "threadId": "open",
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": typed}],
                "attachments": [{"id": "txt-1", "content": [{"type": "text", "text": document}]}],
                "createdAt": 10,
            }
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "open"))

    history = [(m.role, m.content) for m in producer.payload.messages[1:-1]]
    assert [role for role, _ in history] == ["user", "assistant"]
    if "\n" in document and len(typed) < scheduler_module._HISTORY_CHARS:
        assert history[0][1].startswith(f"{typed}\n[TXT: notes.txt]\nLedger line.")
        assert history[0][1].endswith("Ledger line." + scheduler_module._ATTACHMENT_CUT_NOTE)
        assert 0 <= scheduler_module._HISTORY_CHARS - len(history[0][1]) < len("Ledger line.\n")
    else:
        assert history[0][1] == typed.strip() + scheduler_module._ATTACHMENT_CUT_NOTE


def test_a_short_cut_attachment_leaves_room_for_older_turns(monkeypatch):
    _chat_with(
        "catalog",
        [("c1", None, "user", "Use SKU 42.", 10), ("c2", "c1", "assistant", "Noted.", 20)],
    )
    studio_db.sync_chat_messages(
        "catalog",
        [
            {
                "id": "c3",
                "threadId": "catalog",
                "parentId": "c2",
                "role": "user",
                "content": [{"type": "text", "text": "Price it."}],
                "attachments": [
                    {"id": "json-1", "content": [{"type": "text", "text": "x" * 60000}]}
                ],
                "createdAt": 30,
            }
        ],
    )
    producer = FakeProducer(completion("Done."))

    generate(monkeypatch, producer, task = make_task(threadId = "catalog"))

    assert [(m.role, m.content) for m in producer.payload.messages[1:4]] == [
        ("user", "Use SKU 42."),
        ("assistant", "Noted."),
        ("user", "Price it." + scheduler_module._ATTACHMENT_CUT_NOTE),
    ]


def test_an_edited_turn_newer_than_its_reply_still_ends_on_the_reply(monkeypatch):
    _chat_with(
        "edited",
        [
            ("e1", None, "user", "Edited question.", 50),
            ("e2", "e1", "assistant", "Answer to the edit.", 40),
        ],
    )
    producer = FakeProducer(completion("Done."))
    task = make_task(threadId = "edited")

    generate(monkeypatch, producer, task = task)

    assert [m.content for m in producer.payload.messages[1:-1]] == [
        "Edited question.",
        "Answer to the edit.",
    ]
    db.request_run(task["id"])
    _task, run = claim()
    answer = Answer(content = "Later.", reasoning = "", model = "m")
    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    prompt_id, _ = db.message_ids_for_run(run["id"])
    assert studio_db.get_chat_message("edited", prompt_id)["parentId"] == "e2"


def _chat_with_photos(thread_id, turns):
    messages = []
    for index, (role, text, photos) in enumerate(turns):
        messages.append(
            {
                "id": f"{thread_id}-{index}",
                "threadId": thread_id,
                "parentId": f"{thread_id}-{index - 1}" if index else None,
                "role": role,
                "content": [{"type": "text", "text": text}] if text else [],
                "attachments": [
                    {
                        "id": name,
                        "type": "image",
                        "name": name,
                        "content": [{"type": "image", "image": _photo_url(name)}],
                        **({"mcpToolOnly": True} if name == "private.jpg" else {}),
                    }
                    for name in photos
                ],
                "createdAt": 10 * (index + 1),
            }
        )
    _chat_with(thread_id, [])
    studio_db.sync_chat_messages(thread_id, messages)
    return make_task(threadId = thread_id)


def _photo_url(name):
    return f"data:image/jpeg;base64,{name.encode().hex()}"


def _shown(message):
    if isinstance(message.content, str):
        return message.content
    names = {_photo_url(name): name for name in ("plan.jpg", *(f"{n}.jpg" for n in range(10)))}
    return [
        part.text if part.type == "text" else names[part.image_url.url] for part in message.content
    ]


def _read_by_the_model(
    monkeypatch,
    task,
    llama = None,
    checkpoint = None,
    npu = None,
):
    from core.inference import npu_backend

    class Captured(Exception):
        pass

    seen = []

    def capture(payload, *args):
        seen.extend((m.role, _shown(m)) for m in payload.messages[1:])
        raise Captured()

    async def no_switch(*args, **kwargs):
        return None

    async def npu_chat(payload, *args):
        capture(payload)

    peeked = npu and SimpleNamespace(is_loaded = True, loaded_context_length = 4096, loaded_model = npu)
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: peeked)
    monkeypatch.setattr(inference_routes, "_npu_chat_completions", npu_chat)
    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", no_switch)
    monkeypatch.setattr(inference_routes, "_monitor_context_length", lambda: 4096)
    monkeypatch.setattr(inference_routes, "_normalize_chat_reasoning_controls", capture)
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_loaded = llama is not None, is_vision = bool(llama), model_identifier = "org/gguf"
        ),
    )
    monkeypatch.setattr(
        inference_routes,
        "_peek_inference_backend",
        lambda: SimpleNamespace(
            active_model_name = checkpoint and "org/model", models = {"org/model": checkpoint}
        ),
    )
    with pytest.raises(Captured):
        generate(monkeypatch, inference_routes.produce_openai_chat_completions, task = task)
    return seen


_SEES = [
    {"llama": True},
    {"checkpoint": {"is_vision": True}},
    {"npu": SimpleNamespace(vision = True, model_path = "org/npu")},
]
_SEES_NOTHING = [
    {"llama": False},
    {"checkpoint": {"is_vision": False}},
    {"npu": SimpleNamespace(vision = False, model_path = "org/npu")},
]


@pytest.mark.parametrize("model", [*_SEES, *_SEES_NOTHING])
@pytest.mark.parametrize("typed", ["This is my pill plan.", ""])
def test_a_run_sees_the_photos_in_its_chat_when_its_model_can(monkeypatch, typed, model):
    answer = "It lists seven days."
    task = _chat_with_photos(
        "plan", [("user", typed, ["plan.jpg", "private.jpg"]), ("assistant", answer, [])]
    )

    read = _read_by_the_model(monkeypatch, task, **model)

    sees = ["plan.jpg", typed] if typed else ["plan.jpg"]
    assert read == [
        ("user", sees if model in _SEES else typed or "[image omitted]"),
        ("assistant", answer),
        ("user", task["prompt"]),
    ]


def test_a_run_gets_the_newest_eight_photos_of_its_chat(monkeypatch):
    names = [f"{index}.jpg" for index in range(10)]
    task = _chat_with_photos(
        "many",
        [
            ("user", "", names[:1]),
            ("assistant", "One.", []),
            ("user", "Three more.", names[1:4]),
            ("assistant", "Four.", []),
            ("user", "", names[4:6]),
            ("user", "And the rest.", names[6:]),
            ("assistant", "Ten.", []),
        ],
    )

    assert _read_by_the_model(monkeypatch, task, llama = True)[:6] == [
        ("user", "[image omitted]"),
        ("assistant", "One."),
        ("user", [*names[2:4], "Three more."]),
        ("assistant", "Four."),
        ("user", ["And the rest.", *names[4:]]),
        ("assistant", "Ten."),
    ]


@pytest.mark.parametrize(
    ("provider_type", "model", "sees"),
    [
        ("openai", "gpt-5-mini", True),
        ("openai", "o3-mini", False),
        ("openai", "gpt-text", False),
        ("openai", "gpt-unlisted", True),
        ("deepseek", "deepseek-flash", True),
        ("deepseek", "deepseek-v4-pro", False),
        ("huggingface", "org/unknown", False),
        ("ollama", "qwen3:0.6b", False),
        ("openai_codex", "unknown", False),
    ],
)
def test_a_connection_gets_the_photos_only_when_it_is_known_to_read_them(
    monkeypatch, provider_type, model, sees
):
    from routes import providers as provider_routes
    from storage import providers_db

    text, pictures = {"input": ["text"]}, {"input": ["text", "image"]}
    catalog = {
        "openai": {"gpt-5-mini": pictures, "gpt-text": text},
        "deepseek": {"deepseek-flash": text},
    }
    monkeypatch.setattr(
        provider_routes, "_model_catalog_cache", {"fetched_at": 0, "providers": catalog}
    )

    config = {
        "id": "conn-1",
        "is_enabled": 1,
        "display_name": "C",
        "provider_type": provider_type,
    }
    monkeypatch.setattr(providers_db, "get_provider", lambda provider_id: config)
    _chat_with_photos("c", [("user", "My plan.", ["plan.jpg"]), ("assistant", "Noted.", [])])
    producer = FakeProducer(completion("Done."))

    generate(
        monkeypatch,
        producer,
        task = make_task(id = "task-2", threadId = "c", model = f"external::conn-1::{model}"),
    )

    assert _shown(producer.payload.messages[1]) == (
        ["plan.jpg", "My plan."] if sees else "My plan."
    )


def test_an_answer_stays_under_the_turns_it_read_when_the_chat_moves_on(monkeypatch):
    make_chat()
    task = make_task(threadId = "chat-1")
    answer = generate(monkeypatch, FakeProducer(completion("Summary.")), task = task)
    assert answer.chat_parent_id == "chat-1-a"
    _chat_with("chat-1", [("chat-1-q2", "chat-1-a", "user", "Sent while it answered.", 30)])
    db.request_run(task["id"])
    _task, run = claim()

    scheduler_module.save_chat(task, run, answer, 1_000, 2_000)

    prompt_id, _ = db.message_ids_for_run(run["id"])
    assert studio_db.get_chat_message("chat-1", prompt_id)["parentId"] == "chat-1-a"


@pytest.fixture
def virtual_desktop(monkeypatch):
    from core.inference.computer_use import backends as cu_backends
    from core.inference.computer_use import policy as cu_policy
    from utils import host_policy

    monkeypatch.setenv(cu_backends.BACKEND_ENV, "virtual")
    cu_backends.reset_backend()
    host_policy._reset_loopback_default_state()
    host_policy.apply_stdio_mcp_loopback_default("127.0.0.1")
    settings = {"enabled": True, "coordinates": "auto", "allowed_apps": [], "blocked_apps": []}
    monkeypatch.setattr(cu_policy, "settings", lambda: settings)
    yield cu_backends.get_backend()
    cu_backends.reset_backend()
    host_policy._reset_loopback_default_state()


COMPUTER = {"tools": ["computer"], "access": "full"}
CODE = ["python", "terminal", "edit_file", "view_image"]


def test_task_tools_full_access_and_computer_are_owner_only(client, virtual_desktop, monkeypatch):
    url = f"/api/scheduled-tasks/{create(client).json()['id']}"
    monkeypatch.setattr(policy, "full_access_permitted", lambda: False)
    assert create(client, access = "full").status_code == 403
    assert create(client, **COMPUTER).status_code == 403
    assert client.patch(url, json = {"access": "full"}).status_code == 403
    assert client.patch(url, json = {"tools": ["computer"]}).status_code == 403
    assert client.patch(url, json = {"tools": ["code"]}).status_code == 200


def test_task_tools_a_computer_task_needs_full_access_and_a_desktop_with_idle_time(
    client, virtual_desktop
):
    from core.inference.computer_use import policy as cu_policy

    listed = client.get("/api/scheduled-tasks").json()
    assert listed["computerUseUnavailable"] == cu_policy.NO_IDLE_TIME
    assert listed["computerUseUnavailableCode"] == "no_idle_time"
    refused = create(client, **COMPUTER)
    assert refused.status_code == 422 and refused.json()["detail"] == cu_policy.NO_IDLE_TIME
    virtual_desktop.user_input(seconds_ago = 600)
    assert client.get("/api/scheduled-tasks").json()["computerUseUnavailable"] is None
    assert create(client, tools = ["computer"]).status_code == 422
    url = f"/api/scheduled-tasks/{create(client, **COMPUTER).json()['id']}"
    assert client.patch(url, json = {"access": "sandboxed"}).status_code == 422
    virtual_desktop.reset()
    assert client.patch(url, json = {"title": "Desktop"}).status_code == 200
    assert client.patch(url, json = {"tools": []}).json()["tools"] == []
    assert client.patch(url, json = {"tools": ["computer"]}).status_code == 422


def _sent(monkeypatch, **task):
    producer = FakeProducer(completion("Done."))
    generate(monkeypatch, producer, task = make_task(**task))
    return producer.payload


def test_run_tools_code_task_runs_sandboxed_unless_it_has_full_access(monkeypatch):
    payload = _sent(monkeypatch, tools = ["code"], sandboxLevel = "low", maxToolCalls = 7)
    assert payload.enabled_tools == CODE and payload.max_tool_calls_per_message == 7
    assert payload.permission_mode == "off" and payload.sandbox_level == "low"
    assert payload.bypass_permissions is False
    assert not inference_routes._confirm_gate_needs_stream(payload)
    full = _sent(monkeypatch, id = "task-2", tools = ["code"], access = "full")
    assert full.permission_mode == "full" and full.bypass_permissions is True
    # Full access without Code or computer use bypasses nothing.
    search = _sent(monkeypatch, id = "task-3", tools = ["web_search"], access = "full")
    assert search.permission_mode == "off" and search.bypass_permissions is False


@pytest.mark.parametrize(
    "skills, offered, subset",
    [
        ("*", True, None),
        (["notes", "mail"], True, frozenset({"notes", "mail"})),
        (None, False, None),
    ],
)
def test_run_tools_skills_offer_read_skill_and_scope_a_list(monkeypatch, skills, offered, subset):
    payload = _sent(monkeypatch, tools = ["web_search"], skills = skills)
    assert ("read_skill" in payload.enabled_tools) is offered
    assert "create_skill" not in payload.enabled_tools
    assert payload._scheduled_skill_names == subset


@pytest.mark.usefixtures("projects_home")
def test_run_tools_work_in_the_folder_chat_opens_for_the_answer(monkeypatch):
    from core.inference.tools import project_session_id

    _project_with("")
    with_project = _sent(monkeypatch, id = "task-p", tools = ["code"], projectId = "proj-1")
    assert with_project.session_id == project_session_id("proj-1")
    gone = _sent(monkeypatch, id = "task-g", tools = ["code"], projectId = "proj-gone")
    assert gone.session_id == db.chat_id_for_run("run-1")
    make_chat()
    assert _sent(monkeypatch, id = "task-c", tools = ["code"], threadId = "chat-1").session_id == "chat-1"


@pytest.mark.usefixtures("projects_home")
@pytest.mark.parametrize("chat_project", [None, "other"])
def test_scheduled_reply_keeps_the_chosen_project_and_each_calls_folder(
    monkeypatch, tmp_path, chat_project
):
    from core.inference.tools import project_session_id

    _project_with("")
    _project_with("", id = "other", name = "Other")
    studio_db.set_chat_project_working_folder("proj-1", str(tmp_path))
    chat = make_chat()
    studio_db.update_chat_thread(chat, {"projectId": chat_project})
    task = make_task(tools = ["code"], projectId = "proj-1", threadId = chat)
    events = []
    for at in (0, 1):
        call = {"tool_name": "python", "tool_call_id": f"call_{at}"}
        result = f'ok\n__FOLDER__:{at}\n__FILES__:[{{"name":"report.txt","size":2}}]'
        events += [dict(call, type = "tool_start"), dict(call, type = "tool_end", result = result)]
    producer = FakeProducer(
        _local_stream(
            *("data: " + json.dumps(event) + "\n\n" for event in events),
            _delta("Saved [report](report.txt)."),
            "data: [DONE]\n\n",
        )
    )
    answer = generate(monkeypatch, producer, task = task)
    assert producer.payload.session_id == project_session_id("proj-1")
    assert scheduler_module.save_chat(task, {"id": "run-1"}, answer, 1000, 2000) == chat
    assert studio_db.get_chat_thread(chat)["projectId"] == chat_project
    reply = studio_db.list_chat_messages(chat)[-1]
    details = reply["metadata"]["responseDetails"]
    assert (details["sessionId"], details["folder"]) == (producer.payload.session_id, 1)
    rows = [part["result"] for part in reply["content"] if part["type"] == "tool-call"]
    assert [row["folder"] for row in rows] == [0, 1]
    assert {row["sessionId"] for row in rows} == {producer.payload.session_id}


@pytest.mark.parametrize(
    "name, result, text, images, files",
    [
        ("terminal", "ok", "ok", [], []),
        (
            "python",
            'ok\n__FILES__:[{"name": "a.png", "size": 1}]\n__IMAGES__:["a.png"]',
            "ok",
            ["a.png"],
            ["a.png"],
        ),
        ("edit_file", "Edited ./a.txt (1 replacement)", "Edited ./a.txt (1 replacement)", [], []),
        (
            "edit_file",
            'Created a.txt\n__FILES__:[{"name": "a.txt"}]',
            "Created a.txt",
            [],
            ["a.txt"],
        ),
    ],
)
def test_run_tools_code_results_are_saved_as_chat_saves_them(name, result, text, images, files):
    row = scheduler_module._tool_result(name, result, "chat-1")
    assert (row["text"], row["images"], row["sessionId"]) == (text, images, "chat-1")
    assert [file["name"] for file in row["files"]] == files and "folder" not in row


def test_run_tools_a_table_is_saved_apart_from_the_text():
    table = {"shape": [1, 1], "index": [""], "columns": ["a"], "dtypes": ["int64"], "rows": []}
    result = f"   a\n0  1\n__TABLE__:{json.dumps(table)}\n__FOLDER__:2\n__FILES__:[]"
    row = scheduler_module._tool_result("python", result, "chat-1")
    assert (row["text"], row["table"], row["folder"]) == ("   a\n0  1", table, 2)


def test_run_tools_a_failed_edit_stays_text():
    failed = "Error: no match\n__FOLDER__:1"
    assert scheduler_module._tool_result("edit_file", failed, "project-p") == "Error: no match"


@pytest.mark.usefixtures("projects_home")
def test_scheduled_reply_falls_back_to_chat_project_when_selection_is_gone(monkeypatch):
    from core.inference.tools import project_session_id

    _project_with("")
    chat = make_chat()
    studio_db.update_chat_thread(chat, {"projectId": "proj-1"})
    sent = _sent(monkeypatch, tools = ["code"], projectId = "gone", threadId = chat)
    assert sent.session_id == project_session_id("proj-1")


@pytest.mark.usefixtures("projects_home")
def test_legacy_task_keeps_chat_folder_until_project_changes(monkeypatch):
    from core.inference.tools import project_session_id

    _project_with("")
    _project_with("", id = "other", name = "Other")
    chat = make_chat()
    task = make_task(tools = ["code"], projectId = "proj-1", threadId = chat)
    # Reopen the schema as it was before project folder routing.
    with db._connect() as conn:
        conn.execute("ALTER TABLE scheduled_tasks DROP COLUMN use_project_folder")
        studio_db._ensure_schema(conn)
    producer = FakeProducer(completion("Done."))
    own_chat = _sent(
        monkeypatch, id = "own", tools = ["code"], projectId = "proj-1", useProjectFolder = False
    )
    assert own_chat.session_id == project_session_id("proj-1")
    edited = db.update_task(task["id"], {"timezone": "Europe/Paris", "projectId": "proj-1"})
    generate(monkeypatch, producer, task = edited)
    assert producer.payload.session_id == chat
    changed = db.update_task(task["id"], {"projectId": "other"})
    generate(monkeypatch, producer, task = changed)
    assert producer.payload.session_id == project_session_id("other")


def test_run_tools_a_run_chat_opens_the_folder_its_tools_wrote(monkeypatch):
    task, run = claim_manual_run(tools = ["code"])
    producer = FakeProducer(completion("Saved [report](report.csv)."))
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    app = SimpleNamespace(state = SimpleNamespace())

    answer = asyncio.run(generate_answer(app, task, run, threading.Event()))
    thread_id = scheduler_module.save_chat(task, run, answer, 1_000, 2_000)

    # Chat resolves a reply's file links in its own folder (sandboxSessionIdFor).
    assert producer.payload.session_id == thread_id


@pytest.mark.parametrize("task", [{"tools": ["code"]}, {"skills": "*"}, COMPUTER])
def test_run_tools_disabled_tools_fail_a_task_that_needs_them(monkeypatch, task):
    from state import tool_policy

    monkeypatch.setattr(tool_policy, "get_tool_policy", lambda: False)
    producer = FakeProducer(completion("unused"))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, producer, task = make_task(**task))
    assert failure.value.code == "tools_disabled" and producer.payload is None


def test_run_tools_time_limit_ends_a_hung_run_and_one_never_admitted(monkeypatch):
    # Long enough for admission on a loaded host: the hung producer must start before the limit.
    monkeypatch.setattr(scheduler_module, "_SECONDS_PER_MINUTE", 1.0)
    hung, cancel_event = FakeProducer(hang = True), threading.Event()
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, hung, task = make_task(maxRunMinutes = 1), cancel_event = cancel_event)
    assert failure.value.code == "time_limit"
    assert cancel_event.is_set() and hung.cancelled

    async def never_admitted(self, cancel_event = None):
        await asyncio.sleep(3600)

    monkeypatch.setattr(llama_keepwarm.InferenceActivityReservation, "start", never_admitted)
    monkeypatch.setattr(scheduler_module, "_SECONDS_PER_MINUTE", 0.05)
    waiting = FakeProducer(completion("unused"))
    with pytest.raises(RunFailed) as failure:
        generate(monkeypatch, waiting, task = make_task(id = "task-2", maxRunMinutes = 1))
    assert failure.value.code == "time_limit" and waiting.payload is None


def test_run_tools_computer_task_runs_only_on_a_desktop_neither_user_nor_chat_is_using(
    monkeypatch, virtual_desktop
):
    import time

    from core.inference.computer_use import policy as cu_policy

    producer = FakeProducer(completion("Done."))

    def run(task_id):
        return generate(monkeypatch, producer, task = make_task(id = task_id, **COMPUTER))

    with pytest.raises(RunFailed) as unknown:
        run("task-1")
    assert unknown.value.code == "computer_no_idle_time"
    assert unknown.value.message == cu_policy.NO_IDLE_TIME
    virtual_desktop.user_input(seconds_ago = 60)
    with pytest.raises(RunFailed) as typing:
        run("task-2")
    assert typing.value.code == "computer_busy"
    virtual_desktop.user_input(seconds_ago = 600)
    monkeypatch.setattr(virtual_desktop, "last_chat_input_at", time.time() - 60)
    with pytest.raises(RunFailed) as chatting:
        run("task-3")
    assert chatting.value.code == "computer_busy" and producer.payload is None
    monkeypatch.setattr(virtual_desktop, "last_chat_input_at", 0.0)
    monkeypatch.setattr(virtual_desktop, "last_synthetic_input_at", time.time() - 60)
    run("task-4")
    assert producer.payload.enabled_tools == ["computer"]
    assert producer.payload.bypass_permissions is True


def test_run_tools_list_survives_a_stored_skill_list_the_request_rule_refuses(client):
    make_task(id = "task-old", skills = [])
    response = client.get("/api/scheduled-tasks")
    assert response.status_code == 200
    assert [task["skills"] for task in response.json()["tasks"] if task["id"] == "task-old"] == [[]]


def test_a_decoded_object_arguments_delta_does_not_fail_the_run():
    from routes.inference import _collect_chat_completion

    call = {
        "index": 0,
        "id": "call_0",
        "function": {"name": "web_search", "arguments": {"query": "x"}},
    }
    events = [
        {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]},
        {"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": "stop"}]},
    ]
    steps = scheduler_module._ToolSteps()

    async def lines():
        for event in events:
            yield "data: " + json.dumps(event)

    reply = asyncio.run(_collect_chat_completion(steps.relay(lines()), "m"))
    assert json.loads(reply.body)["choices"][0]["message"]["content"] == "Done."


def test_a_fit_that_only_left_out_thoughts_does_not_rename_the_policy_of_the_cut():
    merge = scheduler_module._merge_truncation
    rolling = {"dropped_messages": 2, "boundary_messages": 2, "fits": True}
    reset = {**rolling, "checkpoint": True}
    thoughts = {**reset, "dropped_messages": 0}
    assert "checkpoint" not in merge(rolling, thoughts)
    assert "checkpoint" not in merge(thoughts, rolling)
    assert merge(reset, thoughts)["checkpoint"] is True
    assert merge(thoughts, thoughts)["checkpoint"] is True


def test_scheduled_chat_keeps_reported_usage_separate_from_active_context(monkeypatch):
    from storage.profile_stats_db import compute_profile_stats, export_usage_csv

    _serving_llama(monkeypatch, reasoning = False)
    usage = {
        "prompt_tokens": 95,
        "completion_tokens": 5,
        "total_tokens": 100,
        "context_tokens": 80,
        "cache_creation_input_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 30},
    }
    task, run = claim_manual_run()
    final = {"choices": [], "usage": usage}
    stream = _local_stream(
        _delta("Done."), "data: " + json.dumps(final) + "\n\n", "data: [DONE]\n\n"
    )
    answer = generate(monkeypatch, FakeProducer(stream), task)
    thread_id = scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    metadata = studio_db.list_chat_messages(thread_id)[1]["metadata"]
    assert metadata["contextUsage"] == {
        "promptTokens": 95,
        "completionTokens": 5,
        "totalTokens": 100,
        "contextTokens": 80,
        "cachedTokens": 30,
        "cacheWriteTokens": 10,
        "modelId": answer.model,
    }
    assert compute_profile_stats()["totals"]["totalTokens"] == 100
    _, row = export_usage_csv().splitlines()
    assert row.endswith(f",chat,{answer.model},95,5,100,30")


def test_scheduled_chat_counts_the_prompts_of_earlier_tool_passes(monkeypatch):
    from storage.profile_stats_db import compute_profile_stats

    _serving_llama(monkeypatch, reasoning = False)
    usage = {
        "prompt_tokens": 140,
        "completion_tokens": 40,
        "total_tokens": 180,
        "context_tokens": 150,
        "prompt_tokens_details": {"cached_tokens": 20},
        "prior_tool_prompts": {"input": 100, "cached": 50},
    }
    task, run = claim_manual_run()
    final = {"choices": [], "usage": usage}
    stream = _local_stream(
        _delta("Done."), "data: " + json.dumps(final) + "\n\n", "data: [DONE]\n\n"
    )
    answer = generate(monkeypatch, FakeProducer(stream), task)
    thread_id = scheduler_module.save_chat(task, run, answer, 1_000, 2_000)
    saved = studio_db.list_chat_messages(thread_id)[1]["metadata"]["contextUsage"]
    assert (saved["promptTokens"], saved["contextTokens"]) == (140, 150)
    totals = compute_profile_stats()["totals"]
    assert (totals["totalTokens"], totals["promptTokens"]) == (280, 240)
