# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest

from core.inference.chat_generation_runs import ChatGenerationLeaseSweeper
from state import run_subscribers
from storage import chat_generation_runs_db as runs_db
from storage import studio_db
from utils.account_context import OWNER_ACCOUNT_ID
from utils.paths import studio_db_path

_CHUNKS = 25


@pytest.fixture(autouse = True)
def clock(monkeypatch):
    clock = SimpleNamespace(now = 1_700_000_000_000)
    monkeypatch.setattr(runs_db, "now_ms", lambda: clock.now)
    monkeypatch.setattr(runs_db, "_PRUNE_BATCH_EVENTS", 10)
    monkeypatch.setattr(runs_db, "_PRUNE_PAUSE_SECONDS", 0)
    run_subscribers.reset_for_tests()
    yield clock
    run_subscribers.reset_for_tests()


def _start(run_id = "run-1"):
    studio_db.upsert_chat_thread(
        {
            "id": f"thread-{run_id}",
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": f"user-{run_id}",
            "threadId": f"thread-{run_id}",
            "role": "user",
            "content": [{"type": "text", "text": "Hello"}],
            "createdAt": 2,
        }
    )
    runs_db.create_run(
        run_id = run_id,
        owner_subject = "alice",
        thread_id = f"thread-{run_id}",
        user_message_id = f"user-{run_id}",
        assistant_message_id = f"assistant-{run_id}",
        request_payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "Hello"}],
            "research_handoff": {"budgets": {}},
        },
    )
    token = runs_db.get_worker_token(run_id)
    assert runs_db.mark_running(run_id, token)
    runs_db.append_events(
        run_id,
        token,
        [("chunk", {"choices": [{"delta": {"content": f"t{i} "}}]}) for i in range(_CHUNKS)],
    )
    return token


def _finish(run_id = "run-1", status = "completed"):
    runs_db.finish_run(run_id, worker_token = _start(run_id), status = status, finish_reason = "stop")


def _save_reply(run_id = "run-1"):
    message = studio_db.get_chat_message(f"thread-{run_id}", f"assistant-{run_id}")
    message["content"] = [{"type": "text", "text": "".join(f"t{i} " for i in range(_CHUNKS))}]
    message["metadata"].update(
        generationSeq = runs_db.get_run(run_id)["lastEventSeq"], generationSettled = True
    )
    studio_db.upsert_chat_message(message)


def _prune(should_stop = lambda: False):
    runs_db.prune_saved_runs(lambda _run_id: False, should_stop)


def _chunks(run_id = "run-1"):
    return [e for e in runs_db.list_events(run_id) if e["type"] == "chunk"]


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_a_saved_reply_drops_its_chunks_and_still_ends_for_a_late_client(clock, status):
    _finish(status = status)
    _save_reply()
    before = runs_db.get_run("run-1")
    saved = studio_db.get_chat_message("thread-run-1", "assistant-run-1")

    clock.now += runs_db._PRUNE_AFTER_MS - 1
    _prune()
    assert len(_chunks()) == _CHUNKS

    clock.now += 1
    _prune()
    late = runs_db.list_events("run-1", after = 7)
    assert [(e["seq"], e["type"]) for e in late] == [(before["lastEventSeq"], f"run.{status}")]
    assert [e["type"] for e in runs_db.list_events("run-1")][:2] == ["run.created", "run.started"]
    after = runs_db.get_run("run-1")
    assert after["requestPayload"] == {"model": "m", "research_handoff": {"budgets": {}}}
    assert {**after, "requestPayload": None} == {**before, "requestPayload": None}
    assert studio_db.get_chat_message("thread-run-1", "assistant-run-1") == saved


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "running"])
def test_a_reply_no_client_has_saved_keeps_everything(clock, status):
    if status == "running":
        _start()
    else:
        _finish(status = status)
    before = runs_db.get_run("run-1"), runs_db.list_events("run-1")
    clock.now += 365 * 24 * runs_db._PRUNE_AFTER_MS
    _prune()
    assert (runs_db.get_run("run-1"), runs_db.list_events("run-1")) == before


def test_a_reply_that_failed_before_its_first_token_drops_the_sent_messages(clock, monkeypatch):
    monkeypatch.setattr(runs_db, "append_events", lambda *args: [])
    _finish(status = "failed")
    _save_reply()
    clock.now += runs_db._PRUNE_AFTER_MS
    _prune()
    assert "messages" not in runs_db.get_run("run-1")["requestPayload"]


def test_a_run_a_client_is_following_is_left_for_a_later_sweep(clock):
    _finish()
    _save_reply()
    clock.now += runs_db._PRUNE_AFTER_MS
    sweeper = ChatGenerationLeaseSweeper(SimpleNamespace(state = SimpleNamespace()))
    run_subscribers.mark_subscriber_seen("run-1", "tab", OWNER_ACCOUNT_ID)
    asyncio.run(sweeper.prune_once())
    assert len(_chunks()) == _CHUNKS
    run_subscribers.subscriber_departed("run-1", "tab", OWNER_ACCOUNT_ID)
    asyncio.run(sweeper.prune_once())
    assert _chunks() == []


def test_a_sweep_that_runs_out_of_time_continues_in_the_next(clock):
    _finish()
    _save_reply()
    clock.now += runs_db._PRUNE_AFTER_MS
    checks = iter([False, False, True])
    _prune(lambda: next(checks))
    left = [e["seq"] for e in _chunks()]
    assert left == list(range(3, 3 + len(left))) and 0 < len(left) < _CHUNKS
    _prune()
    assert _chunks() == []


def test_later_sweeps_do_not_go_over_the_part_already_removed(clock):
    _finish()
    _save_reply()
    clock.now += runs_db._PRUNE_AFTER_MS
    # Every sweep has time for one batch only.
    for _ in range(3):
        checks = iter([False])
        _prune(lambda: next(checks, True))
    assert _chunks() == []


def test_space_is_given_back_once_the_work_that_put_it_off_ends(clock):
    path = studio_db_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.close()
    _finish("old")
    _save_reply("old")
    conn = sqlite3.connect(path)
    conn.execute("UPDATE chat_generation_requests SET request_json=hex(zeroblob(6000000))")
    conn.commit()
    conn.close()
    clock.now += runs_db._PRUNE_AFTER_MS
    token = _start("busy")
    _prune()
    assert path.stat().st_size > 10_000_000
    runs_db.finish_run("busy", worker_token = token, status = "completed", finish_reason = "stop")
    _prune()
    assert path.stat().st_size < 5_000_000


def test_a_database_from_an_older_version_shrinks(clock, monkeypatch):
    path = studio_db_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.close()
    _finish("old")
    _finish("unsaved")
    _save_reply("old")
    conn = sqlite3.connect(path)
    conn.execute("DELETE FROM chat_generation_requests")
    conn.execute(
        """UPDATE chat_generation_runs SET request_json='{"model":"m","messages":["'
           || hex(zeroblob(6000000)) || '"]}'"""
    )
    conn.commit()
    conn.close()
    assert len(runs_db.get_run("unsaved")["requestPayload"]["messages"]) == 1
    clock.now += runs_db._PRUNE_AFTER_MS

    # Large: it waits until half an hour of sweeps saw no chat change.
    uptime = SimpleNamespace(now = 0.0)
    monkeypatch.setattr(
        runs_db, "time", SimpleNamespace(monotonic = lambda: uptime.now, sleep = lambda _s: None)
    )

    def sweep(minutes):
        for _ in range(minutes):
            uptime.now += 60
            _prune()

    monkeypatch.setattr(runs_db, "_PRUNE_MAX_REWRITE_BYTES", 1_000_000)
    _prune()
    assert runs_db.get_run("old")["requestPayload"] == {"model": "m"}
    assert len(runs_db.get_run("unsaved")["requestPayload"]["messages"]) == 1
    assert path.stat().st_size > 20_000_000
    sweep(29)
    # Written by a browser whose clock is a day behind.
    studio_db.upsert_chat_thread(
        {
            "id": "thread-new",
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "createdAt": clock.now - 24 * 60 * 60 * 1000,
        }
    )
    sweep(30)
    assert path.stat().st_size > 20_000_000
    # The computer slept, or the server's clock was set forward.
    uptime.now += 24 * 60 * 60
    clock.now += 24 * 60 * 60 * 1000
    studio_db.update_chat_thread("thread-new", {"title": "Renamed"})
    sweep(1)
    uptime.now += 24 * 60 * 60
    sweep(27)
    assert path.stat().st_size > 20_000_000
    limit = runs_db._PRUNE_MAX_UNUSED_REWRITE_BYTES
    monkeypatch.setattr(runs_db, "_PRUNE_MAX_UNUSED_REWRITE_BYTES", 1_000_000)
    sweep(5)
    assert path.stat().st_size > 20_000_000
    monkeypatch.setattr(runs_db, "_PRUNE_MAX_UNUSED_REWRITE_BYTES", limit)
    sweep(1)
    assert path.stat().st_size < 15_000_000
