# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from core.inference import chat_generation_runs as generation_runs
from routes import inference
from storage import chat_generation_runs_db as runs_db
from storage import studio_db


def _chunk(text):
    return {"choices": [{"delta": {"content": text}}]}


@pytest.fixture
def run():
    studio_db.upsert_chat_thread(
        {"id": "thread-1", "title": "Chat", "modelType": "base", "modelId": "local", "createdAt": 1}
    )
    studio_db.upsert_chat_message(
        {
            "id": "user-1",
            "threadId": "thread-1",
            "role": "user",
            "content": [{"type": "text", "text": "Hello"}],
            "createdAt": 2,
        }
    )
    runs_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        request_payload = {"model": "local", "messages": [], "stream": True},
    )
    token = runs_db.get_worker_token("run-1")
    yield token
    for live in list(runs_db._LIVE.get("run-1", {}).values()):
        live.close()


@pytest.fixture
def live(run):
    assert runs_db.mark_running("run-1", run) is True
    return runs_db.open_live_run("run-1", run)


def _stored():
    conn = studio_db.get_connection()
    try:
        return [
            (row["seq"], row["event_type"])
            for row in conn.execute(
                "SELECT seq, event_type FROM chat_generation_events WHERE run_id='run-1' ORDER BY seq"
            )
        ]
    finally:
        conn.close()


def _texts(events):
    return [e["payload"]["choices"][0]["delta"]["content"] for e in events if e["type"] == "chunk"]


def test_shown_text_is_read_before_it_is_written(live):
    before = _stored()
    assert live.publish([("chunk", _chunk("a")), ("chunk", _chunk("b"))])
    assert _stored() == before
    for raw in (False, True):
        events = runs_db.list_events("run-1", raw = raw)
        assert [e["seq"] for e in events] == [1, 2, 3, 4]
        assert [e["seq"] for e in runs_db.list_events("run-1", 3, raw = raw)] == [4]
        assert len(runs_db.list_events("run-1", 0, 3, raw = raw)) == 3
        assert len(runs_db.list_events("run-1", 2, 1, raw = raw)) == 1
    assert _texts(runs_db.list_events("run-1")) == ["a", "b"]
    assert runs_db.get_run_state("run-1")["lastEventSeq"] == 4
    assert runs_db.get_run("run-1")["lastEventSeq"] == 4
    assert runs_db.list_active("thread-1")[0]["lastEventSeq"] == 4

    runs_db.flush_events("run-1")
    assert [seq for seq, _type in _stored()] == [1, 2, 3, 4]
    assert not live.rows
    assert _texts(runs_db.list_events("run-1")) == ["a", "b"]
    assert runs_db.get_progress("run-1")[1] == 2


def test_stop_and_the_end_write_the_shown_text_first(live, run):
    live.publish([("chunk", _chunk("a"))])
    runs_db.request_cancel("run-1")
    assert [kind for _seq, kind in _stored()][-2:] == ["chunk", "run.cancelling"]
    live.publish([("chunk", _chunk("b"))])
    done = runs_db.finish_run(
        "run-1", worker_token = run, status = "cancelled", pending_events = [("chunk", _chunk("c"))]
    )
    assert [kind for _seq, kind in _stored()][-3:] == ["chunk", "chunk", "run.cancelled"]
    assert [seq for seq, _kind in _stored()] == list(range(1, done["lastEventSeq"] + 1))
    assert _texts(runs_db.list_events("run-1")) == ["a", "b", "c"]
    assert not runs_db._LIVE
    assert live.publish([("chunk", _chunk("late"))]) is True
    assert _texts(runs_db.list_events("run-1")) == ["a", "b", "c"]


def test_a_failed_write_loses_nothing_and_numbers_nothing_twice(live, run, monkeypatch):
    live.publish([("chunk", _chunk("a"))])

    def full(*_args, **_kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(runs_db, "_touch_progress_locked", full)
        for write in (
            lambda: runs_db.flush_events("run-1"),
            lambda: runs_db.request_cancel("run-1"),
            lambda: runs_db.finish_run("run-1", worker_token = run, status = "completed"),
        ):
            with pytest.raises(sqlite3.OperationalError):
                write()
    live.publish([("chunk", _chunk("b"))])
    assert [e["seq"] for e in runs_db.list_events("run-1")] == [1, 2, 3, 4]
    runs_db.finish_run("run-1", worker_token = run, status = "completed")
    assert _texts(runs_db.list_events("run-1")) == ["a", "b"]
    assert [seq for seq, _kind in _stored()] == [1, 2, 3, 4, 5]


def test_the_lease_sweep_keeps_the_shown_text(live):
    live.publish([("chunk", _chunk("a"))])
    assert runs_db.reconcile_runs(error = "stuck") == ["run-1"]
    assert [kind for _seq, kind in _stored()][-2:] == ["chunk", "run.failed"]
    assert not runs_db._LIVE


def test_a_page_can_save_text_that_was_not_written_yet(live):
    live.publish([("chunk", _chunk("Hello"))])
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    message = {
        **stored,
        "threadId": "thread-1",
        "content": [{"type": "text", "text": "Hello"}],
        "metadata": {**stored["metadata"], "generationSeq": 3, "generationStatus": "running"},
    }
    studio_db.upsert_chat_message(message)
    assert studio_db.get_chat_message("thread-1", "assistant-1")["content"] == message["content"]
    live.publish([("chunk", _chunk("!"))])
    message["metadata"] = {**message["metadata"], "generationSeq": 4}
    message["content"] = [{"type": "text", "text": "Hello!"}]
    studio_db.sync_chat_messages("thread-1", [message])
    assert studio_db.get_chat_message("thread-1", "assistant-1")["content"] == message["content"]


def test_a_page_save_without_new_text_is_no_progress(live, monkeypatch):
    live.publish([("chunk", _chunk("a"))])
    runs_db.flush_events("run-1")
    later = runs_db.now_ms() + 21 * 60_000
    monkeypatch.setattr(runs_db, "now_ms", lambda: later)
    runs_db.flush_events("run-1")
    assert runs_db.reconcile_runs(stale_after_ms = 1_200_000) == ["run-1"]


def test_a_page_saves_while_the_reply_is_being_written(live, monkeypatch):
    live.publish([("chunk", _chunk("a"))])
    written = runs_db.LiveRun.written
    failures = []

    def page_first(self, seq):
        monkeypatch.setattr(runs_db.LiveRun, "written", written)
        self.publish([("chunk", _chunk("b"))])
        try:
            runs_db.flush_events("run-1")
        except sqlite3.Error as exc:
            failures.append(exc)
        written(self, seq)

    monkeypatch.setattr(runs_db.LiveRun, "written", page_first)
    runs_db.flush_events("run-1")
    assert failures == []
    assert [seq for seq, _kind in _stored()] == [1, 2, 3, 4]
    assert not live.rows


def test_publish_does_not_wait_for_a_stop_that_is_being_written(live):
    held, release = threading.Event(), threading.Event()

    def hold():
        with live.lock:
            held.set()
            release.wait(10)

    holder = threading.Thread(target = hold)
    holder.start()
    assert held.wait(5)
    try:
        assert live.publish([("chunk", _chunk("a"))]) is False
    finally:
        release.set()
        holder.join()
    assert live.publish([("chunk", _chunk("a"))]) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parts", [["Hi ", "\ud83d", "\ude00", " there"], ["Hi \\\ud83d", " there"]]
)
async def test_half_an_emoji_does_not_lose_the_reply(run, monkeypatch, parts):
    """Some providers split an emoji over two chunks; the page joins the halves."""

    extras = (
        {"choices": [{"delta": {"reasoning_content": "cut \ud83d"}}]},
        {"_toolEvent": {"type": "tool_end", "tool_name": "x", "result": "cut \ud83d"}},
    )

    async def body():
        for part in parts:
            yield f"data: {json.dumps(_chunk(part))}\n\n"
        for extra in extras:
            yield f"data: {json.dumps(extra)}\n\n"
        yield "data: [DONE]\n\n"

    async def fake(*_args, **_kwargs):
        return SimpleNamespace(status_code = 200, body_iterator = body())

    monkeypatch.setattr(inference, "produce_openai_chat_completions", fake)
    supervisor = generation_runs.ChatGenerationSupervisor(SimpleNamespace(state = SimpleNamespace()))
    await supervisor._produce("run-1")
    done = runs_db.get_run("run-1")
    assert (done["status"], done["error"]) == ("completed", None)
    for raw in (False, True):
        events = [e for e in runs_db.list_events("run-1", raw = raw) if e["type"] == "chunk"]
        # The page gets the stored text as UTF-8.
        payloads = [json.loads(e["payloadJson"].encode()) if raw else e["payload"] for e in events]
        assert payloads == [*map(_chunk, parts), *extras]


def test_half_an_emoji_in_an_error_or_a_chat_is_stored(live, run):
    done = runs_db.finish_run("run-1", worker_token = run, status = "failed", error = "bad \ud83d")
    assert (done["status"], done["error"]) == ("failed", "bad \ufffd")
    question = {
        "id": "user-2",
        "threadId": "thread-1",
        "role": "user",
        "content": [{"type": "text", "text": "Next"}],
        "createdAt": 3,
    }
    studio_db.upsert_chat_message(question)
    messages = [{"role": "assistant", "content": "cut \ud83d"}, {"role": "user", "content": "Next"}]
    runs_db.create_run(
        run_id = "run-2",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-2",
        assistant_message_id = "assistant-2",
        request_payload = {"model": "local", "messages": messages, "stream": True},
    )
    assert runs_db.mark_running("run-2", runs_db.get_worker_token("run-2"))
    stored = runs_db.get_worker_run("run-2", runs_db.get_worker_token("run-2"))[0]
    assert stored["requestPayload"]["messages"] == messages


@pytest.mark.parametrize("old_row", [False, True])
def test_a_page_can_save_a_reply_with_half_an_emoji_again(live, run, old_row):
    live.publish([("chunk", _chunk("cut \ud83d"))])
    done = runs_db.finish_run("run-1", worker_token = run, status = "completed")
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    message = {
        **stored,
        "threadId": "thread-1",
        "content": [{"type": "text", "text": "cut \ud83d"}],
        "metadata": {
            **stored["metadata"],
            "generationSeq": done["lastEventSeq"],
            "generationStatus": "completed",
            "generationSettled": True,
            "note": "cut \ud83d",
        },
    }
    saved = studio_db.upsert_chat_message(message)
    assert saved["content"] == [{"type": "text", "text": "cut \ufffd"}]
    if old_row:
        conn = studio_db.get_connection()
        try:
            conn.execute(
                "UPDATE chat_messages SET content_json=?, metadata_json=? WHERE id='assistant-1'",
                (json.dumps(message["content"]), json.dumps(message["metadata"])),
            )
            conn.commit()
        finally:
            conn.close()
    for again in (saved, message):
        assert studio_db.upsert_chat_message(again)["content"] == saved["content"]
        studio_db.sync_chat_messages("thread-1", [again])
        assert studio_db.get_chat_message("thread-1", "assistant-1")["content"] == saved["content"]


def test_every_follower_gets_every_event_once_while_writes_and_a_stop_run(live, run):
    count, errors, seen = 1500, [], {}

    def follow(name, pause):
        cursor, got = 0, []
        try:
            while not got or got[-1][1] != "run.cancelled":
                for event in runs_db.wait_for_events("run-1", cursor, 5, True):
                    cursor = event["seq"]
                    got.append((event["seq"], event["type"], event["payloadJson"]))
                time.sleep(pause)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        seen[name] = got

    def flush():
        while not stop.wait(0.003):
            runs_db.flush_events("run-1")

    stop = threading.Event()
    threads = [
        threading.Thread(target = follow, args = args, daemon = True)
        for args in (("page", 0), ("second tab", 0.004), ("phone", 0.03))
    ]
    writer = threading.Thread(target = flush, daemon = True)
    for thread in (*threads, writer):
        thread.start()
    for i in range(count):
        while not live.publish([("chunk", _chunk(f"t{i}"))]):
            time.sleep(0.0005)
        if i == count // 2:
            canceller = threading.Thread(target = runs_db.request_cancel, args = ("run-1",))
            canceller.start()
        if i % 20 == 0:
            time.sleep(0.001)
    canceller.join()
    stop.set()
    writer.join()
    runs_db.finish_run("run-1", worker_token = run, status = "cancelled")
    for thread in threads:
        thread.join(20)
    assert errors == []
    expected = [
        (e["seq"], e["type"], e["payloadJson"])
        for e in runs_db.list_events("run-1", 0, 9999, raw = True)
    ]
    assert [seq for seq, *_rest in expected] == list(range(1, count + 5))
    assert _texts(runs_db.list_events("run-1", 0, 9999)) == [f"t{i}" for i in range(count)]
    for name in ("page", "second tab", "phone"):
        assert seen[name] == expected, name


def test_writes_of_a_reply_reach_the_disk(live, run, monkeypatch):
    levels = []
    original = runs_db._write_events_locked

    def noting(conn, *args):
        levels.append(conn.execute("PRAGMA synchronous").fetchone()[0])
        return original(conn, *args)

    monkeypatch.setattr(runs_db, "_write_events_locked", noting)
    conn = runs_db._connect()
    usual = conn.execute("PRAGMA synchronous").fetchone()[0]
    conn.close()
    live.publish([("chunk", _chunk("a"))])
    runs_db.flush_events("run-1")
    runs_db.finish_run("run-1", worker_token = run, status = "completed")
    assert set(levels) == {2}
    conn = runs_db._connect()
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == usual
    conn.close()


@pytest.mark.asyncio
async def test_a_streaming_reply_writes_once_a_second_and_shows_every_frame(run, monkeypatch):
    monkeypatch.setattr(generation_runs, "_EVENT_FLUSH_SECONDS", 0.5)
    commits, shown = [], []
    original = runs_db.flush_events
    monkeypatch.setattr(
        runs_db, "flush_events", lambda run_id: commits.append(run_id) or original(run_id)
    )
    crashed = {}

    async def body():
        started = time.monotonic()
        for i in range(110):
            yield f"data: {json.dumps(_chunk(f't{i}'))}\n\n"
            await asyncio.sleep(0.02)
        crashed["shown"] = len(_texts(runs_db.list_events("run-1")))
        crashed["stored"] = sum(kind == "chunk" for _seq, kind in _stored())
        crashed["seconds"] = time.monotonic() - started
        await asyncio.sleep(0.8)
        crashed["after a pause"] = sum(kind == "chunk" for _seq, kind in _stored())
        yield "data: [DONE]\n\n"

    async def fake(*_args, **_kwargs):
        return SimpleNamespace(status_code = 200, body_iterator = body())

    monkeypatch.setattr(inference, "produce_openai_chat_completions", fake)

    def follow():
        cursor = 0
        while True:
            events = runs_db.wait_for_events("run-1", cursor, 10, True)
            shown.append(time.monotonic())
            for event in events:
                cursor = event["seq"]
                if event["type"] == "run.completed":
                    return

    follower = threading.Thread(target = follow, daemon = True)
    follower.start()
    supervisor = generation_runs.ChatGenerationSupervisor(SimpleNamespace(state = SimpleNamespace()))
    await supervisor._produce("run-1")
    await asyncio.to_thread(follower.join, 10)
    assert len(commits) <= crashed["seconds"] / 0.5 + 2, (commits, crashed)
    assert len(shown) >= 60, (len(shown), crashed)
    assert crashed["shown"] - crashed["stored"] <= 60, crashed
    assert crashed["after a pause"] == 110, crashed
    assert _texts(runs_db.list_events("run-1")) == [f"t{i}" for i in range(110)]


@pytest.mark.asyncio
async def test_a_reply_that_arrives_in_one_burst_is_kept_whole(run, monkeypatch):
    monkeypatch.setattr(generation_runs, "_MAX_PENDING_EVENTS", 50)
    monkeypatch.setattr(generation_runs, "_EVENT_PUBLISH_SECONDS", 0.05)

    async def body():
        for start, stop in ((0, 1), (1, 121), (121, 151), (151, 181), (181, 200)):
            yield "".join(f"data: {json.dumps(_chunk(f't{i}'))}\n\n" for i in range(start, stop))
        yield "data: [DONE]\n\n"

    async def fake(*_args, **_kwargs):
        return SimpleNamespace(status_code = 200, body_iterator = body())

    monkeypatch.setattr(inference, "produce_openai_chat_completions", fake)
    supervisor = generation_runs.ChatGenerationSupervisor(SimpleNamespace(state = SimpleNamespace()))
    await supervisor._produce("run-1")
    done = runs_db.get_run("run-1")
    assert (done["status"], done["error"]) == ("completed", None)
    assert _texts(runs_db.list_events("run-1")) == [f"t{i}" for i in range(200)]


def test_a_stop_while_the_stream_opens_shares_no_number_with_the_text(run, monkeypatch):
    assert runs_db.mark_running("run-1", run) is True
    stopping, opened, lives = threading.Event(), threading.Event(), []
    commit = runs_db._commit

    def slow_commit(conn, **kwargs):
        stopping.set()
        opened.wait(0.5)
        commit(conn, **kwargs)

    monkeypatch.setattr(runs_db, "_commit", slow_commit)

    def open_live():
        lives.append(runs_db.open_live_run("run-1", run))
        opened.set()

    stop = threading.Thread(target = runs_db.request_cancel, args = ("run-1",))
    stop.start()
    assert stopping.wait(5)
    opener = threading.Thread(target = open_live)
    opener.start()
    stop.join(10)
    opener.join(10)
    assert lives[0].publish([("chunk", _chunk("a"))])
    runs_db.flush_events("run-1")
    assert [kind for _seq, kind in _stored()][-2:] == ["run.cancelling", "chunk"]
    assert _texts(runs_db.list_events("run-1")) == ["a"]


def test_a_stop_from_another_server_on_the_same_home_drops_no_text(live, run):
    live.publish([("chunk", _chunk("a"))])
    runs_db.flush_events("run-1")
    live.publish([("chunk", _chunk("b"))])
    code = "from storage import chat_generation_runs_db as d; print(d.request_cancel('run-1')['status'])"
    other = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, timeout = 120
    )
    assert other.stdout.split()[-1:] == ["cancelling"], other.stderr
    live.publish([("chunk", _chunk("c"))])
    runs_db.flush_events("run-1")
    done = runs_db.finish_run("run-1", worker_token = run, status = "completed")
    assert done["status"] == "cancelled"
    assert _texts(runs_db.list_events("run-1")) == ["a", "b", "c"]
    assert [seq for seq, _kind in _stored()] == list(range(1, done["lastEventSeq"] + 1))
    assert (live.path, "run-1") not in runs_db._RUNNING_HERE
