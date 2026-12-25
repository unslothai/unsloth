# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from routes import chat_generation_runs as run_routes
from storage import chat_generation_runs_db as runs_db
from storage import studio_db


@pytest.fixture
def running_run():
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
    history = [{"role": "user", "content": "x" * 2000} for _ in range(20)]
    runs_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        request_payload = {"model": "local", "messages": history, "stream": True},
    )
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token) is True
    return token


async def _stream(after = 0):
    response = await run_routes.chat_generation_events(
        "run-1",
        SimpleNamespace(is_disconnected = AsyncMock(return_value = False)),
        after = after,
        last_event_id = None,
        current_subject = "alice",
    )
    raw = ""
    async for part in response.body_iterator:
        raw += part.decode() if isinstance(part, bytes) else part
    return raw


def test_chunk_only_batches_do_not_parse_the_request(running_run, monkeypatch):
    for i in range(5):
        runs_db.append_events("run-1", running_run, [("chunk", {"delta": f"t{i}"})])
    runs_db.finish_run("run-1", worker_token = running_run, status = "completed", finish_reason = "stop")
    original_list = runs_db.list_events
    monkeypatch.setattr(
        runs_db,
        "list_events",
        lambda run_id, after = 0, limit = 1000, **kwargs: original_list(run_id, after, 1, **kwargs),
    )
    full_reads = []
    original_get = runs_db.get_run
    monkeypatch.setattr(
        runs_db, "get_run", lambda *a, **k: full_reads.append(a) or original_get(*a, **k)
    )

    raw = asyncio.run(_stream())

    frames = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
    assert [frame["type"] for frame in frames] == ["run.created", "run.started"] + ["chunk"] * 5 + [
        "run.completed"
    ]
    for frame in frames:
        if frame["type"] == "chunk":
            assert "run" not in frame
        else:
            assert frame["run"]["requestPayload"]["messages"] == []
    # Ownership and opening checks read only the state; each run-event batch (3) reads the run once.
    assert len(full_reads) == 3


def test_a_streamed_batch_does_not_touch_the_messages_sent_to_the_model(running_run):
    conn = runs_db._connect()
    try:
        row = conn.execute("SELECT request_json FROM chat_generation_runs").fetchone()
        assert row["request_json"] == '{"model":"local","stream":true}'
    finally:
        conn.close()
    worker_run, _owner, _token = runs_db.get_worker_run("run-1")
    for run in (runs_db.get_run("run-1"), runs_db.list_active("thread-1")[0], worker_run):
        assert len(run["requestPayload"]["messages"]) == 20


def test_a_run_from_an_older_version_keeps_its_whole_request(running_run):
    conn = runs_db._connect()
    try:
        whole = '{"messages":[{"role":"user","content":"old"}],"model":"local"}'
        conn.execute("DELETE FROM chat_generation_requests")
        conn.execute("UPDATE chat_generation_runs SET request_json=?", (whole,))
        conn.commit()
    finally:
        conn.close()
    assert runs_db.get_run("run-1")["requestPayload"] == json.loads(whole)
    answer = run_routes.get_chat_generation_run("run-1", "alice")
    assert answer["requestPayload"] == {"messages": [], "model": "local"}


_CONTINUED = [
    {"role": "user", "content": "m0"},
    {"role": "assistant", "content": "m1"},
    {"role": "user", "content": "m2"},
    {"role": "assistant", "content": "half a re"},
]


@pytest.mark.parametrize(
    "stored, shown",
    [
        ({"model": "m", "messages": _CONTINUED, "max_tokens": 7}, _CONTINUED[-1:]),
        ({"model": "m", "messages": _CONTINUED[:3]}, []),
        ({"model": "m", "messages": []}, []),
        (
            {"messages": _CONTINUED, "x": float("inf"), "t": 'é😀 "q"\n\u2028', "n": 2**70},
            _CONTINUED[-1:],
        ),
        ({"messages": ["odd"]}, []),
        ({"messages": "odd"}, "odd"),
        ({"model": "m"}, None),
        ("not json", None),
    ],
)
def test_an_answer_carries_only_a_reply_being_continued(running_run, stored, shown):
    conn = runs_db._connect()
    try:
        text = stored if isinstance(stored, str) else json.dumps(stored, ensure_ascii = False)
        conn.execute("UPDATE chat_generation_requests SET request_json=?", (text,))
        conn.commit()
    finally:
        conn.close()

    def expected():
        run = runs_db.get_run("run-1")
        if shown is not None:
            run["requestPayload"]["messages"] = shown
        return run

    assert run_routes.active_chat_generation_runs("thread-1", "alice") == {"runs": [expected()]}
    assert run_routes.get_chat_generation_run("run-1", "alice") == expected()
    runs_db.append_events("run-1", running_run, [("tool.status", {"name": "web"})])
    runs_db.finish_run("run-1", worker_token = running_run, status = "completed", finish_reason = "stop")
    raw = asyncio.run(_stream())
    frames = [line[6:] for line in raw.split("\n") if line.startswith("data: ")]
    for event, frame in zip(runs_db.list_events("run-1"), frames, strict = True):
        data = {key: event[key] for key in ("seq", "type", "payload", "createdAt")}
        data["run"] = expected()
        assert frame == json.dumps(data, ensure_ascii = False, separators = (",", ":"))
    # What is stored, and so what the run sends to the model, keeps the whole history.
    if isinstance(stored, dict):
        assert runs_db.get_run("run-1")["requestPayload"] == stored


def test_create_and_cancel_answer_without_the_history(running_run):
    runs_db.finish_run("run-1", worker_token = running_run, status = "completed")
    request = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace()), headers = {})
    payload = run_routes.CreateChatGenerationRun(
        runId = "run-2",
        threadId = "thread-1",
        userMessageId = "user-1",
        assistantMessageId = "assistant-2",
        requestPayload = {"model": "local", "messages": _CONTINUED},
    )

    def create():
        return asyncio.run(run_routes.create_chat_generation_run(payload, request, "alice"))

    created, retried = create(), create()
    assert (created["created"], retried["created"]) == (True, False)
    cancelled = run_routes.cancel_chat_generation_run("run-2", request, "alice")
    assert cancelled["cancelRequested"] is True
    for answer in (created, retried, cancelled):
        assert answer["requestPayload"]["messages"] == _CONTINUED[-1:]
        assert answer["requestPayload"]["model"] == "local"
    # The model gets what is stored.
    sent = runs_db.get_worker_run("run-2")[0]["requestPayload"]["messages"]
    assert [message["content"] for message in sent] == [m["content"] for m in _CONTINUED]


def test_caught_up_wait_reads_events_twice(running_run, monkeypatch):
    calls = []
    original_list = runs_db.list_events
    monkeypatch.setattr(
        runs_db, "list_events", lambda *a, **k: calls.append(a) or original_list(*a, **k)
    )
    cursor = int(runs_db.get_run("run-1")["lastEventSeq"])
    timer = threading.Timer(
        0.3, lambda: runs_db.append_events("run-1", running_run, [("chunk", {"delta": "a"})])
    )
    timer.start()
    try:
        events = runs_db.wait_for_events("run-1", cursor, 10)
    finally:
        timer.cancel()
    assert [event["payload"] for event in events] == [{"delta": "a"}]
    assert len(calls) == 2


def test_commit_between_read_and_wait_is_not_missed(running_run, monkeypatch):
    cursor = int(runs_db.get_run("run-1")["lastEventSeq"])
    original_list = runs_db.list_events
    state = {"first": True}

    def racing_list(*args, **kwargs):
        events = original_list(*args, **kwargs)
        if state["first"]:
            state["first"] = False
            # Lands after the unlocked read saw nothing and before the waiter takes the lock.
            runs_db.append_events("run-1", running_run, [("chunk", {"delta": "late"})])
        return events

    monkeypatch.setattr(runs_db, "list_events", racing_list)
    started = time.monotonic()
    events = runs_db.wait_for_events("run-1", cursor, 10)
    assert [event["payload"] for event in events] == [{"delta": "late"}]
    assert time.monotonic() - started < 5


def test_concurrent_followers_never_miss_a_commit(running_run, monkeypatch):
    # Widens the window between each unlocked read and the lock, so commits keep landing inside it.
    original_list = runs_db.list_events
    rng_lock = threading.Lock()
    rng = random.Random(0)

    def slow_list(*args, **kwargs):
        events = original_list(*args, **kwargs)
        with rng_lock:
            delay = rng.random() * 0.002
        time.sleep(delay)
        return events

    monkeypatch.setattr(runs_db, "list_events", slow_list)
    total = 150
    start = int(runs_db.get_run("run-1")["lastEventSeq"])
    stalls = []
    seen = {}

    def follower(name):
        cursor = start
        received = []
        while len(received) < total:
            began = time.monotonic()
            events = runs_db.wait_for_events("run-1", cursor, 30)
            if time.monotonic() - began > 5:
                stalls.append(name)
                return
            for event in events:
                cursor = int(event["seq"])
                received.append(event["payload"]["delta"])
        seen[name] = received

    threads = [threading.Thread(target = follower, args = (i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for i in range(total):
        runs_db.append_events("run-1", running_run, [("chunk", {"delta": str(i)})])
        time.sleep(rng.random() * 0.003)
    for thread in threads:
        thread.join(60)
    assert not stalls
    assert all(not thread.is_alive() for thread in threads)
    assert seen == {i: [str(n) for n in range(total)] for i in range(6)}
