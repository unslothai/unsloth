# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw turns mirrored into Studio chat generation runs."""

from __future__ import annotations

import asyncio
import time
import uuid
from types import SimpleNamespace

import pytest

from core.claw import conversation, engine, live, store
from storage import chat_generation_runs_db as runs_db
from storage import studio_db

from .test_claw_service import (  # noqa: F401
    _inbound_statuses,
    _sent,
    _texts,
    _until,
    _window,
    claw,
    fake,
)


def _seed_thread(thread_id = "thread-1", user_id = "user-1"):
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "Claw",
            "modelType": "base",
            "modelId": "claw",
            "createdAt": 1,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": user_id,
            "threadId": thread_id,
            "role": "user",
            "content": [{"type": "text", "text": "hi"}],
            "createdAt": 2,
        }
    )


def _open(run_id = "claw-1", assistant_id = "assistant-1"):
    runs_db.create_run(
        run_id = run_id,
        owner_subject = "unsloth",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = assistant_id,
        request_payload = {"model": "", "messages": [], "contentWriter": "server"},
    )
    token = runs_db.get_worker_token(run_id)
    assert runs_db.mark_running(run_id, token)
    return token


PARTS = [
    {"type": "reasoning", "text": "Think."},
    {"type": "text", "text": "Hello there."},
]


def test_settle_writes_the_reply_and_finishes_the_run_together():
    _seed_thread()
    token = _open()
    runs_db.append_events(
        "claw-1", token, [("chunk", {"choices": [{"delta": {"content": "Hello"}}]})]
    )
    run = runs_db.settle_server_run(
        "claw-1",
        worker_token = token,
        status = "completed",
        content = PARTS,
        metadata = {"claw": {"turnId": "t1"}},
        finish_reason = "stop",
    )
    assert run["status"] == "completed"
    message = studio_db.get_chat_message("thread-1", "assistant-1")
    assert message["content"] == PARTS
    meta = message["metadata"]
    assert meta["claw"] == {"turnId": "t1"}
    assert meta["generationRunId"] == "claw-1" and meta["generationStatus"] == "completed"
    assert meta["generationSettled"] is True and meta["serverManaged"] is True
    assert meta["generationSeq"] == run["lastEventSeq"]
    events = runs_db.list_events("claw-1")
    assert events[-1]["type"] == "run.completed"
    assert [event["type"] for event in events].count("chunk") == 1


def test_a_settled_reply_refuses_a_different_client_write():
    _seed_thread()
    token = _open()
    runs_db.settle_server_run(
        "claw-1", worker_token = token, status = "completed", content = PARTS, metadata = {}
    )
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    stale = {**stored, "content": [{"type": "text", "text": "rebuilt by a tab"}]}
    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.upsert_chat_message(stale)
    assert studio_db.get_chat_message("thread-1", "assistant-1")["content"] == PARTS


def test_a_run_the_sweeper_settled_still_gets_its_content():
    _seed_thread()
    token = _open()
    assert runs_db.reconcile_runs(error = "stalled", stale_after_ms = -1) == ["claw-1"]
    runs_db.settle_server_run(
        "claw-1", worker_token = token, status = "completed", content = PARTS, metadata = {}
    )
    message = studio_db.get_chat_message("thread-1", "assistant-1")
    assert message["content"] == PARTS
    assert message["metadata"]["generationStatus"] == "failed"
    assert runs_db.get_run("claw-1")["status"] == "failed"


def _branch() -> list[dict]:
    from core.scheduled_tasks.scheduler import _shown_branch
    return _shown_branch(
        studio_db.list_chat_messages(store.get_state(conversation.THREAD_STATE_KEY))
    )


@pytest.mark.asyncio
async def test_a_cancel_of_the_live_run_stops_the_claw_turn(claw, monkeypatch):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from auth.authentication import get_current_subject
    from routes.chat_generation_runs import router

    service, script, fake = claw
    monkeypatch.setattr(live, "CANCEL_CHECK_S", 0.1)
    script.delay = 30
    fake.inject_text("write a long answer")
    assert await _until(lambda: service.lane.mirror is not None)
    run_id = service.lane.mirror.run_id
    app = FastAPI()
    app.include_router(router, prefix = "/api/inference/chat-runs")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    started = time.monotonic()
    async with AsyncClient(transport = ASGITransport(app = app), base_url = "http://t") as api:
        answer = await api.post(f"/api/inference/chat-runs/{run_id}/cancel")
    assert answer.status_code == 200 and answer.json()["status"] == "cancelling"
    out = await _sent(fake, 0, predicate = lambda o: "[claw] Stopped." in _texts(o))
    assert _texts(out) == ["[claw] Stopped."]
    assert time.monotonic() - started < 5
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert runs_db.get_run(run_id)["status"] == "cancelled"
    reply = _branch()[-1]
    assert reply["role"] == "assistant"
    assert reply["metadata"]["generationRunId"] == run_id
    assert reply["metadata"]["generationStatus"] == "cancelled"
    assert not service.lane.turn_active


@pytest.mark.asyncio
async def test_the_lease_is_renewed_across_a_long_tool_call(claw, monkeypatch):
    from core.inference.chat_generation_runs import ChatGenerationLeaseSweeper

    service, script, fake = claw
    clock = {"ms": runs_db.now_ms()}
    monkeypatch.setattr(runs_db, "now_ms", lambda: clock["ms"])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic = lambda: clock["ms"] / 1000))
    sweeper = ChatGenerationLeaseSweeper(SimpleNamespace(state = SimpleNamespace()), timeout_s = 45)
    tool_running, tool_done = asyncio.Event(), asyncio.Event()

    async def long_tool_call(app, **kwargs):
        on_event = kwargs["on_event"]
        frame = {"tool_name": "terminal", "tool_call_id": "call_0"}
        on_event({"type": "tool_start", **frame, "arguments": {"command": "make all"}})
        tool_running.set()
        await tool_done.wait()
        on_event({"type": "tool_end", **frame, "result": "built"})
        return await script(app, **kwargs)

    monkeypatch.setattr(engine, "run_turn", long_tool_call)
    fake.inject_text("build it")
    await asyncio.wait_for(tool_running.wait(), 10)
    run_id = service.lane.mirror.run_id
    await asyncio.sleep(0.2)
    for second in range(2, 92, 2):
        clock["ms"] += 2000
        await asyncio.sleep(0.06)
        if second % 10 == 0:
            assert await sweeper.sweep_once() == [], f"reaped after {second} s"
    assert runs_db.get_run(run_id)["status"] == "running"
    tool_done.set()
    out = await _sent(fake, 0, predicate = lambda o: "ok" in _texts(o))
    assert _texts(out) == ["ok"]
    assert await _until(lambda: runs_db.get_run(run_id)["status"] == "completed")
    assert _branch()[-1]["metadata"]["generationStatus"] == "completed"


@pytest.mark.asyncio
async def test_a_restart_leaves_no_empty_reply_and_answers_once(claw, monkeypatch):
    service, script, fake = claw
    script.delay = 30
    fake.inject_text("question")
    assert await _until(lambda: len(script.calls) == 1)
    cut = service.lane.mirror.run_id
    with monkeypatch.context() as crash:
        crash.setattr(live.RunMirror, "discard_now", lambda self, error: None)
        await service.stop()
    assert _inbound_statuses() == ["running"]
    assert runs_db.reconcile_orphaned_runs() == 1
    empty = [m for m in _branch() if m["role"] == "assistant"]
    assert len(empty) == 1 and not empty[0]["content"]
    script.delay = 0
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(fake, 0, timeout = 20, predicate = lambda o: "ok" in _texts(o))
    assert _texts(out) == ["ok"]
    assert await _until(lambda: _inbound_statuses() == ["done"])
    await asyncio.sleep(0.3)
    assert len(script.calls) == 2
    branch = _branch()
    assert [m["role"] for m in branch] == ["user", "assistant"]
    assert branch[-1]["content"][-1]["text"] == "ok"
    thread = store.get_state(conversation.THREAD_STATE_KEY)
    assert all(not m["content"] == [] for m in studio_db.list_chat_messages(thread))
    assert runs_db.get_run(cut) is None
    assert [m["text"] for m in fake.sent if m["method"] == "sendMessage"] == ["ok"]


@pytest.mark.asyncio
async def test_deliveries_fold_into_the_next_owner_message(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: "first answer"
    await _window(service, "first question")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    now = store.now_ms()
    service.conversation.queue_deliveries(
        [
            {
                "id": uuid.uuid4().hex,
                "kind": "finding",
                "job": "price-watch",
                "jobKind": "job",
                "text": "The price crossed 100.",
                "files": [],
                "at": now,
            },
            {
                "id": uuid.uuid4().hex,
                "kind": "alert",
                "job": "heartbeat",
                "jobKind": "heartbeat",
                "text": "The render failed.",
                "files": [],
                "at": now + 1,
            },
        ]
    )
    service.lane.wake.set()
    assert await _until(lambda: sum(e["type"] == "delivery" for e in service.events.recent()) == 2)
    roles = [m["role"] for m in _branch()]
    assert roles == ["user", "assistant", "assistant", "assistant"]
    script.reply = lambda messages, context, thread: "second answer"
    await _window(service, "second question")
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    messages = script.calls[-1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "first answer"
    last = messages[3]["content"]
    assert last.index("job price-watch reported") < last.index("> The price crossed 100.")
    assert last.index("the heartbeat raised an alert") < last.index("> The render failed.")
    assert last.index("> The render failed.") < last.index("second question")
    assert last.startswith("[While you were away, job price-watch reported")
