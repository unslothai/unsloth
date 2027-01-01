# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from core.claw import engine, live, store
from core.inference.chat_generation_runs import ChatGenerationLeaseSweeper
from core.scheduled_tasks.scheduler import _shown_branch
from storage import chat_generation_runs_db as runs_db
from storage import studio_db

from .test_claw_service import (  # noqa: F401
    _answers,
    _inbound_statuses,
    _sent,
    _settled,
    _start,
    _texts,
    _thread,
    _until,
    _window,
    claw,
    fake,
)


def _branch() -> list[dict]:
    return _shown_branch(studio_db.list_chat_messages(_thread()))


@pytest.mark.asyncio
async def test_a_cancel_of_the_live_run_stops_the_claw_turn(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(live, "CANCEL_CHECK_S", 0.1)
    script.delay = 30
    fake.inject_text("write a long answer")
    assert await _until(lambda: service.lane.mirror is not None)
    run_id = service.lane.mirror.run_id
    assert runs_db.request_cancel(run_id)["status"] == "cancelling"
    assert _texts(await _sent(fake, 0)) == ["[Agent] Stopped."]
    await _settled("done")
    assert runs_db.get_run(run_id)["status"] == "cancelled"
    shown = _branch()[-1]["metadata"]
    assert (shown["generationRunId"], shown["generationStatus"]) == (run_id, "cancelled")
    # Cleared just after the message is marked done.
    assert await _until(lambda: not service.lane.turn_active)


@pytest.mark.asyncio
async def test_a_long_tool_call_keeps_its_lease_and_the_saved_reply_is_protected(claw, monkeypatch):
    service, script, fake = claw
    clock = {"ms": runs_db.now_ms()}
    monkeypatch.setattr(runs_db, "now_ms", lambda: clock["ms"])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic = lambda: clock["ms"] / 1000))
    sweeper = ChatGenerationLeaseSweeper(SimpleNamespace(state = SimpleNamespace()), timeout_s = 45)
    tool_running, tool_done = asyncio.Event(), asyncio.Event()

    async def long_tool_call(app, **kwargs):
        frame = {"tool_name": "terminal", "tool_call_id": "call_0"}
        kwargs["on_event"]({"type": "tool_start", **frame, "arguments": {"command": "make all"}})
        tool_running.set()
        await tool_done.wait()
        kwargs["on_event"]({"type": "tool_end", **frame, "result": "built"})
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
    tool_done.set()
    assert _texts(await _sent(fake, 0)) == ["ok"]
    assert await _until(lambda: runs_db.get_run(run_id)["status"] == "completed")
    reply = _branch()[-1]
    expected = {
        "generationRunId": run_id,
        "generationStatus": "completed",
        "generationSettled": True,
        "serverManaged": True,
        "generationSeq": runs_db.get_run(run_id)["lastEventSeq"],
    }
    assert expected.items() <= reply["metadata"].items()
    assert runs_db.list_events(run_id)[-1]["type"] == "run.completed"
    rebuilt = {**reply, "content": [{"type": "text", "text": "rebuilt by a tab"}]}
    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.upsert_chat_message(rebuilt)
    assert _branch()[-1]["content"] == reply["content"]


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
    assert _inbound_statuses() == ["queued"]
    assert runs_db.reconcile_orphaned_runs() == 1
    assert [m["content"] for m in _branch() if m["role"] == "assistant"] == [[]]
    script.delay = 0
    await _start(service)
    await _settled("done")
    await asyncio.sleep(0.3)
    assert len(script.calls) == 2
    branch = _branch()
    assert [m["role"] for m in branch] == ["user", "assistant"]
    assert branch[-1]["content"][-1]["text"] == "ok"
    assert all(m["content"] for m in studio_db.list_chat_messages(_thread()))
    assert runs_db.get_run(cut) is None
    assert [m["text"] for m in fake.sent if m["method"] == "sendMessage"] == ["ok"]


@pytest.mark.asyncio
async def test_deliveries_fold_into_the_next_owner_message(claw):
    service, script, _fake = claw
    script.reply = _answers("first answer", "second answer")
    await _window(service, "first question")
    await _settled("done")
    reports = [
        ("finding", "price-watch", "job", "The price crossed 100."),
        ("alert", "heartbeat", "heartbeat", "The render failed."),
    ]
    service.conversation.queue_deliveries(
        [
            {
                **dict(zip(("kind", "job", "jobKind", "text"), report)),
                "id": uuid.uuid4().hex,
                "files": [],
                "at": store.now_ms() + n,
            }
            for n, report in enumerate(reports)
        ]
    )
    service.lane.wake.set()
    assert await _until(lambda: sum(e["type"] == "delivery" for e in service.events.recent()) == 2)
    assert [m["role"] for m in _branch()] == ["user", "assistant", "assistant", "assistant"]
    await _window(service, "second question")
    await _settled("done", "done")
    messages = script.calls[-1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "first answer"
    last = messages[3]["content"]
    places = [
        last.index("[While you were away, job price-watch reported"),
        last.index("> The price crossed 100."),
        last.index("the heartbeat raised an alert"),
        last.index("> The render failed."),
        last.index("second question"),
    ]
    assert places[0] == 0 and places == sorted(places)


@pytest.mark.asyncio
async def test_a_reply_that_ends_during_a_write_keeps_what_is_written(claw, monkeypatch):
    service, script, fake = claw
    append, writing = runs_db.append_events, threading.Event()

    def slow(run_id, token, batch):
        if any(event[0] == "chunk" for event in batch):
            writing.set()
            time.sleep(0.5)
        return append(run_id, token, batch)

    async def turn(app, **kwargs):
        frame = {"tool_name": "terminal", "tool_call_id": "call_0"}
        kwargs["on_event"]({"type": "tool_start", **frame, "arguments": {"command": "ls"}})
        kwargs["on_event"]({"type": "tool_end", **frame, "result": "a.txt"})
        assert await _until(writing.is_set)
        return await script(app, **kwargs)

    monkeypatch.setattr(runs_db, "append_events", slow)
    monkeypatch.setattr(engine, "run_turn", turn)
    fake.inject_text("list it")
    assert await _until(lambda: service.lane.mirror is not None)
    run_id = service.lane.mirror.run_id
    assert await _until(lambda: runs_db.get_run(run_id)["status"] == "completed")
    await asyncio.sleep(0.6)
    kinds = [event["type"] for event in runs_db.list_events(run_id)]
    assert kinds.count("chunk") == 2 and kinds[-1] == "run.completed"
