# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw turns mirrored into Studio chat generation runs: the window follows them live, and the
claw writes each reply into its run's assistant row when the turn ends."""

from __future__ import annotations

import pytest

from storage import chat_generation_runs_db as runs_db
from storage import studio_db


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


def test_a_cancelled_settle_marks_the_reply_incomplete():
    _seed_thread()
    token = _open()
    runs_db.request_cancel("claw-1")
    runs_db.settle_server_run(
        "claw-1",
        worker_token = token,
        status = "cancelled",
        content = [{"type": "text", "text": "Partial"}],
        metadata = {},
        finish_reason = "cancelled",
    )
    meta = studio_db.get_chat_message("thread-1", "assistant-1")["metadata"]
    assert meta["generationStatus"] == "cancelled"
    assert meta["incomplete"] == {"reason": "cancelled"}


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


def test_discard_removes_an_empty_placeholder_and_fails_the_run():
    _seed_thread()
    _open()
    assert runs_db.discard_server_run("claw-1", error = "retrying") is True
    assert studio_db.get_chat_message("thread-1", "assistant-1") is None
    # The run goes with its placeholder, as when Studio deletes a reply.
    assert runs_db.get_run("claw-1") is None


def test_list_server_runs_finds_only_finished_empty_placeholders():
    _seed_thread()
    token = _open("claw-a", "assistant-a")
    runs_db.settle_server_run(
        "claw-a", worker_token = token, status = "completed", content = PARTS, metadata = {}
    )
    _open("claw-b", "assistant-b")
    assert runs_db.list_server_runs("claw-") == []  # b is still running
    runs_db.reconcile_orphaned_runs()
    assert runs_db.list_server_runs("claw-") == ["claw-b"]
    assert runs_db.list_server_runs("other-") == []
    assert runs_db.discard_server_run("claw-b", error = "restart") is True
    assert runs_db.list_server_runs("claw-") == []
