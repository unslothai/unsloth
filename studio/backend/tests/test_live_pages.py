# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auth.authentication import get_current_subject
from routes import chat_history
from storage import studio_db

HEX_KEY = "0123456789abcdef01234567"
PAGE_KEY = f"{HEX_KEY}-2"
PAGE_TEXT = "page score: café / 日本語"


def _reset_studio_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())


def _thread(thread_id = "thread-1"):
    return {
        "id": thread_id,
        "title": "Test Chat",
        "modelType": "base",
        "modelId": "test-model",
        "archived": False,
        "createdAt": 1_700_000_000_000,
    }


def _message(
    message_id,
    thread_id = "thread-1",
    created_at = 1,
):
    return {
        "id": message_id,
        "threadId": thread_id,
        "parentId": None,
        "role": "assistant",
        "content": [{"type": "text", "text": message_id}],
        "createdAt": created_at,
    }


def _chat_with_message(message_id = "m1", thread_id = "thread-1"):
    studio_db.upsert_chat_thread(_thread(thread_id))
    studio_db.sync_chat_messages(thread_id, [_message(message_id, thread_id)])


def _live_page_rows():
    conn = studio_db.get_connection()
    try:
        return conn.execute("SELECT COUNT(*) FROM live_pages").fetchone()[0]
    finally:
        conn.close()


def _data_of_size(total):
    """A data map whose stored JSON is `total` bytes, filled with 3-byte characters."""
    filler = total - len(studio_db.encode_live_page_data({"t": ""}).encode("utf-8"))
    return {"t": "日" * (filler // 3) + "a" * (filler % 3)}


@pytest.fixture
def client(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def test_saving_the_start_mark_keeps_the_height_and_data(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    _chat_with_message()
    studio_db.save_live_page("thread-1", "m1", PAGE_KEY, {"height": 300, "data": {"a": "1"}})
    saved = studio_db.save_live_page("thread-1", "m1", PAGE_KEY, {"startMark": True})
    assert saved["startMark"] is True
    assert saved["height"] == 300
    assert saved["data"] == {"a": "1"}


def test_saving_progress_leaves_the_chat_history_revision_unchanged(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    _chat_with_message()
    before = studio_db.get_chat_history_revisions(["thread-1"])
    studio_db.save_live_page("thread-1", "m1", PAGE_KEY, {"height": 300, "data": {"a": "1"}})
    assert studio_db.get_chat_history_revisions(["thread-1"]) == before


def test_fork_copies_live_pages_with_their_start_marks(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    _chat_with_message("m1", "src")
    studio_db.save_live_page(
        "src", "m1", PAGE_KEY, {"startMark": True, "height": 240, "data": {"score": PAGE_TEXT}}
    )
    studio_db.fork_chat_thread(
        source_thread_id = "src",
        branch_message_id = "m1",
        new_thread_id = "fork-1",
        created_at = 99,
        id_factory = lambda: "copy-1",
    )
    [page] = studio_db.list_live_pages("fork-1")
    assert page["messageId"] == "copy-1"
    assert page["pageKey"] == PAGE_KEY
    assert page["startMark"] is True
    assert page["height"] == 240
    assert page["data"] == {"score": PAGE_TEXT}


def test_deleting_a_message_deletes_its_live_pages(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    _chat_with_message("m1")
    studio_db.save_live_page("thread-1", "m1", PAGE_KEY, {"height": 300})
    studio_db.sync_chat_messages("thread-1", [_message("m2", created_at = 2)], prune_missing = True)
    assert _live_page_rows() == 0


def test_chat_export_holds_no_live_page_data(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    _chat_with_message()
    studio_db.save_live_page("thread-1", "m1", PAGE_KEY, {"data": {"score": PAGE_TEXT}})
    projects, threads, messages = studio_db.build_chat_history_export()
    assert [message["id"] for message in messages] == ["m1"]
    assert PAGE_TEXT not in json.dumps([projects, threads, messages], ensure_ascii = False)


def test_put_to_a_message_of_another_chat_is_404(client):
    _chat_with_message("m1", "thread-1")
    _chat_with_message("m2", "thread-2")
    response = client.put(
        f"/api/chat/threads/thread-2/messages/m1/live-pages/{PAGE_KEY}",
        json = {"height": 300},
    )
    assert response.status_code == 404


def test_put_data_just_over_the_limit_is_413_and_saves_nothing(client):
    _chat_with_message()
    data = _data_of_size(20_481)
    assert len(studio_db.encode_live_page_data(data).encode("utf-8")) == 20_481
    response = client.put(
        f"/api/chat/threads/thread-1/messages/m1/live-pages/{PAGE_KEY}", json = {"data": data}
    )
    assert response.status_code == 413
    assert _live_page_rows() == 0


@pytest.mark.parametrize("data", [{"name": "\ud83d"}, {"\ud83d": "name"}])
def test_put_half_an_emoji_is_422_and_saves_nothing(client, data):
    _chat_with_message()
    response = client.put(
        f"/api/chat/threads/thread-1/messages/m1/live-pages/{PAGE_KEY}",
        content = json.dumps({"data": data}),
        headers = {"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert _live_page_rows() == 0


@pytest.mark.parametrize("page_key", ["UPPER", "x" * 33, "under_score"])
def test_put_a_bad_page_key_is_422(client, page_key):
    _chat_with_message()
    response = client.put(
        f"/api/chat/threads/thread-1/messages/m1/live-pages/{page_key}",
        json = {"height": 300},
    )
    assert response.status_code == 422
