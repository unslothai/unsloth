# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from routes import chat_history
from storage import studio_db

PAGE_KEY = "0123456789abcdef01234567-2"


def _message(message_id, thread_id):
    return {
        "id": message_id,
        "threadId": thread_id,
        "role": "assistant",
        "content": [{"type": "text", "text": message_id}],
        "createdAt": 1,
    }


@pytest.fixture(autouse = True)
def client(tmp_path, monkeypatch):
    """Two chats, "one" with the reply m1 and "two" with the reply m2."""
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    for thread_id, message_id in (("one", "m1"), ("two", "m2")):
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": "Chat",
                "modelType": "base",
                "modelId": "m",
                "archived": False,
                "createdAt": 1,
            }
        )
        studio_db.sync_chat_messages(thread_id, [_message(message_id, thread_id)])
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def test_a_save_keeps_the_other_fields_and_a_fork_copies_them():
    studio_db.save_live_page("one", "m1", PAGE_KEY, {"height": 300, "data": {"a": "日本"}})
    studio_db.save_live_page("one", "m1", PAGE_KEY, {"startMark": True})
    studio_db.fork_chat_thread(
        source_thread_id = "one",
        branch_message_id = "m1",
        new_thread_id = "fork",
        created_at = 99,
        id_factory = lambda: "copy",
    )
    saved = {"pageKey": PAGE_KEY, "startMark": True, "height": 300, "data": {"a": "日本"}}
    assert studio_db.list_live_pages("one") == [{"messageId": "m1", **saved}]
    assert studio_db.list_live_pages("fork") == [{"messageId": "copy", **saved}]


def test_a_late_save_cannot_undo_an_unload_save(client):
    url = f"/api/chat/threads/one/messages/m1/live-pages/{PAGE_KEY}"
    for writer, seq, value in (("a", 2, "10"), ("b", 1, "11"), ("a", 1, "8")):
        response = client.put(
            url, params = {"writer": writer, "seq": seq}, json = {"data": {"hours": value}}
        )
        assert response.status_code == 200
    assert response.json()["data"] == studio_db.list_live_pages("one")[0]["data"] == {"hours": "11"}


def test_deleting_a_message_deletes_its_live_pages():
    studio_db.save_live_page("one", "m1", PAGE_KEY, {"height": 300})
    studio_db.sync_chat_messages("one", [_message("m3", "one")], prune_missing = True)
    with studio_db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM live_pages").fetchone()[0] == 0


@pytest.mark.parametrize(
    "thread_id, data, status", [("two", "7", 404), ("one", "日" * 6_825, 413), ("one", "7", 200)]
)
def test_a_save_needs_its_own_chat_and_at_most_20_kb(client, thread_id, data, status):
    response = client.put(
        f"/api/chat/threads/{thread_id}/messages/m1/live-pages/{PAGE_KEY}",
        json = {"data": {"a": data}},
    )
    assert response.status_code == status
    assert len(studio_db.list_live_pages("one")) == (status == 200)
