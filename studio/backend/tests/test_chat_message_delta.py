# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The delta read (POST .../messages:delta): an answer merged with the rows the reader kept is the
list a full read returns, and only changed rows travel. Plus the tool-result route and the display
view's preview rules (core/chat_display.py)."""

import json
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from auth.authentication import get_current_subject
from core import chat_display
from routes import chat_history
from storage import studio_db

BIG = "\n".join(f"{n:06d} line of tool output" for n in range(5_000))
ODD = 'quote " backslash \\ tab \t nl \n nul \x00   é 漢 \U0001f600'


def _thread(thread_id: str) -> None:
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "archived": False,
            "createdAt": 1_700_000_000_000,
        }
    )


def _rows(thread_id: str) -> list[dict]:
    return [
        {
            "id": "u1",
            "threadId": thread_id,
            "role": "user",
            "content": [{"type": "text", "text": ODD}],
            "createdAt": 1,
        },
        {
            "id": "a1",
            "threadId": thread_id,
            "parentId": "u1",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "ran it"},
                {
                    "type": "tool-call",
                    "toolCallId": "call_1:x",
                    "toolName": "terminal",
                    "args": {"command": "cat log"},
                    "result": BIG,
                },
            ],
            "metadata": {"floats": [0.1, 1e16, -0.0]},
            "createdAt": 2,
        },
        {
            "id": "u2",
            "threadId": thread_id,
            "parentId": "a1",
            "role": "user",
            "content": [{"type": "text", "text": "again"}],
            "attachments": [{"id": "d", "type": "document", "name": "n.txt", "content": []}],
            "createdAt": 3,
        },
    ]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    _thread("chat")
    studio_db.sync_chat_messages("chat", _rows("chat"))
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    with TestClient(app) as client:
        yield client


def _delta(
    client,
    thread_id: str,
    known: dict,
    view = None,
) -> dict:
    body = {"known": known, **({"view": view} if view else {})}
    response = client.post(f"/api/chat/threads/{thread_id}/messages:delta", json = body)
    assert response.status_code == 200, response.text
    return response.json()


def _merge(kept: dict, answer: dict) -> list[dict]:
    fresh = {row["id"]: row for row in answer["messages"]}
    return [fresh[i] if i in fresh else kept[i] for i in answer["ids"]]


def _full(client, thread_id: str) -> list[dict]:
    return client.get(f"/api/chat/threads/{thread_id}/messages").json()["messages"]


def test_a_merged_answer_is_the_full_read_and_only_changes_travel(client):
    first = _delta(client, "chat", {})
    assert first["ids"] == ["u1", "a1", "u2"]
    assert first["messages"] == _full(client, "chat")
    kept = {row["id"]: row for row in first["messages"]}
    digests = first["digests"]

    unchanged = _delta(client, "chat", digests)
    assert unchanged["messages"] == [] and unchanged["digests"] == {}
    assert _merge(kept, unchanged) == _full(client, "chat")

    # An edit, a new reply and a deleted message: the answer carries the first two only.
    rows = _rows("chat")
    rows[2]["content"] = [{"type": "text", "text": "again, edited"}]
    rows.append(
        {
            "id": "a2",
            "threadId": "chat",
            "parentId": "u2",
            "role": "assistant",
            "content": [{"type": "text", "text": "done"}],
            "createdAt": 4,
        }
    )
    studio_db.sync_chat_messages("chat", [rows[0], rows[2], rows[3]], prune_missing = True)
    changed = _delta(client, "chat", digests)
    assert sorted(row["id"] for row in changed["messages"]) == ["a2", "u2"]
    assert set(changed["digests"]) == {"a2", "u2"}
    assert _merge(kept, changed) == _full(client, "chat")


def test_a_stale_or_unknown_digest_brings_the_row_back(client):
    first = _delta(client, "chat", {})
    known = {**first["digests"], "a1": "stale", "gone": "whatever"}
    answer = _delta(client, "chat", known)
    assert [row["id"] for row in answer["messages"]] == ["a1"]
    assert answer["digests"]["a1"] == first["digests"]["a1"]


def test_the_display_view_leaves_a_users_chat_whole(client):
    answer = _delta(client, "chat", {}, view = "display")
    assert answer["messages"] == _full(client, "chat")
    tool = answer["messages"][1]["content"][1]
    assert tool["result"] == BIG and "resultTrimmed" not in tool
    # A user's chat reads the same in both views, digests included.
    assert answer["digests"]["a1"] == _delta(client, "chat", {})["digests"]["a1"]


def test_a_missing_thread_is_a_404(client):
    response = client.post("/api/chat/threads/nope/messages:delta", json = {"known": {}})
    assert response.status_code == 404


def test_the_tool_result_route_returns_the_stored_result(client):
    url = "/api/chat/threads/chat/messages/a1/tool-results/" + "call_1%3Ax"
    response = client.get(url)
    assert response.status_code == 200
    assert response.json() == {"result": BIG}
    assert client.get("/api/chat/threads/chat/messages/a1/tool-results/other").status_code == 404
    assert (
        client.get("/api/chat/threads/chat/messages/zz/tool-results/call_1%3Ax").status_code == 404
    )


def test_a_long_text_result_becomes_its_start_with_its_size():
    part = {"type": "tool-call", "toolCallId": "c", "toolName": "terminal", "result": BIG}
    trimmed = chat_display.trimmed_part(part)
    assert trimmed["result"] == BIG[: chat_display.PREVIEW_CHARS]
    assert trimmed["resultTrimmed"] == {"size": len(BIG.encode("utf-8"))}
    assert part["result"] == BIG, "the stored part is never changed"
    short = {**part, "result": "ok"}
    assert chat_display.trimmed_part(short) is short


def test_a_structured_result_keeps_small_fields_and_leaves_images_for_later():
    image = {"data": "A" * 50_000, "mimeType": "image/png"}
    result = {"text": BIG, "images": [image], "sessionId": "s1", "files": [{"name": "a.txt"}]}
    part = {"type": "tool-call", "toolCallId": "c", "toolName": "mcp__x__shot", "result": result}
    trimmed = chat_display.trimmed_part(part)
    assert trimmed["result"] == {
        "text": BIG[: chat_display.PREVIEW_CHARS],
        "sessionId": "s1",
        "files": [{"name": "a.txt"}],
    }
    encoded = json.dumps(result, ensure_ascii = False).encode("utf-8")
    assert trimmed["resultTrimmed"] == {"size": len(encoded), "media": True}


def test_appended_images_are_cut_from_a_text_preview():
    text = (
        "short text" + "\n__MCP_IMAGES__:" + json.dumps([{"data": "B" * 10_000, "mimeType": "x"}])
    )
    trimmed = chat_display.trimmed_part({"type": "tool-call", "toolCallId": "c", "result": text})
    assert trimmed["result"] == "short text"
    assert trimmed["resultTrimmed"]["media"] is True


def test_a_message_without_long_results_is_the_same_object():
    message = {"id": "m", "content": [{"type": "text", "text": "x" * 10_000}]}
    assert chat_display.trimmed_message(message) is message
    assert chat_display.trimmed_message({"id": "m", "content": "plain"})["content"] == "plain"


def _write_sql(sql: str, *args) -> None:
    conn = studio_db.get_connection()
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def test_any_write_that_changes_a_message_changes_its_digest(client):
    digests = _delta(client, "chat", {})["digests"]
    # Saving the same rows again changes nothing.
    studio_db.sync_chat_messages("chat", _rows("chat"))
    assert _delta(client, "chat", digests)["messages"] == []
    # A writer outside the storage helpers is seen too (the revision is kept by triggers).
    _write_sql(
        "UPDATE chat_messages SET content_json = ? WHERE id = 'u1'",
        json.dumps([{"type": "text", "text": "raw"}]),
    )
    answer = _delta(client, "chat", digests)
    assert [row["id"] for row in answer["messages"]] == ["u1"]
    assert answer["messages"][0]["content"] == [{"type": "text", "text": "raw"}]
    digests.update(answer["digests"])
    # Deleted and written again under the same id, with other content: a new digest.
    _write_sql("DELETE FROM chat_messages WHERE id = 'u2'")
    rows = _rows("chat")
    rows[0]["content"] = [{"type": "text", "text": "raw"}]
    rows[2]["content"] = [{"type": "text", "text": "back"}]
    studio_db.sync_chat_messages("chat", rows)
    answer = _delta(client, "chat", digests)
    assert [row["id"] for row in answer["messages"]] == ["u2"]
    assert answer["messages"][0]["content"] == [{"type": "text", "text": "back"}]


def test_unchanged_messages_are_not_read(client, monkeypatch):
    digests = _delta(client, "chat", {})["digests"]
    reads = []
    real = studio_db._chat_message_from_row
    monkeypatch.setattr(
        studio_db, "_chat_message_from_row", lambda row: reads.append(row["id"]) or real(row)
    )
    assert _delta(client, "chat", digests)["messages"] == []
    assert reads == []
    _write_sql("UPDATE chat_messages SET metadata_json = '{\"x\": 1}' WHERE id = 'a1'")
    assert [row["id"] for row in _delta(client, "chat", digests)["messages"]] == ["a1"]
    assert reads == ["a1"]


def test_a_message_without_a_revision_is_hashed(client):
    _write_sql("DELETE FROM chat_message_revisions WHERE message_id = 'a1'")
    first = _delta(client, "chat", {})
    assert first["messages"] == _full(client, "chat")
    again = _delta(client, "chat", first["digests"])
    assert again["messages"] == [] and again["digests"] == {}
    _write_sql("DELETE FROM chat_message_revisions WHERE message_id = 'a1'")
    _write_sql("UPDATE chat_messages SET role = 'assistant', created_at = 9 WHERE id = 'a1'")
    _write_sql("DELETE FROM chat_message_revisions WHERE message_id = 'a1'")
    assert [row["id"] for row in _delta(client, "chat", first["digests"])["messages"]] == ["a1"]


def test_messages_stored_before_revisions_existed_start_at_revision_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    _thread("old")
    studio_db.sync_chat_messages("old", _rows("old"))
    for trigger in ("insert", "update", "delete"):
        _write_sql(f"DROP TRIGGER chat_message_revision_{trigger}")
    _write_sql("DROP TABLE chat_message_revisions")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    ids, changed, digests = studio_db.list_chat_message_changes("old", {})
    assert ids == ["u1", "a1", "u2"] and len(changed) == 3
    assert set(digests.values()) == {".r0"}
    _write_sql("UPDATE chat_messages SET role = 'user' WHERE id = 'u2'")  # changes nothing
    _write_sql("UPDATE chat_messages SET created_at = 5 WHERE id = 'u2'")
    _, changed, _ = studio_db.list_chat_message_changes("old", digests)
    assert [row["id"] for row in changed] == ["u2"]


def test_a_display_view_opened_again_is_served_without_reading_rows(client, monkeypatch):
    monkeypatch.setattr(chat_history, "thread_system_project", lambda thread_id: "claw")
    monkeypatch.setattr(chat_display, "DISPLAY_ROWS", chat_display.DisplayRows(1 << 20))
    first = client.post("/api/chat/threads/chat/messages:delta", json = {"view": "display"})
    reads = []
    real = studio_db._chat_message_from_row
    monkeypatch.setattr(
        studio_db, "_chat_message_from_row", lambda row: reads.append(row["id"]) or real(row)
    )
    again = client.post("/api/chat/threads/chat/messages:delta", json = {"view": "display"})
    assert reads == [] and again.content == first.content
    assert again.json()["messages"][1]["content"][1]["resultTrimmed"]["size"] == len(BIG)
    # A changed message is read again; the others still come from what was kept.
    _write_sql("UPDATE chat_messages SET metadata_json = '{\"x\": 1}' WHERE id = 'a1'")
    changed = client.post("/api/chat/threads/chat/messages:delta", json = {"view": "display"})
    assert reads == ["a1"] and changed.json()["messages"][1]["metadata"] == {"x": 1}


def test_the_display_cache_keeps_within_its_limit():
    rows = chat_display.DisplayRows(800)
    for index in range(20):
        rows.put(f"m{index}", "d", b"x" * 90)
    assert rows.get("m0", "d") is None and rows.get("m19", "d") == b"x" * 90
    assert rows.get("m19", "other") is None
    rows.put("huge", "d", b"x" * 200)
    assert rows.get("huge", "d") is None
