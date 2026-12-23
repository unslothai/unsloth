# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import sys
from contextlib import closing
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auth.authentication import get_current_subject
from core import chat_display
from routes import chat_history
from storage import studio_db

BIG = "\n".join(f"{n:06d} line of tool output" for n in range(5_000))
ODD = 'quote " backslash \\ tab \t nl \n nul \x00   é 漢 \U0001f600'
CHAT = "/api/chat/threads/chat/messages"


def _text(text: str) -> list[dict]:
    return [{"type": "text", "text": text}]


def _row(message_id: str, role: str, content: list[dict], at: int, **extra) -> dict:
    row = {"id": message_id, "threadId": "chat", "role": role, "content": content}
    return {**row, "createdAt": at, **extra}


def _rows() -> list[dict]:
    call = {"type": "tool-call", "toolCallId": "call_1:x", "toolName": "terminal"}
    call.update(args = {"command": "cat log"}, result = BIG)
    floats = {"floats": [0.1, 1e16, -0.0]}
    document = {"id": "d", "type": "document", "name": "n.txt", "content": []}
    return [
        _row("u1", "user", _text(ODD), 1),
        _row("a1", "assistant", [*_text("ran it"), call], 2, parentId = "u1", metadata = floats),
        _row("u2", "user", _text("again"), 3, parentId = "a1", attachments = [document]),
    ]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    thread = {"id": "chat", "title": "Chat", "modelType": "base", "modelId": "m"}
    studio_db.upsert_chat_thread({**thread, "archived": False, "createdAt": 1_700_000_000_000})
    studio_db.sync_chat_messages("chat", _rows())
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    with TestClient(app) as client:
        yield client


def _delta(client, known: dict, **view) -> dict:
    response = client.post(f"{CHAT}:delta", json = {"known": known, **view})
    assert response.status_code == 200, response.text
    return response.json()


def _ids(answer: dict) -> list[str]:
    return [row["id"] for row in answer["messages"]]


def _full(client) -> list[dict]:
    return client.get(CHAT).json()["messages"]


def _write_sql(sql: str, *args) -> None:
    with closing(studio_db.get_connection()) as conn:
        conn.execute(sql, args)
        conn.commit()


def test_a_merged_answer_is_the_full_read_and_only_changes_travel(client):
    first = _delta(client, {})
    assert first["ids"] == ["u1", "a1", "u2"] and first["messages"] == _full(client)
    digests = first["digests"]

    def merged(answer: dict) -> list[dict]:
        rows = {row["id"]: row for row in [*first["messages"], *answer["messages"]]}
        return [rows[i] for i in answer["ids"]]

    unchanged = _delta(client, digests)
    assert unchanged["messages"] == [] and unchanged["digests"] == {}
    assert merged(unchanged) == _full(client)

    stale = _delta(client, {**digests, "a1": "stale", "gone": "whatever"})
    assert _ids(stale) == ["a1"] and stale["digests"]["a1"] == digests["a1"]

    u1, _, u2 = _rows()
    u2["content"] = _text("again, edited")
    a2 = _row("a2", "assistant", _text("done"), 4, parentId = "u2")
    studio_db.sync_chat_messages("chat", [u1, u2, a2], prune_missing = True)
    changed = _delta(client, digests)
    assert sorted(_ids(changed)) == ["a2", "u2"] and set(changed["digests"]) == {"a2", "u2"}
    assert merged(changed) == _full(client)


def test_the_display_view_and_the_tool_result_route_give_the_whole_result(client):
    answer = _delta(client, {}, view = "display")
    assert answer["messages"] == _full(client)
    tool = answer["messages"][1]["content"][1]
    assert tool["result"] == BIG and "resultTrimmed" not in tool
    assert answer["digests"] == _delta(client, {})["digests"]

    response = client.get(f"{CHAT}/a1/tool-results/call_1%3Ax")
    assert response.status_code == 200 and response.json() == {"result": BIG}
    for path in ("a1/tool-results/other", "zz/tool-results/call_1%3Ax"):
        assert client.get(f"{CHAT}/{path}").status_code == 404


PNG = {"data": "iVBORw0KGgo" + "A" * 9_000, "mimeType": "image/png"}
MARKED = "\n__MCP_IMAGES__:" + json.dumps([PNG])
PLOT = '\n__FILES__:[{"name": "p.png", "size": 7}]\n__IMAGES__:["p.png"]'


def _ran(
    text: str,
    images = (),
    files = (),
) -> dict:
    return {"text": text, "images": [*images], "sessionId": "project-p", "files": [*files]}


@pytest.mark.parametrize(
    ("tool", "saved", "shown"),
    [
        ("view_image", "p.png" + MARKED, {"text": "p.png", "images": [PNG]}),
        ("python", "ok" + PLOT, _ran("ok", ["p.png"], [{"name": "p.png", "size": 7}])),
        ("terminal", BIG + PLOT, _ran(BIG, ["p.png"], [{"name": "p.png", "size": 7}])),
        ("terminal", "plain", _ran("plain")),
        ("view_image", "text\n__MCP_IMAGES__: and more", None),
        ("view_image", "text\n__MCP_IMAGES__:[{broken", None),
        ("web_fetch", "a page" + PLOT, None),
    ],
    ids = ["image", "plot", "long", "plain", "mention", "malformed", "page"],
)
def test_the_agents_saved_results_reach_the_cards_as_they_did_live(
    client, monkeypatch, tool, saved, shown
):
    monkeypatch.setattr(chat_display, "DISPLAY_ROWS", chat_display.DisplayRows(1 << 20))
    fields = {"instructions": "", "mcpServerIds": None, "archived": False}
    project = {"id": "p", "name": "Agent", "system": "claw", "createdAt": 1, "updatedAt": 1}
    studio_db.upsert_chat_project({**project, **fields})
    _write_sql("UPDATE chat_threads SET project_id = 'p' WHERE id = 'chat'")
    call = {"type": "tool-call", "toolCallId": "c", "toolName": tool, "args": {}, "result": saved}
    studio_db.sync_chat_messages("chat", [_row("a1", "assistant", [call], 2)])
    shown = saved if shown is None else shown

    assert client.get(f"{CHAT}/a1/tool-results/c").json() == {"result": shown}
    assert client.get(f"{CHAT}/a1").json()["content"][0]["result"] == shown
    (full,) = [row for row in _full(client) if row["id"] == "a1"]
    assert full["content"][0]["result"] == shown
    answer = _delta(client, {}, view = "display")
    (row,) = [row for row in answer["messages"] if row["id"] == "a1"]
    card = row["content"][0]
    if "resultTrimmed" in card:
        assert PNG["data"] not in json.dumps(card) and "__" not in json.dumps(card["result"])
        assert card["resultTrimmed"].get("media", False) is (tool == "view_image")
    else:
        assert card["result"] == shown
    assert studio_db.get_chat_message("chat", "a1")["content"][0]["result"] == saved


def test_a_structured_result_keeps_small_fields_and_leaves_images_for_later():
    small = {"sessionId": "s1", "files": [{"name": "a.txt"}]}
    image = {"data": "A" * 50_000, "mimeType": "image/png"}
    result = {"text": BIG, "images": [image], **small}
    part = {"type": "tool-call", "toolCallId": "c", "toolName": "mcp__x__shot", "result": result}
    trimmed = chat_display.trimmed_part(part)
    assert trimmed["result"] == {"text": BIG[: chat_display.PREVIEW_CHARS], **small}
    size = len(json.dumps(result, ensure_ascii = False).encode("utf-8"))
    assert trimmed["resultTrimmed"] == {"size": size, "media": True}


def test_any_write_changes_the_digest_and_only_changed_rows_are_read(client, monkeypatch):
    digests = _delta(client, {})["digests"]
    studio_db.sync_chat_messages("chat", _rows())
    read = Mock(side_effect = studio_db._chat_message_from_row)
    monkeypatch.setattr(studio_db, "_chat_message_from_row", read)
    assert _delta(client, digests)["messages"] == [] and not read.called

    raw = _text("raw")
    _write_sql("UPDATE chat_messages SET content_json = ? WHERE id = 'u1'", json.dumps(raw))
    answer = _delta(client, digests)
    read.assert_called_once()
    assert _ids(answer) == ["u1"] and answer["messages"][0]["content"] == raw
    digests.update(answer["digests"])

    _write_sql("DELETE FROM chat_messages WHERE id = 'u2'")
    rows = _rows()
    rows[0]["content"], rows[2]["content"] = raw, _text("back")
    studio_db.sync_chat_messages("chat", rows)
    answer = _delta(client, digests)
    assert _ids(answer) == ["u2"] and answer["messages"][0]["content"] == _text("back")


def test_messages_stored_before_revisions_existed_start_at_revision_zero(client, monkeypatch):
    for trigger in ("insert", "update", "delete"):
        _write_sql(f"DROP TRIGGER chat_message_revision_{trigger}")
    _write_sql("DROP TABLE chat_message_revisions")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    ids, changed, digests = studio_db.list_chat_message_changes("chat", {})
    assert ids == ["u1", "a1", "u2"] and len(changed) == 3
    assert set(digests.values()) == {".r0"}
    _write_sql("UPDATE chat_messages SET created_at = 5 WHERE id = 'u2'")
    assert _ids(_delta(client, digests)) == ["u2"]
