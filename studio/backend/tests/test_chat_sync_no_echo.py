# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The autosave's echoMessages=false sync stores the same rows without re-reading the thread back."""

import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auth.authentication import get_current_subject
from routes import chat_history
from storage import studio_db

HEADER = chat_history.CHAT_REVISION_HEADER


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _messages(
    thread_id,
    turns,
    text = "hi",
):
    out = []
    parent = None
    for i in range(turns):
        for role in ("user", "assistant"):
            message_id = f"{thread_id}-{role}-{i}"
            out.append(
                {
                    "id": message_id,
                    "threadId": thread_id,
                    "parentId": parent,
                    "role": role,
                    "content": [{"type": "text", "text": f"{text} {i}"}],
                    "metadata": {"turn": i},
                    "createdAt": 1_700_000_000_000 + len(out),
                }
            )
            parent = message_id
    return out


def _create(client, thread_id):
    response = client.post(
        "/api/chat/threads",
        json = {
            "id": thread_id,
            "title": "T",
            "modelType": "base",
            "archived": False,
            "createdAt": 1_700_000_000_000,
        },
    )
    assert response.status_code == 200, response.text


def _stored(thread_id):
    return [
        {k: v for k, v in m.items() if k != "threadId"}
        for m in studio_db.list_chat_messages(thread_id)
    ]


def _span_shape(response):
    values = response.headers[HEADER].split(",")
    assert len(values) == 4 and all(v.lstrip("-").isdigit() for v in values)


def test_no_echo_stores_identical_rows_with_a_small_body_and_the_revision_header(client):
    for thread_id in ("echo", "quiet"):
        _create(client, thread_id)
    for turns, text in ((3, "hi"), (5, "hi"), (5, "edited")):
        echoed = client.put(
            "/api/chat/threads/echo/messages", json = {"messages": _messages("echo", turns, text)}
        )
        quiet = client.put(
            "/api/chat/threads/quiet/messages?echoMessages=false",
            json = {"messages": _messages("quiet", turns, text)},
        )
        assert echoed.status_code == quiet.status_code == 200
        assert len(echoed.json()["messages"]) == turns * 2
        assert quiet.json() == {"messages": []}
        _span_shape(echoed)
        _span_shape(quiet)
        rename = lambda rows: [
            {k: (v.replace("echo", "quiet") if isinstance(v, str) else v) for k, v in row.items()}
            for row in rows
        ]
        assert rename(_stored("echo")) == _stored("quiet")


def test_default_and_explicit_true_still_echo_the_stored_thread(client):
    _create(client, "t1")
    messages = _messages("t1", 2)
    for url in ("/api/chat/threads/t1/messages", "/api/chat/threads/t1/messages?echoMessages=true"):
        response = client.put(url, json = {"messages": messages})
        assert response.status_code == 200
        assert [m["id"] for m in response.json()["messages"]] == [m["id"] for m in messages]


def test_no_echo_prune_still_deletes(client):
    _create(client, "t1")
    messages = _messages("t1", 2)
    client.put("/api/chat/threads/t1/messages", json = {"messages": messages})
    response = client.put(
        "/api/chat/threads/t1/messages?echoMessages=false",
        json = {"messages": messages[:2], "pruneMissing": True},
    )
    assert response.status_code == 200
    assert response.json() == {"messages": []}
    assert [m["id"] for m in _stored("t1")] == [m["id"] for m in messages[:2]]


def test_no_echo_keeps_the_error_statuses(client):
    response = client.put(
        "/api/chat/threads/missing/messages?echoMessages=false",
        json = {"messages": _messages("missing", 1)},
    )
    assert response.status_code == 404
    _create(client, "t1")
    response = client.put(
        "/api/chat/threads/t1/messages?echoMessages=false",
        json = {"messages": _messages("other", 1)},
    )
    assert response.status_code == 400


def test_storage_skips_the_reread_only_when_asked(client, monkeypatch):
    _create(client, "t1")
    reads = []
    real = studio_db.list_chat_messages
    monkeypatch.setattr(
        studio_db, "list_chat_messages", lambda *a, **k: reads.append(a) or real(*a, **k)
    )
    assert studio_db.sync_chat_messages("t1", _messages("t1", 1), return_rows = False) is None
    assert reads == []
    assert len(studio_db.sync_chat_messages("t1", _messages("t1", 2))) == 4
    assert len(reads) == 1


def _put_left_out(client, messages, stored, **extra):
    return client.put(
        "/api/chat/threads/t1/messages?echoMessages=false",
        json = {"messages": messages, "storedMessageIds": [m["id"] for m in stored], **extra},
    )


def test_a_save_that_leaves_out_stored_messages_ends_like_the_whole_one(client):
    _create(client, "t1")
    messages = _messages("t1", 3)
    assert _put_left_out(client, messages[:4], []).status_code == 200
    assert _put_left_out(client, messages[4:], messages[:4]).status_code == 200
    assert _put_left_out(client, [], messages).status_code == 200
    left_out = _stored("t1")
    client.put("/api/chat/threads/t1/messages", json = {"messages": messages})
    assert left_out == _stored("t1") and len(left_out) == 6


def test_a_save_that_leaves_out_a_message_the_thread_lacks_writes_nothing(client):
    _create(client, "t1")
    messages = _messages("t1", 2)
    client.put("/api/chat/threads/t1/messages", json = {"messages": messages[:2]})
    refused = _put_left_out(client, messages[3:], messages[:3])
    assert refused.status_code == 409
    assert refused.headers["X-Unsloth-Conflict-Kind"] == "missing"
    assert len(_stored("t1")) == 2


def test_a_message_deleted_in_another_window_is_not_reported_missing(client):
    _create(client, "t1")
    messages = _messages("t1", 2)
    client.put("/api/chat/threads/t1/messages", json = {"messages": messages})
    client.put(
        "/api/chat/threads/t1/messages",
        json = {
            "messages": messages[:3],
            "pruneMissing": True,
            "deletedMessageIds": [messages[3]["id"]],
        },
    )
    assert _put_left_out(client, [], messages).status_code == 200
    assert len(_stored("t1")) == 3


def _delete(messages, target):
    """What the page keeps and names when a message is deleted (deleteThreadMessage)."""
    gone = [target["id"]]
    if target["role"] == "user":
        gone += [
            m["id"] for m in messages if m["parentId"] == target["id"] and m["role"] == "assistant"
        ]
    parents = {m["id"]: m["parentId"] for m in messages}

    def kept_parent(parent):
        while parent in gone:
            parent = parents[parent]
        return parent

    kept = [{**m, "parentId": kept_parent(m["parentId"])} for m in messages if m["id"] not in gone]
    return kept, [m for m in kept if m["parentId"] != parents[m["id"]]], gone


@pytest.mark.parametrize("deleted", range(8))
def test_a_delete_that_leaves_out_stored_messages_ends_like_the_whole_one(client, deleted):
    ends = []
    for whole in (True, False):
        thread_id = f"t{whole}"
        url = f"/api/chat/threads/{thread_id}/messages"
        _create(client, thread_id)
        messages = _messages(thread_id, 3)
        # A second reply to the first prompt, and one that another window added.
        for name, at in (("b", 50), ("other-window", 60)):
            messages.append({**messages[1], "id": f"{thread_id}-{name}", "createdAt": at})
        client.put(url, json = {"messages": messages})
        seen = messages[:-1]
        kept, relinked, gone = _delete(seen, messages[deleted])
        body = {"messages": kept, "storedMessageIds": []}
        if not whole:
            sent = {m["id"] for m in relinked}
            left_out = [m["id"] for m in kept if m["id"] not in sent]
            body = {"messages": relinked, "storedMessageIds": left_out}
        response = client.put(
            f"{url}?echoMessages=false",
            json = {**body, "pruneMissing": True, "deletedMessageIds": gone},
        )
        assert response.status_code == 200
        conn = studio_db.get_connection()
        tombstones = conn.execute(
            "SELECT message_id, parent_id, role FROM chat_message_tombstones WHERE thread_id = ? "
            "ORDER BY message_id",
            (thread_id,),
        ).fetchall()
        conn.close()
        end = [_stored(thread_id), [tuple(t) for t in tombstones]]
        ends.append(repr(end).replace(thread_id, "t"))
    assert ends[0] == ends[1]
    assert len(tombstones) >= 1
