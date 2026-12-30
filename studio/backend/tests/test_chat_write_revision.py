# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat writes report their own revision span; an unchanged re-save moves no revision."""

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


def _thread(thread_id = "t1"):
    return {
        "id": thread_id,
        "title": "T",
        "modelType": "base",
        "archived": False,
        "createdAt": 1_700_000_000_000,
    }


def _message(
    message_id,
    created_at,
    text = "hi",
    parent = None,
    thread_id = "t1",
):
    return {
        "id": message_id,
        "threadId": thread_id,
        "parentId": parent,
        "role": "user",
        "content": [{"type": "text", "text": text}],
        "createdAt": created_at,
    }


def _revisions(client, thread_id = "t1"):
    body = client.get(f"/api/chat/revision?threadId={thread_id}").json()
    return body["threads"][thread_id], body["revision"]


def _span(response):
    assert response.status_code == 200, response.text
    thread_before, thread_after, history_before, history_after = map(
        int, response.headers[HEADER].split(",")
    )
    return (thread_before, history_before), (thread_after, history_after)


def test_each_chat_write_reports_the_revisions_around_it(client):
    writes = [
        lambda: client.post("/api/chat/threads", json = _thread()),
        lambda: client.put(
            "/api/chat/threads/t1/messages/m1", json = _message("m1", 1_700_000_000_001)
        ),
        lambda: client.put(
            "/api/chat/threads/t1/messages",
            json = {
                "messages": [
                    _message("m1", 1_700_000_000_001),
                    _message("m2", 1_700_000_000_002, parent = "m1"),
                ]
            },
        ),
        lambda: client.patch("/api/chat/threads/t1", json = {"title": "Renamed"}),
    ]
    for write in writes:
        before = _revisions(client)
        span_before, span_after = _span(write())
        assert span_before == before
        assert span_after == _revisions(client)
        assert span_after[0] > span_before[0]


def test_a_write_from_elsewhere_shows_as_a_gap_between_spans(client):
    _, mine = _span(client.post("/api/chat/threads", json = _thread()))
    studio_db.upsert_chat_message(_message("other", 1_700_000_000_005))
    before, _ = _span(
        client.put("/api/chat/threads/t1/messages/m1", json = _message("m1", 1_700_000_000_006))
    )
    assert before[0] > mine[0] and before[1] > mine[1]


def test_a_rejected_write_reports_nothing(client):
    _span(client.post("/api/chat/threads", json = _thread()))
    response = client.patch(
        "/api/chat/threads/t1", json = {"title": "X", "expectedTitle": "not the title"}
    )
    assert response.status_code == 409
    assert HEADER not in response.headers


def test_an_unchanged_resave_moves_no_revision(client):
    client.post("/api/chat/threads", json = _thread())
    messages = [
        _message("m1", 1_700_000_000_001),
        _message("m2", 1_700_000_000_002, parent = "m1"),
    ]
    client.put("/api/chat/threads/t1/messages", json = {"messages": messages})
    before = _revisions(client)
    response = client.put("/api/chat/threads/t1/messages", json = {"messages": messages})
    assert response.status_code == 200
    assert _revisions(client) == before
    messages[1] = _message("m2", 1_700_000_000_002, text = "edited", parent = "m1")
    client.put("/api/chat/threads/t1/messages", json = {"messages": messages})
    assert _revisions(client)[0] > before[0]


def test_project_changes_move_the_history_revision(client):
    project = {"id": "p1", "name": "Alpha", "createdAt": 1, "updatedAt": 1}
    changes = [
        lambda: client.post("/api/chat/projects", json = project),
        lambda: client.patch("/api/chat/projects/p1", json = {"name": "Beta", "updatedAt": 2}),
        lambda: client.patch("/api/chat/projects/p1", json = {"archived": True}),
        lambda: client.patch("/api/chat/projects/p1", json = {"archived": False}),
        lambda: client.delete("/api/chat/projects/p1"),
    ]
    revision = _revisions(client)[1]
    for change in changes:
        assert change().status_code == 200
        assert _revisions(client)[1] > revision
        revision = _revisions(client)[1]
        assert client.get("/api/chat/projects?include_archived=true").status_code == 200
        assert _revisions(client)[1] == revision


def test_an_unchanged_project_resave_moves_no_revision(client):
    project = {"id": "p1", "name": "Alpha", "createdAt": 1, "updatedAt": 1}
    client.post("/api/chat/projects", json = project)
    before = _revisions(client)
    assert client.post("/api/chat/projects", json = project).status_code == 200
    assert client.patch("/api/chat/projects/p1", json = {"name": "Alpha"}).status_code == 200
    assert _revisions(client) == before


def test_updated_at_still_ratchets_forward(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(_thread())
    studio_db.upsert_chat_message(_message("m1", 1_700_000_000_500))
    assert studio_db.get_chat_thread("t1")["updatedAt"] == 1_700_000_000_500
    studio_db.upsert_chat_message(_message("m0", 1_700_000_000_100))
    assert studio_db.get_chat_thread("t1")["updatedAt"] == 1_700_000_000_500
    studio_db.upsert_chat_message(_message("m2", 1_700_000_000_900))
    assert studio_db.get_chat_thread("t1")["updatedAt"] == 1_700_000_000_900


def test_cross_origin_clients_can_read_the_header():
    import main

    exposed = [
        header
        for middleware in main.app.user_middleware
        for header in middleware.kwargs.get("expose_headers", ())
    ]
    assert HEADER in exposed
    assert chat_history.CHAT_SOURCE_HEADER in exposed


def test_reading_a_thread_reports_the_revision_its_messages_are_at(client):
    client.post("/api/chat/threads", json = _thread())
    seen = set()
    for i in range(3):
        client.put(f"/api/chat/threads/t1/messages/m{i}", json = _message(f"m{i}", i))
        read = client.get("/api/chat/threads/t1/messages")
        assert len(read.json()["messages"]) == i + 1
        assert int(read.headers[HEADER]) == _revisions(client)[0]
        seen.add(read.headers[HEADER])
    assert len(seen) == 3
    again = client.get("/api/chat/threads/t1/messages")
    assert again.headers[HEADER] == read.headers[HEADER]
    poll = client.get("/api/chat/revision?threadId=t1")
    assert (
        poll.headers[chat_history.CHAT_SOURCE_HEADER]
        == again.headers[chat_history.CHAT_SOURCE_HEADER]
    )


def test_a_write_during_a_thread_read_leaves_the_reported_revision_behind(client, monkeypatch):
    client.post("/api/chat/threads", json = _thread())
    client.put("/api/chat/threads/t1/messages/m0", json = _message("m0", 0))
    list_messages = chat_history.list_chat_messages

    def list_after_a_write(thread_id):
        monkeypatch.setattr(chat_history, "list_chat_messages", list_messages)
        client.put("/api/chat/threads/t1/messages/m1", json = _message("m1", 1))
        return list_messages(thread_id)

    monkeypatch.setattr(chat_history, "list_chat_messages", list_after_a_write)
    read = client.get("/api/chat/threads/t1/messages")
    assert len(read.json()["messages"]) == 2
    assert int(read.headers[HEADER]) < _revisions(client)[0]
