# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A long chat can be read in pages, and then again as only what changed."""

import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auth.authentication import get_current_subject
from routes import chat_history
from storage import studio_db

URL = "/api/chat/threads/t1/messages"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app)
    thread = {"id": "t1", "title": "T", "modelType": "base", "archived": False, "createdAt": 1}
    assert client.post("/api/chat/threads", json = thread).status_code == 200
    return client


def _put(
    client,
    message_id,
    created_at,
    text = "hi",
    **fields,
):
    message = {
        "id": message_id,
        "threadId": "t1",
        "parentId": None,
        "role": "user",
        "content": [{"type": "text", "text": text}],
        "createdAt": created_at,
        **fields,
    }
    assert client.put(f"{URL}/{message_id}", json = message).status_code == 200


def _json(response):
    """The body, with the revision and source from the headers that date it."""
    assert response.status_code == 200, response.text
    headers = (chat_history.CHAT_REVISION_HEADER, chat_history.CHAT_SOURCE_HEADER)
    return {**response.json(), "at": [response.headers[name] for name in headers]}


def _read_in_pages(client, page_bytes):
    pages, query = [], f"?pageBytes={page_bytes}"
    while not pages or pages[-1]["more"]:
        after = f"&after={pages[-1]['messages'][-1]['id']}" if pages else ""
        pages.append(_json(client.get(URL + query + after)))
    return pages


def _known(pages):
    return {
        message["id"]: digest
        for page in pages
        for message, digest in zip(page["messages"], page["digests"], strict = True)
    }


def _changed(
    client,
    known,
    page_bytes = 1_000_000,
):
    response = client.post(f"{URL}:changed", json = {"known": known, "pageBytes": page_bytes})
    return _json(response)


@pytest.mark.parametrize("page_bytes", [1, 200, 2_000, 1_000_000])
def test_pages_hold_every_message_once_and_in_order(client, page_bytes):
    # Equal times are ordered by id; one message is longer than some pages.
    for i, text in enumerate(["a", "b" * 5_000, "é’\u2028", "d", "e" * 300, "f"]):
        _put(client, f"m{9 - i}", 10 + i // 3, text)
    whole = _json(client.get(URL))
    assert list(whole) == ["messages", "at"]
    pages = _read_in_pages(client, page_bytes)
    assert [m for page in pages for m in page["messages"]] == whole["messages"]
    assert all(page["messages"] for page in pages)
    assert all(page["at"] == whole["at"] for page in pages)
    assert len(pages) == {1: 6, 1_000_000: 1}.get(page_bytes, len(pages))
    assert (len(pages) > 1) == (page_bytes < 1_000_000)


def test_an_empty_and_a_missing_chat(client):
    empty = _json(client.get(f"{URL}?pageBytes=1000"))
    assert (empty["messages"], empty["more"]) == ([], False)
    assert _changed(client, {"gone": "x"}) == {
        "messages": [],
        "digests": [],
        "ids": [],
        "more": False,
        "at": empty["at"],
    }
    assert client.get("/api/chat/threads/nope/messages?pageBytes=1000").status_code == 404
    body = {"known": {}, "pageBytes": 1}
    assert client.post("/api/chat/threads/nope/messages:changed", json = body).status_code == 404


def test_a_write_between_two_pages_shows_in_the_revision(client):
    for i in range(3):
        _put(client, f"m{i}", i)
    first = _json(client.get(f"{URL}?pageBytes=1"))
    _put(client, "m0", 0, "edited")
    second = _json(client.get(f"{URL}?pageBytes=1&after=m0"))
    assert second["messages"][0]["id"] == "m1"
    assert second["at"] != first["at"]
    # The message the next page follows is gone.
    client.put(URL, json = {"messages": [], "pruneMissing": True, "deletedMessageIds": ["m1"]})
    third = _json(client.get(f"{URL}?pageBytes=1&after=m1"))
    assert (third["messages"], third["more"]) == ([], False)
    assert third["at"] != second["at"]


def test_only_what_changed_is_sent_again(client):
    for i in range(5):
        _put(client, f"m{i}", i)
    known = _known(_read_in_pages(client, 1))
    ids = [f"m{i}" for i in range(5)]
    same = _changed(client, known)
    assert (same["messages"], same["ids"], same["more"]) == ([], ids, False)

    _put(client, "m1", 1, "edited")
    _put(client, "m9", 9)
    changed = _changed(client, known)
    assert changed["ids"] == [*ids, "m9"]
    assert [m["id"] for m in changed["messages"]] == ["m1", "m9"]
    everything = {m["id"]: m for m in client.get(URL).json()["messages"]}
    assert all(message == everything[message["id"]] for message in changed["messages"])

    # A page at a time, until nothing differs.
    rounds = 0
    while True:
        page = _changed(client, known, 1)
        rounds += 1
        assert len(page["messages"]) == 1 and page["ids"] == [*ids, "m9"]
        known |= _known([page])
        if not page["more"]:
            break
    assert rounds == 2
    assert _changed(client, known)["messages"] == []


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("content_json", '[{"type":"text","text":"other"}]'),
        ("role", "assistant"),
        ("parent_id", "m0"),
        ("created_at", 7),
        ("attachments_json", '[{"id":"a"}]'),
        ("metadata_json", '{"revision":2}'),
    ],
)
def test_every_field_of_a_message_counts(client, column, value):
    _put(client, "m0", 0)
    _put(client, "m1", 5)
    known = _known(_read_in_pages(client, 1))
    before = client.get(f"{URL}/m1").json()
    conn = studio_db.get_connection()
    conn.execute(f"UPDATE chat_messages SET {column} = ? WHERE id = 'm1'", (value,))
    conn.commit()
    conn.close()
    assert client.get(f"{URL}/m1").json() != before
    assert [m["id"] for m in _changed(client, known)["messages"]] == ["m1"]
