# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
from urllib.parse import quote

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
    assert response.status_code == 200, response.text
    headers = (chat_history.CHAT_REVISION_HEADER, chat_history.CHAT_SOURCE_HEADER)
    body = response.json()
    last = quote(body["messages"][-1]["id"], safe = "") if body.get("more") else None
    if "ids" not in body:
        assert response.headers.get(chat_history.CHAT_AFTER_HEADER) == last
    return {**body, "at": [response.headers[name] for name in headers]}


def _after(
    client,
    after,
    page_bytes = 1,
):
    return _json(client.post(f"{URL}:after", json = {"after": after, "pageBytes": page_bytes}))


def _read_in_pages(client, page_bytes):
    pages = [_json(client.get(f"{URL}?pageBytes={page_bytes}"))]
    while pages[-1]["more"]:
        pages.append(_after(client, pages[-1]["messages"][-1]["id"], page_bytes))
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
    for i, text in enumerate(["a", "b" * 5_000, "é’\u2028", "d", "e" * 300, "f"]):
        _put(client, f"m{9 - i} é", 10 + i // 3, text)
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
    body = {"after": "m0", "pageBytes": 1}
    assert client.post("/api/chat/threads/nope/messages:after", json = body).status_code == 404


def test_a_write_between_two_pages_shows_in_the_revision(client):
    for i in range(3):
        _put(client, f"m{i}", i)
    first = _json(client.get(f"{URL}?pageBytes=1"))
    _put(client, "m0", 0, "edited")
    second = _after(client, "m0")
    assert _json(client.get(f"{URL}?pageBytes=1&after=m0")) == second
    assert second["messages"][0]["id"] == "m1"
    assert second["at"] != first["at"]
    client.put(URL, json = {"messages": [], "pruneMissing": True, "deletedMessageIds": ["m1"]})
    third = _after(client, "m1")
    assert (third["messages"], third["more"]) == ([], False)
    assert third["at"] != second["at"]


@pytest.mark.parametrize(
    "stored",
    [
        '[{"type": "text", "text": ",\\"content\\":null, \\u2028 \\ud83d\\ude00 é"}]',
        '[{"type":"tool-call","args":{"content":null,"n":1.50,"big":12345678901234567890}}]',
        '"plain"',
        "null",
        "",
        "not json",
        '[{"n":NaN},{"n":-Infinity}]',
        "[1,]",
    ],
)
def test_a_page_reads_like_the_whole_chat_whatever_is_stored(client, stored):
    extra = {"content": None, "attachments": [1], "text": ',"content":null,'}
    _put(client, ',"content":null,', 0, attachments = [extra], metadata = extra)
    _put(client, "m1", 1)
    conn = studio_db.get_connection()
    conn.execute("UPDATE chat_messages SET content_json = ?", (stored,))
    conn.commit()
    conn.close()
    whole = client.get(URL).json()["messages"]
    assert len(whole) == 2
    for page_bytes in (1, 1_000_000):
        pages = _read_in_pages(client, page_bytes)
        assert [m for page in pages for m in page["messages"]] == whole


def test_a_page_is_not_larger_than_the_text_it_holds(client):
    text = "敏捷的狐狸 😀" * 500
    _put(client, "m0", 0, text)
    assert len(client.get(f"{URL}?pageBytes=1").content) < len(text.encode()) + 1_000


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
