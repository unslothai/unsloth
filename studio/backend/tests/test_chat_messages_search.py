# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import os
import sys
import threading
import time

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from auth.authentication import get_current_subject
from routes import chat_history
from storage import studio_db
from utils.account_context import AccountContext, run_as


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    with TestClient(app) as client:
        yield client


def _save(
    thread_id,
    *messages,
    archived = False,
):
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "archived": archived,
            "createdAt": 1,
        }
    )
    studio_db.sync_chat_messages(
        thread_id,
        [
            {
                "id": f"{thread_id}-{i}",
                "threadId": thread_id,
                "role": role,
                "createdAt": i,
                "content": content,
                **extra,
            }
            for i, (role, content, extra) in enumerate(messages)
        ],
    )


def _text(text, role = "user"):
    return role, [{"type": "text", "text": text}], {}


def _search(client, *terms):
    response = client.post("/api/chat/messages:search", json = {"terms": list(terms)})
    assert response.status_code == 200, response.text
    return [
        (match["userThreadIds"], match["otherThreadIds"]) for match in response.json()["matches"]
    ]


def _found(client, term):
    ((user, other),) = _search(client, term)
    return bool(user or other)


def test_every_chat_is_searched_and_each_word_answered_on_its_own(client):
    for i in range(300):
        _save(f"t{i}", _text(f"question {i}"), _text("Lisbon has trams", "assistant"))
    _save("asked", _text("a trip to LISBON"), _text("take a tram in Lisbon", "assistant"))
    _save("hidden", _text("lisbon quokka"), archived = True)
    lisbon, tram, quokka = _search(client, "lisbon", "tram", "quokka")
    assert lisbon[0] == ["asked"]
    assert set(lisbon[1]) == {f"t{i}" for i in range(300)}
    assert (tram[0], len(tram[1])) == ([], 301)
    assert quokka == ([], [])


def test_only_unloaded_chats_are_read_when_requested(client, monkeypatch):
    for name in ("old", "recent", "hidden"):
        _save(name, _text(f"needle {name}"), archived = name == "hidden")
    read = []
    real = chat_history._searchable_text

    def record(*args):
        read.append(real(*args))
        return read[-1]

    monkeypatch.setattr(chat_history, "_searchable_text", record)
    for ids in ([], ["old", "old", "hidden", "missing"]):
        response = client.post(
            "/api/chat/messages:search", json = {"terms": ["needle"], "threadIds": ids}
        )
        assert response.json()["matches"][0]["userThreadIds"] == (["old"] if ids else [])
    assert read == ["needle old"]


@pytest.mark.parametrize(
    ("text", "term"),
    [
        ("Rückenschmerzen", "rucken"),
        ("cafe\u0301 noir", "cafe"),
        ("ＦＵＬＬ width", "full"),
        ("ﬁle", "file"),
        ("東京タワー", "京タ"),
        ("İstanbul", "istanbul"),
        ("ΟΔΟΣ", "οδος"),
        ('say "hi" C:\\new\tfolder', '"hi"'),
        ("C:\\new", "c:\\new"),
        ("100%_sure!", "0%_sure!"),
        ("x" * 60_000, "x" * 60_000),
        ("word " * 1_000_000 + "needle", "needle"),
    ],
    ids = lambda value: ascii(value[-12:]),
)
def test_text_is_folded_as_the_page_folds_it(client, text, term):
    _save("t", _text(text))
    assert _found(client, term)
    assert not _found(client, term + "z")


BASE64 = "iVBORw0KGgoquokkaAAAANSUhEUg" * 6
CALL = {
    "type": "tool-call",
    "toolName": "mcp__srv__find_pages",
    "provenance": {"mcp_server": "Notebook", "mcp_tool": "find-pages"},
    "args": {"q": "argword", "image": "skippedkey"},
    "result": {"rows": [{"cell": "cellword"}], "raw": f"before {BASE64} after"},
}
PARTS = [
    {"type": "reasoning", "text": "reasonword"},
    {"type": "thinking", "thinking": "thinkword"},
    CALL,
    {"type": "tool-call", "toolName": "python", "argsText": '{"code": "codeword"}'},
    {
        "type": "tool-call",
        "toolName": "mcp__srv__chart",
        "result": {"text": "widgetword", "ui": {"resourceUri": "ui://x", "seed": "seedword"}},
    },
    {
        "type": "tool-call",
        "toolName": "view",
        "result": 'seen\n__MCP_IMAGES__:[{"data": "imageword", "mimeType": "image/png"}]',
    },
    {"type": "source", "title": "titleword", "url": "https://urlword.example"},
    {"type": "image", "image": "pictureword"},
]
ATTACHMENTS = [
    {
        "name": "nameword",
        "content": [
            {"type": "text", "text": "<pasted_text name=headerword>\npasteword\n</pasted_text>"}
        ],
    },
    {"content": [{"type": "text", "text": "<attachment name=a.pdf>\ndocword\n</attachment>"}]},
]


@pytest.mark.parametrize("prompt", [[], [{"type": "text", "text": "Apply the edits"}]])
def test_search_indexes_annotation_comments_without_the_source(client, prompt):
    text = (
        '<document_annotations file="source" chat="true">\nInstructions\n'
        '[{"selection":"quote","request":"Aurora"}, {"selection":"another","request":"Maple"},'
        ' {"request":"malformed"}]\n</document_annotations>'
    )
    attachments = [{"content": [{"type": "text", "text": text}]}]
    _save("t", ("user", prompt, {"attachments": attachments}))
    assert _search(client, "aurora", "maple") == [(["t"], []), (["t"], [])]
    assert _search(client, "quote", "source", "instructions", "malformed") == [([], [])] * 4
    assert _found(client, "edits") == bool(prompt)


@pytest.mark.parametrize("term", ['"maple"', r"c:\notes"])
def test_search_finds_escaped_text_inside_annotation_json(client, term):
    items = json.dumps([{"selection": "quote", "request": f"Use {term} instead"}])
    text = f'<document_annotations file="notes">\n{items}\n</document_annotations>'
    attachments = [{"content": [{"type": "text", "text": text}]}]
    _save("t", ("user", [], {"attachments": attachments}))
    assert _search(client, term) == [(["t"], [])]


def test_the_same_parts_are_searched_as_in_the_page(client):
    _save(
        "t",
        ("user", [], {"attachments": ATTACHMENTS}),
        ("assistant", PARTS, {"metadata": {"note": "metaword"}}),
        ("assistant", "plainword", {}),
    )
    found = (
        "reasonword thinkword mcp__srv__find_pages notebook · find-pages argword cellword codeword"
    )
    found += " widgetword seen titleword urlword pasteword before after"
    assert [term for term in found.split() if not _found(client, term)] == []
    skipped = "text reasoning quokka skippedkey seedword imageword pictureword headerword nameword"
    skipped += " docword metaword plainword"
    assert [term for term in skipped.split() if _found(client, term)] == []


def test_malformed_messages_do_not_hide_the_others(client):
    odd = [
        None,
        7,
        {"type": ["text"]},
        {"type": "text"},
        {"type": "tool-call", "result": "[" * 9999},
    ]
    _save("odd", ("user", odd, {"attachments": [None, {"content": "x"}, {"content": [None]}]}))
    _save("t", _text("needle"))
    assert _search(client, "needle", "tool") == [(["t"], []), ([], [])]


class _Page:
    async def is_disconnected(self):
        return False


def test_each_account_searches_only_its_own_chats(client):
    guest = AccountContext("a" * 32, "guest")
    run_as(guest, lambda: _save("theirs", _text("needle")))
    _save("mine", _text("needle"))
    assert _search(client, "needle") == [(["mine"], [])]
    payload = chat_history.ChatMessagesSearchRequest(terms = ["needle"])
    answer = run_as(
        guest, lambda: asyncio.run(chat_history.search_messages(payload, _Page(), "guest"))
    )
    assert answer.matches[0].userThreadIds == ["theirs"]


@pytest.mark.parametrize("terms", [[], [""], ["x"] * 65])
def test_a_request_without_usable_terms_is_refused(client, terms):
    response = client.post("/api/chat/messages:search", json = {"terms": terms})
    assert response.status_code == 422


def test_the_scan_leaves_the_event_loop_free_and_stops_when_the_page_goes_away(client, monkeypatch):
    for i in range(50):
        _save(f"t{i}", _text("needle"))
    real = chat_history._searchable_text
    read, on_loop = [], []

    def slow(*args):
        read.append(threading.get_ident())
        time.sleep(0.02)
        return real(*args)

    monkeypatch.setattr(chat_history, "_searchable_text", slow)

    class Gone:
        async def is_disconnected(self):
            on_loop.append(threading.get_ident())
            return len(read) > 0

    payload = chat_history.ChatMessagesSearchRequest(terms = ["needle"])
    monkeypatch.setattr(studio_db, "_SEARCH_STOP_CHECK_STEPS", 1)

    async def leave():
        with pytest.raises(HTTPException) as left:
            await chat_history.search_messages(payload, Gone(), "test-user")
        return left.value.status_code

    assert asyncio.run(leave()) == 499
    assert 0 < len(read) < 50
    assert not set(read) & set(on_loop)


def test_a_stopped_search_reads_no_more_messages(client):
    for i in range(50):
        _save(f"t{i}", _text("needle"))
    read = []

    def text(content, attachments):
        read.append(content)
        return "needle"

    studio_db.find_terms_in_chats(
        ["needle"], text, ("<pasted_text", "<document_annotations"), lambda: bool(read)
    )
    assert len(read) == 1
