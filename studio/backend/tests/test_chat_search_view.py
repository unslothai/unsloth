# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import json
import os
import shutil
import sqlite3
import sys

import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from routes import chat_history
from storage import studio_db

PASTED = "<pasted_text name=notes bytes=9>\nPASTEBODY\n</pasted_text>"
IMAGE = "data:image/png;base64," + "QUJD" * 25_000
TEXT_PARTS = [
    {"type": "reasoning", "text": "why"},
    {"type": "thinking", "thinking": "deep"},
    {
        "type": "tool-call",
        "toolName": "python",
        "args": {"code": "print(1)"},
        "result": {"stdout": "1"},
    },
    {"type": "source", "title": "Docs", "url": "https://example.com"},
    {"type": "text", "text": "hello"},
]


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(
        {
            "id": "t1",
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "pairId": None,
            "archived": False,
            "createdAt": 1_700_000_000_000,
        }
    )
    messages = [
        {
            "id": "u1",
            "threadId": "t1",
            "parentId": None,
            "role": "user",
            "content": [{"type": "text", "text": "look"}, {"type": "image", "image": IMAGE}],
            "attachments": [
                {
                    "id": "a1",
                    "type": "document",
                    "name": "notes.txt",
                    "content": [{"type": "text", "text": PASTED}],
                },
                {
                    "id": "a2",
                    "type": "document",
                    "name": "paper.pdf",
                    "content": [{"type": "text", "text": "<attachment name=paper.pdf>\nDOCBODY"}],
                },
                {
                    "id": "a3",
                    "type": "image",
                    "name": "shot.png",
                    "content": [{"type": "image", "image": IMAGE}],
                },
            ],
            "createdAt": 1_700_000_000_001,
        },
        {
            "id": "a1",
            "threadId": "t1",
            "parentId": "u1",
            "role": "assistant",
            "content": TEXT_PARTS,
            "metadata": {"custom": {"timings": {"predicted_n": 3}}},
            "createdAt": 1_700_000_000_002,
        },
    ]
    studio_db.sync_chat_messages("t1", messages)
    return messages


def _batch(view = None):
    payload = {"threadIds": ["t1", "missing"]}
    if view is not None:
        payload["view"] = view
    response = chat_history.batch_thread_messages(
        chat_history.ChatMessagesBatchRequest(**payload), current_subject = "test-user"
    )
    return json.loads(response.body)["messagesByThreadId"]


def test_batch_without_a_view_still_returns_full_messages(history):
    full = _batch()
    assert full == _batch("full")
    assert full["missing"] == []
    user, assistant = full["t1"]
    assert user["content"] == history[0]["content"]
    assert [a["id"] for a in user["attachments"]] == ["a1", "a2", "a3"]
    assert assistant["metadata"] == history[1]["metadata"]
    assert assistant["content"] == TEXT_PARTS


def test_search_view_keeps_what_the_index_reads_and_drops_the_rest(history):
    full = _batch()
    view = _batch("search")
    assert view["missing"] == []
    user, assistant = view["t1"]
    for kept, source in zip(view["t1"], full["t1"]):
        for key in ("id", "threadId", "parentId", "role", "createdAt"):
            assert kept[key] == source[key]
        assert kept["metadata"] is None
    assert user["content"] == [{"type": "text", "text": "look"}]
    assert user["attachments"] == [{"content": [{"type": "text", "text": PASTED}]}]
    assert assistant["content"] == TEXT_PARTS

    full_bytes = len(json.dumps(full))
    view_bytes = len(json.dumps(view))
    assert full_bytes > 150_000
    assert view_bytes < 5_000


def test_only_annotation_comments_are_added_to_the_search_copy(history):
    marks = (
        '<document_annotations file="source">\nBoilerplate\n'
        '[{"selection":"quote","request":"Aurora"}, {"selection":"quote","request":" "},'
        ' {"selection":"","request":"Maple"}, {"request":"malformed"}]\n</document_annotations>'
    )
    message = history[0]
    message["content"] = []
    message["attachments"].append({"content": [{"type": "text", "text": marks}]})
    studio_db.sync_chat_messages("t1", history)
    view = _batch("search")["t1"][0]
    assert view["content"] == [
        {"type": "text", "text": "Aurora"},
        {"type": "text", "text": "Maple"},
    ]
    assert view["attachments"] == [{"content": [{"type": "text", "text": PASTED}]}]
    assert _batch()["t1"][0]["content"] == []
    assert _batch()["t1"][0]["attachments"] == message["attachments"]


def test_search_view_never_decodes_metadata(history, monkeypatch):
    full = _batch()
    expected = {
        tid: [
            chat_history.ChatMessage(**chat_history._search_view_message(m)).model_dump(mode = "json")
            for m in messages
        ]
        for tid, messages in full.items()
    }
    decode = studio_db._json_loads

    def guarded(value, fallback):
        assert value is None or "predicted_n" not in value, "search view decoded metadata_json"
        return decode(value, fallback)

    monkeypatch.setattr(studio_db, "_json_loads", guarded)
    assert _batch("search") == expected
    with pytest.raises(AssertionError, match = "decoded metadata_json"):
        _batch("full")


@pytest.mark.parametrize(
    "attachments",
    [
        [None],
        [3],
        ["s"],
        [{"content": "string"}],
        [{"content": {"type": "text"}}],
        [{"content": [None]}],
        [{"content": [{"type": "text", "text": 5}]}],
        {"not": "a list"},
        "a string",
    ],
)
def test_search_view_passes_malformed_attachments_through(attachments):
    """The index reads these as stored (some make it throw), so the view must not normalise them."""
    message = {
        "id": "m",
        "threadId": "t",
        "role": "user",
        "content": [],
        "attachments": attachments,
        "createdAt": 1,
    }
    assert chat_history._search_view_message(message)["attachments"] == attachments


def test_search_view_drops_parts_the_index_skips():
    content = [
        None,
        "str",
        ["text"],
        {"type": ["text"], "text": "x"},
        {"type": "Text", "text": "x"},
        {"type": "file", "data": "QUJD"},
        {"type": "audio", "audio": {"data": "QUJD"}},
        {"type": "text", "text": "kept"},
    ]
    message = {"id": "m", "threadId": "t", "role": "user", "content": content, "createdAt": 1}
    assert chat_history._search_view_message(message)["content"] == [
        {"type": "text", "text": "kept"}
    ]
    for value in ("plain", None, {"type": "text", "text": "x"}):
        message["content"] = value
        assert chat_history._search_view_message(message)["content"] == value


def test_search_view_leaves_absent_content_to_the_model_default():
    """The index collapses pasted text only when content serialises as []."""
    message = {
        "id": "m",
        "threadId": "t",
        "role": "user",
        "attachments": [{"content": [{"type": "text", "text": PASTED}]}],
        "createdAt": 1,
    }
    view = chat_history.ChatMessage(**chat_history._search_view_message(message))
    assert view.content == chat_history.ChatMessage(**message).content == []


def _tool_call(**part):
    message = {
        "id": "m",
        "threadId": "t",
        "role": "assistant",
        "content": [{"type": "tool-call", "toolCallId": "c", **part}],
        "createdAt": 1,
    }
    return chat_history._search_view_message(message)["content"][0]


def test_search_view_drops_tool_output_the_index_skips():
    envelope = json.dumps([{"data": "QUJD" * 1000, "mimeType": "image/png"}])
    # JSON.parse reads an integer past Python's 4300 digit limit, so this envelope is valid too.
    big = envelope[:-2] + ', "n": ' + "1" * 5000 + "}]"
    part = _tool_call(
        toolName = "python",
        args = {"code": "plot()", "image_b64": "QUJD"},
        argsText = '{"code": "plot()"}',
        result = {
            "stdout": "done\n__IMAGES__:" + "QUJD" * 1000,
            "images": [IMAGE],
            "nested": {
                "audio": "QUJD",
                "log": "kept\n__MCP_IMAGES__:" + envelope,
                "big": "kept\n__MCP_IMAGES__:" + big,
                "\u0131mage": "dotless i is no binary key to JavaScript",
            },
            "deep": [[[[[{"gone": "too deep to index"}]]]]],
        },
    )
    assert part == {
        "type": "tool-call",
        "toolName": "python",
        "argsText": '{"code": "plot()"}',
        "result": {
            "stdout": "done",
            "nested": {
                "log": "kept",
                "big": "kept",
                "\u0131mage": "dotless i is no binary key to JavaScript",
            },
            "deep": [[[[None]]]],
        },
    }


def test_search_view_keeps_only_the_text_of_a_widget_result():
    ui = {"resourceUri": "ui://w", "content": [{"type": "text", "data": "<div>" * 10_000}]}
    widget = _tool_call(toolName = "mcp__w__show", result = {"text": "shown", "ui": ui})
    assert widget["result"] == {"text": "shown"}
    # Not a widget to the index without the mcp__ name, so every key is read.
    plain = _tool_call(toolName = "show", result = {"text": "shown", "ui": ui})
    assert plain["result"] == {"text": "shown", "ui": ui}


def test_search_view_strips_data_urls_the_index_drops():
    run = "QUJD" * 40
    text = f"plot data:image/png;base64,{run}== saved {run}= ok"
    assert _tool_call(toolName = "python", result = {"stdout": text})["result"] == {
        "stdout": f"plot   saved {run}= ok"
    }
    # JavaScript's \s has U+FEFF and not U+001C, so only the second ends the media type.
    odd = f"data:a\x1cb;base64,QQ data:a\ufeffb;base64,QQ"
    assert _tool_call(toolName = "python", result = odd)["result"] == "  data:a\ufeffb;base64,QQ"


@pytest.mark.parametrize(
    "text",
    [
        "no marker",
        "text\n__MCP_IMAGES__:not json",
        "text\n__MCP_IMAGES__:[]",
        'text\n__MCP_IMAGES__:[{"data": "", "mimeType": "", "x": NaN}]',
        pytest.param("text\n__MCP_IMAGES__:" + "[" * 100_000, id = "too-deep-for-python"),
        pytest.param(
            'data:a;base64,QQ\n__MCP_IMAGES__:[{"data": "", "mimeType": "", "x": '
            + "[" * 100_000
            + "]" * 100_000
            + "}]",
            id = "valid-but-too-deep-for-python",
        ),
        'text\n__MCP_IMAGES__:[{"data": 1, "mimeType": "x"}]',
        # Cutting the last envelope would expose an earlier valid one the browser never strips.
        'a\n__MCP_IMAGES__:[{"data": "", "mimeType": ""}]\n__MCP_IMAGES__:[{"data": "", "mimeType": ""}]',
    ],
)
def test_search_view_leaves_strings_the_browser_would_read_differently(text):
    assert _tool_call(toolName = "mcp__x", result = text)["result"] == text


def _changes(
    known,
    thread_ids = ("t1", "missing"),
    view = "search",
):
    response = chat_history.batch_thread_messages(
        chat_history.ChatMessagesBatchRequest(
            threadIds = list(thread_ids), view = view, knownRevisions = known
        ),
        current_subject = "test-user",
    )
    return json.loads(response.body)


def _texts(body, thread_id = "t1"):
    return [
        part["text"]
        for message in body["messagesByThreadId"][thread_id]
        for part in message["content"]
        if part["type"] == "text"
    ]


def _write(thread_id, text):
    studio_db.lift_chat_thread_tombstones([thread_id])
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "Chat",
            "modelType": "base",
            "modelId": "m",
            "pairId": None,
            "archived": False,
            "createdAt": 1_700_000_000_000,
        }
    )
    studio_db.sync_chat_messages(
        thread_id,
        [
            {
                "id": f"{thread_id}-u",
                "threadId": thread_id,
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": text}],
                "createdAt": 1_700_000_000_001,
            }
        ],
    )


def test_known_revisions_leave_out_unchanged_threads(history):
    plain = json.loads(
        chat_history.batch_thread_messages(
            chat_history.ChatMessagesBatchRequest(threadIds = ["t1", "missing"], view = "search"),
            current_subject = "test-user",
        ).body
    )
    assert set(plain) == {"messagesByThreadId"}

    _write("t2", "second")
    first = _changes({}, ("t1", "t2", "missing"))
    assert first["messagesByThreadId"]["t1"] == plain["messagesByThreadId"]["t1"]
    # Unknown threads carry no revision, so nothing keeps their empty answer.
    assert set(first["revisions"]) == {"t1", "t2"}
    assert first["messagesByThreadId"]["missing"] == []

    again = _changes(first["revisions"], ("t1", "t2", "missing"))
    assert again == {"messagesByThreadId": {"missing": []}, "revisions": first["revisions"]}

    _write("t2", "edited")
    after = _changes(first["revisions"], ("t1", "t2"))
    assert set(after["messagesByThreadId"]) == {"t2"}
    assert _texts(after, "t2") == ["edited"]
    assert after["revisions"]["t1"] == first["revisions"]["t1"]
    assert after["revisions"]["t2"] != first["revisions"]["t2"]


@pytest.mark.parametrize("page_bytes", [1, 200, 700, 10**6])
def test_pages_hold_the_same_texts_as_one_answer(history, page_bytes):
    for name, count in (("long", 9), ("empty", 0), ("short", 1)):
        _write(name, "first")
        for i in range(count):
            studio_db.upsert_chat_message(
                {
                    "id": f"{name}-{i}",
                    "threadId": name,
                    "parentId": f"{name}-u",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"{i} " * 40}],
                    "createdAt": 1_700_000_000_002 + i // 2,
                }
            )
    asked = ["t1", "missing", "long", "empty", "short"]
    whole = _changes({}, asked)
    known = {"short": whole["revisions"]["short"]}
    whole = _changes(known, asked)
    lists, after, pages = {}, None, 0
    while asked:
        body = json.loads(
            chat_history.batch_thread_messages(
                chat_history.ChatMessagesBatchRequest(
                    threadIds = asked,
                    view = "search",
                    knownRevisions = known,
                    pageBytes = page_bytes,
                    after = after,
                ),
                current_subject = "test-user",
            ).body
        )
        for thread_id, messages in body["messagesByThreadId"].items():
            lists.setdefault(thread_id, []).extend(messages)
        assert body["revisions"] == {k: v for k, v in whole["revisions"].items() if k in asked}
        asked, after, pages = body["rest"], body["after"], pages + 1
    assert lists == whole["messagesByThreadId"]
    assert (pages == 1) == (page_bytes == 10**6)


def test_after_belongs_to_the_first_thread_asked_for(history):
    _write("t1", "first")
    _write("t2", "second")
    first = _changes({}, ["t1", "t2"])
    page = studio_db.list_changed_chat_messages_for_threads(
        ["t1", "t2"], {"t1": first["revisions"]["t1"]}, max_bytes = 10**6, after = "t1-u"
    )
    assert page.changed == ["t2"]
    assert [m["id"] for m in page.messages] == [m["id"] for m in first["messagesByThreadId"]["t2"]]


def test_a_thread_from_before_the_counters_is_known_too(history):
    conn = studio_db.get_connection()
    conn.execute("DELETE FROM chat_history_revisions")
    conn.commit()
    conn.close()
    known = _changes({})["revisions"]
    assert _changes(known)["messagesByThreadId"] == {"missing": []}
    studio_db.delete_chat_threads(["t1"])
    gone = _changes(known)
    assert gone == {"messagesByThreadId": {"t1": [], "missing": []}, "revisions": {}}


def test_a_thread_that_returns_never_matches_an_older_revision(history):
    seen = {}
    for round_number in range(4):
        text = f"round {round_number}"
        _write("back", text)
        body = _changes({}, ("back",))
        assert _texts(body, "back") == [text]
        assert body["revisions"]["back"] not in seen, "the same writes must not count to the same"
        revision = body["revisions"]["back"]
        seen[revision] = text
        for old in list(seen)[:-1]:
            assert _texts(_changes({"back": old}, ("back",)), "back") == [text]
        studio_db.delete_chat_threads(["back"])
    studio_db.clear_chat_history()
    _write("back", "after clearing")
    body = _changes({}, ("back",))
    assert body["revisions"]["back"] not in seen


def test_an_older_copy_of_the_database_matches_no_newer_revision(history, tmp_path, monkeypatch):
    db_path = studio_db.studio_db_path()
    _write("t2", "before the copy")
    copy = tmp_path / "copy.db"
    source = sqlite3.connect(db_path)
    with contextlib.closing(sqlite3.connect(copy)) as target:
        source.backup(target)
    source.close()
    _write("t2", "after the copy")
    known = _changes({}, ("t2",))["revisions"]

    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(copy, other / db_path.name)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(other))
    assert studio_db.studio_db_path() != db_path
    _write("t2", "written on the copy")
    body = _changes(known, ("t2",))
    assert _texts(body, "t2") == ["written on the copy"]
    assert body["revisions"]["t2"].split(".")[1] == known["t2"].split(".")[1]


def test_revision_and_messages_come_from_one_read(history, monkeypatch):
    read = studio_db._read_messages_for_threads

    def write_in_between(conn, thread_ids, include_metadata):
        monkeypatch.setattr(studio_db, "_read_messages_for_threads", read)
        _write("t1", "landed in between")
        return read(conn, thread_ids, include_metadata)

    monkeypatch.setattr(studio_db, "_read_messages_for_threads", write_in_between)
    first = _changes({}, ("t1",))
    second = _changes(first["revisions"], ("t1",))
    assert "landed in between" not in _texts(first)
    assert "landed in between" in _texts(second)
