# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sqlite3
from dataclasses import replace

import pytest

import storage.studio_db as studio_db
from core.external_import import (
    dsh,
    gemini,
    jan,
    lmstudio,
    ollama,
    pi,
    run_import,
    stable_id,
    thread_id_for,
)

from .test_external_import import _write
from .test_external_import import client  # noqa: F401
from .test_external_import_sources import isolated_project_workspaces  # noqa: F401

_DAY = "2026-08-01"
_GEMINI_SID = f"session-{_DAY}T10-00-abcd1234"


def _home(monkeypatch, tmp_path, env):
    home = tmp_path / env.lower()
    monkeypatch.setenv(env, str(home))
    return home


def _json(path, data):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(data))


def _chat(source, sid):
    thread = studio_db.get_chat_thread(thread_id_for(source, sid))
    return thread, studio_db.list_chat_messages(thread["id"]) if thread else []


def _texts(rows):
    return [p.get("text") or p.get("result") for m in rows for p in m["content"]]


def _imported(source, sid):
    run_import(source)
    return _texts(_chat(source, sid)[1])


def _txt(text):
    return {"type": "text", "text": text}


def _say(role, text):
    return {"type": "singleStep", "role": role, "content": [_txt(text)]}


def _pick(*versions, selected = 0):
    return {"versions": list(versions), "currentlySelected": selected}


def _pi(eid, parent, role, content, **msg):
    content = [_txt(content)] if isinstance(content, str) else content
    message = {"role": role, "content": content, **msg}
    return {"type": "message", "id": eid, "parentId": parent, "message": message}


def _turn(mid, kind, content, **extra):
    return {"id": mid, "timestamp": f"{_DAY}T10:00:01Z", "type": kind, "content": content, **extra}


def _gemini_path(home):
    return home / "tmp" / "app" / "chats" / f"{_GEMINI_SID}.jsonl"


_GEMINI_HEAD = {"sessionId": "abcd1234", "startTime": "2026-08-01T10:00:00Z", "kind": "main"}


def test_jan_threads_land_in_recents_with_tool_results(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_JAN_HOME")
    thread = home / "threads" / "t1"
    _json(thread / "thread.json", {"id": "t1", "title": "Rates", "updated": 1774089171.9})
    call = {"type": "tool_call", "tool_call_id": "c1", "tool_name": "search", "input": {}}
    ask = [{"type": "text", "text": {"value": "Rates?", "annotations": []}}]
    answer = [{**call, "output": [{"text": "1.08"}]}, _txt({"value": "1 USD is 0.93 EUR."})]
    _write(
        thread / "messages.jsonl",
        [
            {"id": "m1", "role": "user", "created_at": 1774089172024, "content": ask},
            {"id": "m2", "role": "assistant", "created_at": 1774089204135, "content": answer},
        ],
    )
    (home / "threads" / ".deleting-t2").mkdir()
    assert jan.SOURCE.session_count() == 1
    assert run_import(jan.SOURCE).new_chats == 1
    chat, rows = _chat(jan.SOURCE, "t1")
    assert (chat["title"], chat["projectId"]) == ("Rates", None)
    assert _texts(rows) == ["Rates?", "1.08", "1 USD is 0.93 EUR."]


def test_lmstudio_reads_the_selected_version_and_tool_steps(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    harmony = "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>Paris."
    call = {"type": "toolCallRequest", "toolCallRequestId": "r1", "name": "f", "parameters": {}}
    result = {"type": "toolCallResult", "toolCallRequestId": "r1", "content": "Paris"}
    steps = [
        {"type": "contentBlock", "style": {"type": "thinking"}, "content": [_txt("hmm")]},
        {"type": "contentBlock", "content": [call, result, _txt(harmony)]},
        {"type": "debugInfoBlock", "debugInfo": "x"},
    ]
    lyon = [{"type": "contentBlock", "content": [_txt("Lyon")]}]
    first, second = ({"type": "multiStep", "role": "assistant", "steps": x} for x in (lyon, steps))
    messages = [_pick(_say("user", "Capital of France?")), _pick(first, second, selected = 1)]
    _json(
        home / "conversations" / "Folder" / "17.conversation.json",
        {"name": "France", "createdAt": 1757985544936, "messages": messages},
    )
    assert _imported(lmstudio.SOURCE, "17") == ["Capital of France?", "Paris", "Paris."]
    assert _chat(lmstudio.SOURCE, "17")[0]["title"] == "France"


def test_lmstudio_preserves_multiple_image_attachment_order(monkeypatch, tmp_path):
    import base64

    home = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    user_files = home / "user-files"
    user_files.mkdir(parents = True)
    pngs = [b"\x89PNG\r\n\x1a\n" + label for label in (b"FIRST", b"SECOND", b"THIRD")]
    for idx, data in enumerate(pngs, 1):
        (user_files / f"img{idx}.png").write_bytes(data)

    content = [
        {"type": "text", "text": "Compare these"},
        {"type": "file", "fileType": "image", "fileIdentifier": "img1.png"},
        {"type": "file", "fileType": "image", "fileIdentifier": "img2.png"},
        {"type": "file", "fileType": "image", "identifier": "img3.png"},
    ]
    messages = [_pick({"role": "user", "content": content}), _pick(_say("assistant", "Done."))]
    _json(
        home / "conversations" / "19.conversation.json",
        {"name": "Images", "createdAt": 1757985544936, "messages": messages},
    )
    run_import(lmstudio.SOURCE)
    user_row = _chat(lmstudio.SOURCE, "19")[1][0]
    expected_images = [
        {"type": "image", "image": f"data:image/png;base64,{base64.b64encode(data).decode()}"}
        for data in pngs
    ]
    assert user_row["content"] == [*expected_images, {"type": "text", "text": "Compare these"}]


def test_lmstudio_reimport_picks_up_a_switched_answer(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    path = home / "conversations" / "18.conversation.json"
    answers = (_say("assistant", "Old"), _say("assistant", "New"))

    def write(selected, *more):
        messages = [_pick(_say("user", "Hi")), _pick(*answers, selected = selected), *more]
        _json(path, {"name": "Pick", "messages": messages})

    write(0)
    run_import(lmstudio.SOURCE)
    write(1)
    assert "New" in _imported(lmstudio.SOURCE, "18")
    write(1, _pick(_say("user", "Thanks")))
    assert {"Old", "New", "Thanks"} <= set(_imported(lmstudio.SOURCE, "18"))


def test_ollama_reads_the_desktop_database(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    home.mkdir()
    conn = sqlite3.connect(home / "db.sqlite")
    conn.executescript(
        """
        CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT, created_at TIMESTAMP, browser_state TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY, chat_id TEXT, role TEXT, content TEXT, thinking TEXT,
            created_at TIMESTAMP, updated_at TIMESTAMP, tool_result TEXT);
        CREATE TABLE tool_calls (id INTEGER PRIMARY KEY, message_id INTEGER, type TEXT, function_name TEXT,
            function_arguments TEXT, function_result TEXT);
        CREATE TABLE attachments (id INTEGER PRIMARY KEY, message_id INTEGER, filename TEXT, data BLOB);
        INSERT INTO chats VALUES ('c1', 'Weather', '2026-08-01 10:00:00.123456789-07:00', NULL);
        INSERT INTO messages VALUES (1, 'c1', 'user', 'Weather in Paris?', '', '2026-08-01 10:00:01', '2026-08-01 10:00:01', NULL);
        INSERT INTO messages VALUES (2, 'c1', 'assistant', '', 'thinking', '2026-08-01 10:00:02', '2026-08-01 10:00:02', NULL);
        INSERT INTO tool_calls VALUES (1, 2, 'function', 'weather', '{"city": "Paris"}', NULL);
        INSERT INTO messages VALUES (3, 'c1', 'tool', '18C', '', '2026-08-01 10:00:03', '2026-08-01 10:00:03', NULL);
        INSERT INTO messages VALUES (4, 'c1', 'assistant', 'It is 18C.', '', '2026-08-01 10:00:04', '2026-08-01 10:00:04', NULL);
        """
    )
    conn.commit()
    conn.close()
    assert ollama.SOURCE.session_count() == 1
    run_import(ollama.SOURCE)
    chat, rows = _chat(ollama.SOURCE, "c1")
    assert chat["title"] == "Weather"
    assert [(m["role"], t) for m, t in zip(rows, _texts(rows))] == [
        ("user", "Weather in Paris?"),
        ("assistant", "18C"),
        ("assistant", "It is 18C."),
    ]


_OLLAMA_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, created_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT, role TEXT,
    content TEXT, created_at TIMESTAMP, updated_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS tool_calls (id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER,
    type TEXT, function_name TEXT, function_arguments TEXT, function_result TEXT);
"""


def _ollama_save(home, *messages):
    # As Ollama's app does: every save deletes the chat's rows and inserts them again.
    home.mkdir(exist_ok = True)
    conn = sqlite3.connect(home / "db.sqlite")
    conn.executescript(_OLLAMA_SCHEMA)
    conn.execute(f"INSERT OR IGNORE INTO chats VALUES ('c1', 'Trip', '{_DAY} 10:00:00+00:00')")
    conn.execute("DELETE FROM tool_calls")
    conn.execute("DELETE FROM messages")
    for role, text, second in messages:
        stamp = f"{_DAY} 10:00:{second:02}.123456789+00:00"
        row = conn.execute(
            "INSERT INTO messages (chat_id, role, content, created_at, updated_at)"
            " VALUES ('c1', ?, ?, ?, ?)",
            (role, "" if text == "CALL" else text, stamp, stamp),
        )
        if text == "CALL":
            conn.execute(
                "INSERT INTO tool_calls (message_id, type, function_name, function_arguments)"
                " VALUES (?, 'function', 'weather', '{}')",
                (row.lastrowid,),
            )
    conn.commit()
    conn.close()


def _ollama_thread():
    rows = _chat(ollama.SOURCE, "c1")[1]
    texts = dict(zip((m["id"] for m in rows), _texts(rows)))
    return [(texts[m["id"]], texts.get(m["parentId"])) for m in rows]


_Q1, _A1, _Q2, _A2 = (
    ("user", "q1", 1),
    ("assistant", "a1", 2),
    ("user", "q2", 3),
    ("assistant", "a2", 4),
)
_Q3, _A3 = ("user", "q3", 5), ("assistant", "a3", 6)


def test_an_ollama_chat_carried_on_between_imports_stays_one_conversation(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    for turns in ((_Q1, _A1), (_Q1, _A1, _Q2, _A2), (_Q1, _A1, _Q2, _A2, _Q3, _A3)):
        _ollama_save(home, *turns)
        run_import(ollama.SOURCE)
        texts = [text for _, text, _ in turns]
        assert _ollama_thread() == list(zip(texts, [None, *texts]))


def test_an_ollama_chat_with_one_time_for_every_message_stays_one_conversation(
    monkeypatch, tmp_path
):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    turns = [(role, text, 1) for role, text, _ in (_Q1, _A1, _Q2, _A2)]
    for count in (2, 4):
        _ollama_save(home, *turns[:count])
        run_import(ollama.SOURCE)
    assert _ollama_thread() == [("q1", None), ("a1", "q1"), ("q2", "a1"), ("a2", "q2")]


def test_an_ollama_chat_imported_by_an_earlier_build_stays_one_conversation(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    _ollama_save(home, _Q1, _A1)
    run_import(ollama.SOURCE)
    rows = _chat(ollama.SOURCE, "c1")[1]
    legacy = [stable_id("ollama", "c1", str(number), length = 16) for number in (1, 2)]
    conn = studio_db.get_connection()
    conn.execute("UPDATE chat_messages SET id = ? WHERE id = ?", (legacy[0], rows[0]["id"]))
    conn.execute(
        "UPDATE chat_messages SET id = ?, parent_id = ? WHERE id = ?",
        (*legacy[::-1], rows[1]["id"]),
    )
    conn.commit()
    conn.close()

    for turns in ((_Q1, _A1, _Q2, _A2), (_Q1, _A1, _Q2, _A2, _Q3, _A3)):
        _ollama_save(home, *turns)
        run_import(ollama.SOURCE)
    texts = ["q1", "a1", "q2", "a2", "q3", "a3"]
    assert _ollama_thread() == list(zip(texts, [None, *texts]))


@pytest.mark.parametrize("edited, before", [(2, "a1"), (0, "a2")])
def test_an_ollama_chat_edited_between_imports_keeps_one_start(
    monkeypatch, tmp_path, edited, before
):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    turns = [_Q1, _A1, _Q2, _A2]
    _ollama_save(home, *turns)
    run_import(ollama.SOURCE)
    again = [(role, f"{text} again", second + 10) for role, text, second in turns[edited:]]
    _ollama_save(home, *turns[:edited], *again, ("user", "q3", 30), ("assistant", "a3", 31))
    run_import(ollama.SOURCE)
    thread = dict(_ollama_thread())
    assert [text for text, parent in thread.items() if parent is None] == ["q1"]
    assert (thread["q3"], thread["a3"]) == (before, "q3")


def test_ollama_turns_that_appear_before_the_imported_ones_leave_those_alone(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    _ollama_save(home, _Q2, _A2)
    run_import(ollama.SOURCE)
    chat, rows = _chat(ollama.SOURCE, "c1")
    edited = {**rows[0], "content": [{"type": "text", "text": "edited"}]}
    studio_db.sync_chat_messages(chat["id"], [edited, rows[1]])
    _ollama_save(home, _Q1, _A1, _Q2, _A2, _Q3)
    run_import(ollama.SOURCE)
    assert _ollama_thread() == [("edited", None), ("a2", "edited"), ("q3", "a2")]


def test_an_ollama_message_deleted_in_studio_stays_deleted(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    _ollama_save(home, _Q1, _A1)
    run_import(ollama.SOURCE)
    chat, rows = _chat(ollama.SOURCE, "c1")
    studio_db.sync_chat_messages(chat["id"], rows[:1], prune_missing = True)
    _ollama_save(home, _Q1, _A1, _Q2, _A2)
    run_import(ollama.SOURCE)
    assert _ollama_thread() == [("q1", None), ("q2", "q1"), ("a2", "q2")]


def test_an_ollama_tool_result_that_arrives_after_a_save_is_imported(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    call = ("assistant", "CALL", 2)
    _ollama_save(home, _Q1, call)
    assert _imported(ollama.SOURCE, "c1") == ["q1", None]
    _ollama_save(home, _Q1, call, ("tool", "18C", 3), ("assistant", "It is 18C.", 4), _Q3, _A3)
    assert _imported(ollama.SOURCE, "c1") == ["q1", "18C", "It is 18C.", "q3", "a3"]


def test_dsh_keeps_prompts_replies_and_results_and_skips_subagents(monkeypatch, tmp_path):
    sessions = _home(monkeypatch, tmp_path, "DSH_HOME") / "sessions" / "--Users-me-app--"
    head = {"type": "session", "id": "session-a", "createdAt": 1, "cwd": "/Users/me/app"}

    def event(seq, kind, data):
        return {"type": kind, "seq": seq, "time": 1790768620400 + seq, "data": data}

    def user(seq, kind, text):
        data = {"id": f"u{seq}", "role": "user", "source": {"kind": kind}, "content": [_txt(text)]}
        return event(seq, "user/message", data)

    ls = {"type": "tool-call", "id": "call_1", "name": "bash", "arguments": '{"command": "ls"}'}
    reply = {"id": "a1", "role": "assistant", "content": [{"type": "reasoning", "text": "…"}, ls]}
    result = {"id": "t1", "role": "tool", "toolCallId": "call_1", "content": [_txt("a.py")]}
    _write(sessions / "session-a" / "session.v3.jsonl", [{**head, "version": 3}])
    _write(
        sessions / "session-a" / "session.v4.jsonl",
        [
            {**head, "version": 4, "isSeeded": False, "delegationDepth": 0},
            user(1, "agents-md", "AGENTS"),
            user(2, "user", "list files"),
            event(3, "assistant/message", {"message": reply}),
            event(4, "tool/result", {"message": result}),
            event(5, "session/title", {"title": "List files"}),
        ],
    )
    sub = {**head, "id": "session-b", "origin": "subagent", "delegationDepth": 1}
    _write(sessions / "session-b" / "session.v4.jsonl", [sub])
    assert dsh.SOURCE.session_count() == 1
    run_import(dsh.SOURCE)
    chat, rows = _chat(dsh.SOURCE, "session-a")
    assert chat["title"] == "List files"
    assert _texts(rows) == ["list files", "a.py"]
    assert studio_db.get_chat_project(chat["projectId"])["name"] == "DeepSeek Harness · app"


def _pi_session(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "PI_CODING_AGENT_DIR")
    return home / "sessions" / "--Users-me-app--" / "2026-08-01T10-00-00-000Z_s1.jsonl"


_PI_HEAD = {"type": "session", "version": 3, "id": "s1", "cwd": "/Users/me/app"}


def test_pi_imports_the_active_branch(monkeypatch, tmp_path):
    read = {"type": "toolCall", "id": "k", "name": "read", "arguments": {"path": "a"}}
    hi = _pi("e1", None, "user", "")
    hi["message"]["content"] = "Hi"
    _write(
        _pi_session(monkeypatch, tmp_path),
        [
            _PI_HEAD,
            hi,
            _pi("e2", "e1", "assistant", "Old reply"),
            _pi("e3", "e1", "assistant", [read]),
            _pi("e4", "e3", "toolResult", "file", toolCallId = "k"),
            {"type": "session_info", "id": "e5", "parentId": "e4", "name": "Greeting"},
            _pi("e6", "e5", "assistant", "New reply"),
        ],
    )
    assert _imported(pi.SOURCE, "s1") == ["Hi", "file", "New reply"]
    assert _chat(pi.SOURCE, "s1")[0]["title"] == "Greeting"


def test_pi_preserves_multiple_image_attachment_order(monkeypatch, tmp_path):
    first = {"type": "image", "mimeType": "image/png", "data": "AAA="}
    second = {"type": "image", "mimeType": "image/jpeg", "data": "BBB="}
    third = {"type": "image", "mimeType": "image/png", "data": "CCC="}
    call = {"type": "toolCall", "name": "read", "arguments": {"path": "a"}}
    _write(
        _pi_session(monkeypatch, tmp_path),
        [
            _PI_HEAD,
            _pi("e1", None, "user", [_txt("Compare these"), first, second, third]),
            _pi("e2", "e1", "assistant", [first, call]),
            _pi("e3", "e2", "toolResult", "ok", toolCallId = "1"),
        ],
    )
    run_import(pi.SOURCE)
    user_row, assistant_row = _chat(pi.SOURCE, "s1")[1]
    assert user_row["content"] == [
        {"type": "image", "image": "data:image/png;base64,AAA="},
        {"type": "image", "image": "data:image/jpeg;base64,BBB="},
        {"type": "image", "image": "data:image/png;base64,CCC="},
        {"type": "text", "text": "Compare these"},
    ]
    assert assistant_row["content"][0] == {"type": "image", "image": "data:image/png;base64,AAA="}
    assert assistant_row["content"][1]["toolCallId"] == "1"
    assert assistant_row["content"][1]["result"] == "ok"


_PNG = {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="}
_JPEG = {"type": "image", "mimeType": "image/jpeg", "data": "/9j/4AAQ"}


def _pi_tool_turns(*results):
    entries = [_PI_HEAD, _pi("u", None, "user", "Look")]
    for n, content in enumerate(results):
        call = {"type": "toolCall", "id": f"k{n}", "name": "read", "arguments": {"path": "a"}}
        parent = entries[-1]["id"]
        entries += [
            _pi(f"a{n}", parent, "assistant", [call]),
            _pi(f"r{n}", f"a{n}", "toolResult", content, toolCallId = f"k{n}"),
        ]
    return entries


def _results(rows):
    return [p["result"] for m in rows for p in m["content"] if p.get("type") == "tool-call"]


def test_pi_tool_results_keep_their_images(monkeypatch, tmp_path):
    _write(
        _pi_session(monkeypatch, tmp_path),
        _pi_tool_turns(
            [_txt("Read image file [image/png]"), _PNG],
            [_PNG],
            [_txt("Two shots"), _PNG, _JPEG],
            "plain text",
        ),
    )
    run_import(pi.SOURCE)
    png = {"data": "iVBORw0KGgo=", "mimeType": "image/png"}
    assert _results(_chat(pi.SOURCE, "s1")[1]) == [
        {"text": "Read image file [image/png]", "images": [png]},
        {"text": "", "images": [png]},
        {"text": "Two shots", "images": [png, {"data": "/9j/4AAQ", "mimeType": "image/jpeg"}]},
        "plain text",
    ]


def test_pi_reimport_adds_tool_images_to_an_already_imported_chat(monkeypatch, tmp_path):
    path = _pi_session(monkeypatch, tmp_path)
    _write(path, _pi_tool_turns([_txt("Read image file [image/png]"), _PNG]))

    def old_reader(path, thread_id, session_id):
        bare = tmp_path / "bare.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            if record.get("message", {}).get("role") == "toolResult":
                record["message"]["content"] = record["message"]["content"][:1]
        _write(bare, records)
        return pi.read_transcript(bare, thread_id, session_id)

    run_import(replace(pi.SOURCE, read_transcript = old_reader))
    assert _results(_chat(pi.SOURCE, "s1")[1]) == ["Read image file [image/png]"]

    run_import(pi.SOURCE)
    assert _results(_chat(pi.SOURCE, "s1")[1]) == [
        {
            "text": "Read image file [image/png]",
            "images": [{"data": "iVBORw0KGgo=", "mimeType": "image/png"}],
        }
    ]


def test_pi_imports_shell_executions(monkeypatch, tmp_path):
    def shell(eid, parent, command, output, **status):
        message = {
            "role": "bashExecution",
            "command": command,
            "output": output,
            "cancelled": False,
            "truncated": False,
            "timestamp": 1774089172000,
            **status,
        }
        return {"type": "message", "id": eid, "parentId": parent, "message": message}

    _write(
        _pi_session(monkeypatch, tmp_path),
        [
            _PI_HEAD,
            _pi("e1", None, "user", "Run commands", timestamp = 1774089171000),
            shell("e2", "e1", "printf ok", "ok", exitCode = 0),
            shell(
                "e3",
                "e2",
                "sleep 10",
                "",
                cancelled = True,
                excludeFromContext = True,
                timestamp = 1774089173000,
            ),
            shell(
                "e4",
                "e3",
                "false",
                "error",
                exitCode = 7,
                truncated = True,
                fullOutputPath = "/tmp/pi-bash-output.log",
                timestamp = 1774089174000,
            ),
            _pi("e5", "e4", "assistant", "Done", timestamp = 1774089175000),
        ],
    )
    assert _imported(pi.SOURCE, "s1") == [
        "Run commands",
        "Ran `printf ok`\n```\nok\n```",
        "Ran `sleep 10`\n(no output)\n\n(command cancelled)",
        (
            "Ran `false`\n```\nerror\n```\n\nCommand exited with code 7\n\n"
            "[Output truncated. Full output: /tmp/pi-bash-output.log]"
        ),
        "Done",
    ]


@pytest.mark.parametrize("version", [1, 3])
def test_pi_reimport_backfills_shell_executions_from_the_old_reader(monkeypatch, tmp_path, version):
    path = _pi_session(monkeypatch, tmp_path)
    shell = {
        "role": "bashExecution",
        "command": "printf ok",
        "output": "ok",
        "exitCode": 0,
        "timestamp": 1774089172000,
    }
    entries = [
        _pi("e1", None, "user", "Run it", timestamp = 1774089171000),
        {"type": "message", "id": "e2", "parentId": "e1", "message": shell},
        _pi("e3", "e2", "assistant", "Done", timestamp = 1774089173000),
    ]
    if version == 1:
        entries = [{"type": "message", "message": entry["message"]} for entry in entries]
    _write(path, [{**_PI_HEAD, "version": version}, *entries])

    def old_reader(path, thread_id, session_id):
        bare = tmp_path / "bare.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            if record.get("message", {}).get("role") == "bashExecution":
                record["type"] = "skipped"
        _write(bare, records)
        transcript = pi.read_transcript(bare, thread_id, session_id)
        transcript.revision = transcript.revision.partition(":")[0]
        return transcript

    run_import(replace(pi.SOURCE, read_transcript = old_reader))
    assert _texts(_chat(pi.SOURCE, "s1")[1]) == ["Run it", "Done"]

    run_import(pi.SOURCE)
    assert _texts(_chat(pi.SOURCE, "s1")[1]) == [
        "Run it",
        "Ran `printf ok`\n```\nok\n```",
        "Done",
    ]


def test_pi_reimport_follows_a_tree_branch_switch(monkeypatch, tmp_path):
    path = _pi_session(monkeypatch, tmp_path)
    entries = [
        _PI_HEAD,
        _pi("e1", None, "user", "Hi"),
        _pi("e2", "e1", "assistant", "Old reply"),
    ]
    _write(path, entries)
    run_import(pi.SOURCE)
    entries.append(_pi("e3", "e1", "assistant", "New reply"))
    _write(path, entries)
    assert "New reply" in _imported(pi.SOURCE, "s1")
    entries += [_pi("e4", "e3", "user", "More"), _pi("e5", "e4", "assistant", "Done")]
    _write(path, entries)
    run_import(pi.SOURCE)
    entries += [
        _pi("e6", "e2", "user", "Back"),
        _pi("e7", "e6", "assistant", "A"),
        _pi("e8", "e7", "user", "B"),
    ]
    _write(path, entries)
    assert sorted(_imported(pi.SOURCE, "s1")) == sorted(
        ["Hi", "Old reply", "New reply", "More", "Done", "Back", "A", "B"]
    )


def test_pi_reimport_keeps_turns_before_a_later_regeneration(monkeypatch, tmp_path):
    path = _pi_session(monkeypatch, tmp_path)
    entries = [_PI_HEAD, _pi("u1", None, "user", "Hi"), _pi("a1", "u1", "assistant", "Old")]
    _write(path, entries)
    run_import(pi.SOURCE)
    entries += [
        _pi("b1", "u1", "assistant", "New"),
        _pi("u2", "b1", "user", "More"),
        _pi("b2", "u2", "assistant", "Dropped"),
        _pi("c2", "u2", "assistant", "Kept"),
    ]
    _write(path, entries)
    assert {"New", "More", "Kept"} <= set(_imported(pi.SOURCE, "s1"))


def test_gemini_reimport_picks_up_a_rewound_answer(monkeypatch, tmp_path):
    path = _gemini_path(_home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME"))
    records = [_GEMINI_HEAD, _turn("u1", "user", "Hi"), _turn("g1", "gemini", "Old answer")]
    _write(path, records)
    run_import(gemini.SOURCE)
    records += [{"$rewindTo": "g1"}, _turn("g2", "gemini", "New answer")]
    _write(path, records)
    assert "New answer" in _imported(gemini.SOURCE, _GEMINI_SID)
    records += [_turn("u2", "user", "More"), _turn("g3", "gemini", "Done")]
    _write(path, records)
    assert {"New answer", "More", "Done"} <= set(_imported(gemini.SOURCE, _GEMINI_SID))


@pytest.mark.parametrize(
    "update",
    [
        {"$patch": {"id": "g1", "content": "Complete answer"}},
        _turn("g1", "gemini", "Complete answer"),
    ],
)
def test_gemini_reimport_picks_up_a_completed_answer(monkeypatch, tmp_path, update):
    path = _gemini_path(_home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME"))
    records = [_GEMINI_HEAD, _turn("u1", "user", "Hi"), _turn("g1", "gemini", "Partial")]
    _write(path, records)
    run_import(gemini.SOURCE)
    _write(path, [*records, update])
    texts = _imported(gemini.SOURCE, _GEMINI_SID)
    assert "Complete answer" in texts and "Partial" not in texts


def test_gemini_reimport_applies_batched_patch_and_order(monkeypatch, tmp_path):
    path = _gemini_path(_home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME"))

    def result(text):
        return [{"functionResponse": {"response": {"output": text}}}]

    records = [
        _GEMINI_HEAD,
        _turn("u1", "user", "Hi"),
        _turn(
            "g1",
            "gemini",
            "Partial",
            toolCalls = [
                {"id": "c1", "name": "read", "args": {}, "result": result("partial result")}
            ],
        ),
        _turn("u2", "user", "More"),
        _turn("g2", "gemini", "Second answer"),
    ]
    _write(path, records)
    run_import(gemini.SOURCE)
    records.append(
        {
            "$patch": {
                "updates": [
                    {
                        "id": "g1",
                        "content": "Complete answer",
                        "toolCalls": [{"id": "c1", "result": result("complete result")}],
                    }
                ],
                "orderIds": ["u1", "g1"],
            }
        }
    )
    _write(path, records)
    run_import(gemini.SOURCE)
    rows = _chat(gemini.SOURCE, _GEMINI_SID)[1]
    texts = _texts(rows)
    assert {"More", "Second answer", "Hi", "Complete answer", "complete result"} <= set(texts)
    assert {"Partial", "partial result"}.isdisjoint(texts)
    by_text = {
        next(part["text"] for part in row["content"] if part.get("type") == "text"): row
        for row in rows
    }
    assert by_text["More"]["parentId"] is None
    assert by_text["Second answer"]["parentId"] == by_text["More"]["id"]
    assert by_text["Hi"]["parentId"] == by_text["Second answer"]["id"]
    assert by_text["Complete answer"]["parentId"] == by_text["Hi"]["id"]


def test_gemini_reimport_reparents_messages_moved_by_order(monkeypatch, tmp_path):
    path = _gemini_path(_home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME"))
    records = [
        _GEMINI_HEAD,
        _turn("u1", "user", "Hi"),
        _turn("g1", "gemini", "First answer"),
        _turn("u2", "user", "More"),
        _turn("g2", "gemini", "Second answer"),
    ]
    _write(path, records)
    run_import(gemini.SOURCE)
    _write(path, [*records, {"$patch": {"orderIds": ["u1", "g1"]}}])
    run_import(gemini.SOURCE)
    rows = _chat(gemini.SOURCE, _GEMINI_SID)[1]
    by_text = {
        next(part["text"] for part in row["content"] if part.get("type") == "text"): row
        for row in rows
    }
    assert len(rows) == 4
    assert by_text["More"]["parentId"] is None
    assert by_text["Second answer"]["parentId"] == by_text["More"]["id"]
    assert by_text["Hi"]["parentId"] == by_text["Second answer"]["id"]
    assert by_text["First answer"]["parentId"] == by_text["Hi"]["id"]


def test_gemini_full_order_patch_is_not_a_rewrite(tmp_path):
    path = tmp_path / "session-x.jsonl"
    records = [_GEMINI_HEAD, _turn("u1", "user", "Hi"), _turn("g1", "gemini", "Hello")]
    _write(path, [*records, {"$patch": {"orderIds": ["u1", "g1", "u1"]}}])
    _, messages, rewrites, _ = gemini._replay(path)
    assert [m["id"] for m in messages] == ["u1", "g1"] and rewrites == 0


def test_gemini_replays_rewinds_and_its_summary(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME")
    _json(home / "projects.json", {"projects": {"/Users/me/app": "app"}})
    ls = {
        "id": "c1",
        "name": "run_shell_command",
        "args": {"command": "ls"},
        "result": [{"functionResponse": {"response": {"output": "a.py"}}}],
    }
    _write(
        _gemini_path(home),
        [
            {**_GEMINI_HEAD, "projectHash": "h", "lastUpdated": "2026-08-01T10:05:00Z"},
            _turn("u1", "user", [{"text": "list files"}]),
            _turn("g1", "gemini", "wrong"),
            {"$rewindTo": "g1"},
            _turn("i1", "info", "Switched model"),
            _turn("g2", "gemini", "Running ls", toolCalls = [ls], timestamp = f"{_DAY}T10:00:04Z"),
            {"$set": {"summary": "List project files"}},
        ],
    )
    assert _imported(gemini.SOURCE, _GEMINI_SID) == ["list files", "Running ls", "a.py"]
    chat = _chat(gemini.SOURCE, _GEMINI_SID)[0]
    assert chat["title"] == "List project files"
    assert studio_db.get_chat_project(chat["projectId"])["name"] == "Gemini CLI · app"


def test_an_app_with_only_setup_is_offered_for_import(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME")
    home.mkdir()
    assert client.get("/api/import/gemini/status").json()["available"] is False
    (home / "GEMINI.md").write_text("Answer briefly.")
    assert client.get("/api/import/gemini/status").json() == {"available": True, "chats": 0}


def test_pi_branch_switch_keeps_late_tool_result_on_image_turn(monkeypatch, tmp_path):
    path = _pi_session(monkeypatch, tmp_path)
    image = {"type": "image", "mimeType": "image/png", "data": "AAA="}
    call = {"type": "toolCall", "id": "k", "name": "read", "arguments": {"path": "a"}}
    entries = [
        _PI_HEAD,
        _pi("e1", None, "user", "Hi"),
        _pi("e0", "e1", "assistant", "Alt"),
        _pi("e2", "e1", "assistant", [image, call]),
        _pi("e3", "e2", "user", "Side"),
        _pi("e4", "e3", "assistant", "Side reply"),
    ]
    _write(path, entries)
    run_import(pi.SOURCE)
    entries += [
        _pi("e5", "e2", "toolResult", "file", toolCallId = "k"),
        _pi("e6", "e5", "assistant", "Done"),
    ]
    _write(path, entries)
    run_import(pi.SOURCE)
    rows = _chat(pi.SOURCE, "s1")[1]
    (call_row,) = [m for m in rows if any(p.get("type") == "tool-call" for p in m["content"])]
    assert call_row["content"][0] == {"type": "image", "image": "data:image/png;base64,AAA="}
    assert call_row["content"][1]["result"] == "file"
