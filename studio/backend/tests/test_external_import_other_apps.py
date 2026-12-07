# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sqlite3
from pathlib import Path

import pytest

import storage.studio_db as studio_db
from core.external_import import dsh, gemini, jan, lmstudio, ollama, pi, run_import, thread_id_for

from .test_external_import import _write


@pytest.fixture(autouse = True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(tmp_path / "Documents"))
    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME", raising = False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path("/Users/me")))


def _home(monkeypatch, tmp_path, env):
    home = tmp_path / env.lower()
    monkeypatch.setenv(env, str(home))
    return home


def _chat(source, sid):
    thread = studio_db.get_chat_thread(thread_id_for(source, sid))
    rows = studio_db.list_chat_messages(thread["id"]) if thread else []
    return thread, rows


def _texts(rows):
    return [p.get("text") or p.get("result") for m in rows for p in m["content"]]


def test_jan_threads_land_in_recents_with_tool_results(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_JAN_HOME")
    thread = home / "threads" / "t1"
    thread.mkdir(parents = True)
    (thread / "thread.json").write_text(
        json.dumps({"id": "t1", "title": "Rates", "updated": 1774089171.9})
    )
    _write(
        thread / "messages.jsonl",
        [
            {
                "id": "m1",
                "role": "user",
                "created_at": 1774089172024,
                "content": [{"type": "text", "text": {"value": "Rates?", "annotations": []}}],
            },
            {
                "id": "m2",
                "role": "assistant",
                "created_at": 1774089204135,
                "content": [
                    {
                        "type": "tool_call",
                        "tool_call_id": "c1",
                        "tool_name": "search",
                        "input": {"q": "usd"},
                        "output": [{"text": "1.08"}],
                    },
                    {"type": "text", "text": {"value": "1 USD is 0.93 EUR."}},
                ],
            },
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
    user = {
        "type": "singleStep",
        "role": "user",
        "content": [{"type": "text", "text": "Capital of France?"}],
    }
    first = {
        "type": "multiStep",
        "role": "assistant",
        "steps": [{"type": "contentBlock", "content": [{"type": "text", "text": "Lyon"}]}],
    }
    second = {
        "type": "multiStep",
        "role": "assistant",
        "steps": [
            {
                "type": "contentBlock",
                "style": {"type": "thinking"},
                "content": [{"type": "text", "text": "hmm"}],
            },
            {
                "type": "contentBlock",
                "content": [
                    {
                        "type": "toolCallRequest",
                        "toolCallRequestId": "r1",
                        "name": "lookup",
                        "parameters": {"q": "France"},
                    },
                    {"type": "toolCallResult", "toolCallRequestId": "r1", "content": "Paris"},
                    {
                        "type": "text",
                        "text": "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>Paris.",
                    },
                ],
            },
            {"type": "debugInfoBlock", "debugInfo": "x"},
        ],
    }
    _write(home / "conversations" / "Folder" / "17.conversation.json", [])
    (home / "conversations" / "Folder" / "17.conversation.json").write_text(
        json.dumps(
            {
                "name": "France",
                "createdAt": 1757985544936,
                "messages": [
                    {"versions": [user], "currentlySelected": 0},
                    {"versions": [first, second], "currentlySelected": 1},
                ],
            }
        )
    )
    run_import(lmstudio.SOURCE)
    chat, rows = _chat(lmstudio.SOURCE, "17")
    assert chat["title"] == "France"
    assert _texts(rows) == ["Capital of France?", "Paris", "Paris."]


def test_lmstudio_reimport_picks_up_a_switched_answer(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    path = home / "conversations" / "18.conversation.json"
    path.parent.mkdir(parents = True)

    def say(role, text):
        return {"type": "singleStep", "role": role, "content": [{"type": "text", "text": text}]}

    def write(selected, *more):
        path.write_text(
            json.dumps(
                {
                    "name": "Pick",
                    "messages": [
                        {"versions": [say("user", "Hi")], "currentlySelected": 0},
                        {
                            "versions": [say("assistant", "Old"), say("assistant", "New")],
                            "currentlySelected": selected,
                        },
                        *more,
                    ],
                }
            )
        )

    write(0)
    run_import(lmstudio.SOURCE)
    write(1)
    run_import(lmstudio.SOURCE)
    assert "New" in _texts(_chat(lmstudio.SOURCE, "18")[1])
    write(1, {"versions": [say("user", "Thanks")], "currentlySelected": 0})
    run_import(lmstudio.SOURCE)
    assert {"Old", "New", "Thanks"} <= set(_texts(_chat(lmstudio.SOURCE, "18")[1]))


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
    assert _texts(rows) == ["Weather in Paris?", "18C", "It is 18C."]
    assert [m["role"] for m in rows] == ["user", "assistant", "assistant"]


def test_dsh_keeps_prompts_replies_and_results_and_skips_subagents(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "DSH_HOME")
    session = home / "sessions" / "--Users-me-app--" / "session-a"
    _write(
        session / "session.v3.jsonl",
        [
            {
                "type": "session",
                "version": 3,
                "id": "session-a",
                "createdAt": 1,
                "cwd": "/Users/me/app",
            }
        ],
    )
    _write(
        session / "session.v4.jsonl",
        [
            {
                "type": "session",
                "version": 4,
                "id": "session-a",
                "createdAt": 1790768620324,
                "cwd": "/Users/me/app",
                "isSeeded": False,
                "delegationDepth": 0,
            },
            {
                "type": "user/message",
                "seq": 1,
                "time": 1790768620400,
                "data": {
                    "id": "u0",
                    "role": "user",
                    "source": {"kind": "agents-md"},
                    "content": [{"type": "text", "text": "AGENTS"}],
                },
            },
            {
                "type": "user/message",
                "seq": 2,
                "time": 1790768620500,
                "data": {
                    "id": "u1",
                    "role": "user",
                    "source": {"kind": "user"},
                    "content": [{"type": "text", "text": "list files"}],
                },
            },
            {
                "type": "assistant/message",
                "seq": 3,
                "time": 1790768621000,
                "data": {
                    "message": {
                        "id": "a1",
                        "role": "assistant",
                        "content": [
                            {"type": "reasoning", "text": "…"},
                            {
                                "type": "tool-call",
                                "id": "call_1",
                                "name": "bash",
                                "arguments": '{"command": "ls"}',
                            },
                        ],
                    }
                },
            },
            {
                "type": "tool/result",
                "seq": 4,
                "time": 1790768621200,
                "data": {
                    "message": {
                        "id": "t1",
                        "role": "tool",
                        "toolCallId": "call_1",
                        "content": [{"type": "text", "text": "a.py"}],
                    }
                },
            },
            {
                "type": "session/title",
                "seq": 5,
                "time": 1790768621300,
                "data": {"title": "List files"},
            },
        ],
    )
    sub = home / "sessions" / "--Users-me-app--" / "session-b"
    _write(
        sub / "session.v4.jsonl",
        [
            {
                "type": "session",
                "id": "session-b",
                "createdAt": 1,
                "cwd": "/Users/me/app",
                "origin": "subagent",
                "delegationDepth": 1,
            }
        ],
    )
    assert dsh.SOURCE.session_count() == 1
    run_import(dsh.SOURCE)
    chat, rows = _chat(dsh.SOURCE, "session-a")
    assert chat["title"] == "List files"
    assert _texts(rows) == ["list files", "a.py"]
    assert studio_db.get_chat_project(chat["projectId"])["name"] == "DeepSeek Harness · app"


def test_pi_imports_the_active_branch(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "PI_CODING_AGENT_DIR")
    _write(
        home / "sessions" / "--Users-me-app--" / "2026-08-01T10-00-00-000Z_s1.jsonl",
        [
            {
                "type": "session",
                "version": 3,
                "id": "s1",
                "timestamp": "2026-08-01T10:00:00Z",
                "cwd": "/Users/me/app",
            },
            {
                "type": "message",
                "id": "e1",
                "parentId": None,
                "message": {"role": "user", "content": "Hi", "timestamp": 1},
            },
            {
                "type": "message",
                "id": "e2",
                "parentId": "e1",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Old reply"}],
                    "timestamp": 2,
                },
            },
            {
                "type": "message",
                "id": "e3",
                "parentId": "e1",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "toolCall", "id": "k", "name": "read", "arguments": {"path": "a"}}
                    ],
                    "timestamp": 3,
                },
            },
            {
                "type": "message",
                "id": "e4",
                "parentId": "e3",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "k",
                    "content": [{"type": "text", "text": "file"}],
                    "timestamp": 4,
                },
            },
            {"type": "session_info", "id": "e5", "parentId": "e4", "name": "Greeting"},
            {
                "type": "message",
                "id": "e6",
                "parentId": "e5",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "New reply"}],
                    "timestamp": 5,
                },
            },
        ],
    )
    run_import(pi.SOURCE)
    chat, rows = _chat(pi.SOURCE, "s1")
    assert chat["title"] == "Greeting"
    assert _texts(rows) == ["Hi", "file", "New reply"]


def test_pi_reimport_follows_a_tree_branch_switch(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "PI_CODING_AGENT_DIR")
    path = home / "sessions" / "--Users-me-app--" / "2026-08-01T10-00-00-000Z_s1.jsonl"

    def msg(eid, parent, role, text):
        return {
            "type": "message",
            "id": eid,
            "parentId": parent,
            "message": {"role": role, "content": [{"type": "text", "text": text}]},
        }

    entries = [
        {"type": "session", "version": 3, "id": "s1", "cwd": "/Users/me/app"},
        msg("e1", None, "user", "Hi"),
        msg("e2", "e1", "assistant", "Old reply"),
    ]
    _write(path, entries)
    run_import(pi.SOURCE)
    # /tree back to "Hi": a same-length replacement branch, then a longer one.
    entries.append(msg("e3", "e1", "assistant", "New reply"))
    _write(path, entries)
    run_import(pi.SOURCE)
    assert "New reply" in _texts(_chat(pi.SOURCE, "s1")[1])
    entries += [msg("e4", "e3", "user", "More"), msg("e5", "e4", "assistant", "Done")]
    _write(path, entries)
    run_import(pi.SOURCE)
    entries += [
        msg("e6", "e2", "user", "Back"),
        msg("e7", "e6", "assistant", "A"),
        msg("e8", "e7", "user", "B"),
    ]
    _write(path, entries)
    run_import(pi.SOURCE)
    texts = _texts(_chat(pi.SOURCE, "s1")[1])
    assert sorted(texts) == sorted(
        ["Hi", "Old reply", "New reply", "More", "Done", "Back", "A", "B"]
    )


def test_gemini_reimport_picks_up_a_rewound_answer(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME")
    path = home / "tmp" / "app" / "chats" / "session-2026-08-01T10-00-abcd1234.jsonl"
    path.parent.mkdir(parents = True)

    def turn(mid, kind, text):
        return {"id": mid, "timestamp": "2026-08-01T10:00:01Z", "type": kind, "content": text}

    records = [
        {"sessionId": "abcd1234", "startTime": "2026-08-01T10:00:00Z", "kind": "main"},
        turn("u1", "user", "Hi"),
        turn("g1", "gemini", "Old answer"),
    ]
    _write(path, records)
    run_import(gemini.SOURCE)
    records += [{"$rewindTo": "g1"}, turn("g2", "gemini", "New answer")]
    _write(path, records)
    run_import(gemini.SOURCE)
    assert "New answer" in _texts(_chat(gemini.SOURCE, "session-2026-08-01T10-00-abcd1234")[1])
    records += [turn("u2", "user", "More"), turn("g3", "gemini", "Done")]
    _write(path, records)
    run_import(gemini.SOURCE)
    assert {"New answer", "More", "Done"} <= set(
        _texts(_chat(gemini.SOURCE, "session-2026-08-01T10-00-abcd1234")[1])
    )


def test_gemini_reimport_picks_up_a_patched_answer(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME")
    path = home / "tmp" / "app" / "chats" / "session-2026-08-01T10-00-abcd1234.jsonl"
    path.parent.mkdir(parents = True)
    records = [
        {"sessionId": "abcd1234", "startTime": "2026-08-01T10:00:00Z", "kind": "main"},
        {"id": "u1", "timestamp": "2026-08-01T10:00:01Z", "type": "user", "content": "Hi"},
        {"id": "g1", "timestamp": "2026-08-01T10:00:02Z", "type": "gemini", "content": "Partial"},
    ]
    _write(path, records)
    run_import(gemini.SOURCE)
    _write(path, [*records, {"$patch": {"id": "g1", "content": "Complete answer"}}])
    run_import(gemini.SOURCE)
    texts = _texts(_chat(gemini.SOURCE, "session-2026-08-01T10-00-abcd1234")[1])
    assert "Complete answer" in texts and "Partial" not in texts


def test_gemini_replays_rewinds_and_its_summary(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME")
    (home / "tmp" / "app").mkdir(parents = True)
    (home / "projects.json").write_text(json.dumps({"projects": {"/Users/me/app": "app"}}))
    _write(
        home / "tmp" / "app" / "chats" / "session-2026-08-01T10-00-abcd1234.jsonl",
        [
            {
                "sessionId": "abcd1234",
                "projectHash": "h",
                "startTime": "2026-08-01T10:00:00Z",
                "lastUpdated": "2026-08-01T10:05:00Z",
                "kind": "main",
            },
            {
                "id": "u1",
                "timestamp": "2026-08-01T10:00:01Z",
                "type": "user",
                "content": [{"text": "list files"}],
            },
            {"id": "g1", "timestamp": "2026-08-01T10:00:02Z", "type": "gemini", "content": "wrong"},
            {"$rewindTo": "g1"},
            {
                "id": "i1",
                "timestamp": "2026-08-01T10:00:03Z",
                "type": "info",
                "content": "Switched model",
            },
            {
                "id": "g2",
                "timestamp": "2026-08-01T10:00:04Z",
                "type": "gemini",
                "content": "Running ls",
                "toolCalls": [
                    {
                        "id": "c1",
                        "name": "run_shell_command",
                        "args": {"command": "ls"},
                        "result": [{"functionResponse": {"response": {"output": "a.py"}}}],
                    }
                ],
            },
            {"$set": {"summary": "List project files"}},
        ],
    )
    run_import(gemini.SOURCE)
    chat, rows = _chat(gemini.SOURCE, "session-2026-08-01T10-00-abcd1234")
    assert chat["title"] == "List project files"
    assert _texts(rows) == ["list files", "Running ls", "a.py"]
    assert studio_db.get_chat_project(chat["projectId"])["name"] == "Gemini CLI · app"


def test_an_app_with_only_setup_is_offered_for_import(monkeypatch, tmp_path):
    from .test_external_import_sources import _client

    home = _home(monkeypatch, tmp_path, "UNSLOTH_GEMINI_HOME")
    home.mkdir(parents = True, exist_ok = True)
    client = _client()
    assert client.get("/api/import/gemini/status").json()["available"] is False
    (home / "GEMINI.md").write_text("Answer briefly.")
    assert client.get("/api/import/gemini/status").json() == {"available": True, "chats": 0}
