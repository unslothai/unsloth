# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import json
import os
import sqlite3
from pathlib import Path

import pytest

from core.external_import import hermes, project_id_for, run_import
from core.external_import.setup import MCP_READERS
from storage import studio_db

from .test_external_import import PNG
from .test_external_import_other_apps import _chat, _texts
from .test_external_import_sources import isolated_project_workspaces  # noqa: F401

_SCHEMA = """
    CREATE TABLE sessions (
        id TEXT PRIMARY KEY, source TEXT NOT NULL, session_key TEXT, model_config TEXT,
        parent_session_id TEXT, started_at REAL NOT NULL, ended_at REAL, end_reason TEXT, cwd TEXT,
        title TEXT, last_activity_at REAL, hidden INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id),
        role TEXT NOT NULL, content TEXT, tool_call_id TEXT, tool_calls TEXT, timestamp REAL NOT NULL,
        finish_reason TEXT, _compressed_summary INTEGER NOT NULL DEFAULT 0,
        active INTEGER NOT NULL DEFAULT 1, compacted INTEGER NOT NULL DEFAULT 0, message_uid TEXT
    );
"""
_APP = "/Users/me/code/app"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA)
    return conn


def _insert(conn, table, row):
    cols, marks = ", ".join(row), ", ".join("?" * len(row))
    conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))


def _session(conn, sid, started, **extra):
    _insert(conn, "sessions", {"id": sid, "source": "cli", "started_at": started, **extra})


def _message(conn, sid, role, content, ts, **extra):
    row = {"session_id": sid, "role": role, "content": content, "timestamp": ts, **extra}
    _insert(conn, "messages", row)


def _fixture(home):
    conn = _db(home / "state.db")
    pytest_call = {"name": "terminal", "arguments": json.dumps({"command": "pytest"})}
    call = {"id": "c1", "type": "function", "function": pytest_call}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}}
    prompt = [{"type": "text", "text": "<memory-context>old facts</memory-context>Fix them"}, image]
    s1 = {"cwd": _APP, "title": "Fix tests", "end_reason": "compression", "ended_at": 1100.0}
    _session(conn, "s1", 1000.0, **s1)
    _message(conn, "s1", "user", "Run the tests", 1001.0, message_uid = "u1")
    _message(conn, "s1", "assistant", "", 1002.0, tool_calls = json.dumps([call]))
    _message(conn, "s1", "tool", "2 failed", 1003.0, tool_call_id = "c1")
    compacted = {"message_uid": "a1", "active": 0, "compacted": 1}
    _message(conn, "s1", "assistant", "Two tests fail.", 1004.0, **compacted)
    _message(conn, "s1", "user", "Undone turn", 1005.0, active = 0, compacted = 0)
    _session(conn, "s1b", 1100.0, parent_session_id = "s1", cwd = _APP)
    _message(conn, "s1b", "user", "Summary of earlier turns", 1100.0, _compressed_summary = 1)
    _message(conn, "s1b", "assistant", "Two tests fail.", 1004.0, message_uid = "a1")
    _message(conn, "s1b", "user", "\x00json:" + json.dumps(prompt), 1101.0)
    _message(conn, "s1b", "assistant", "Fixed.", 1102.0, finish_reason = "stop")
    delegate = json.dumps({"_delegate_from": "s1"})
    _session(conn, "sub", 1003.0, parent_session_id = "s1", model_config = delegate)
    _message(conn, "sub", "user", "Subagent task", 1003.5)
    _session(conn, "tool1", 1003.0, parent_session_id = "s1", source = "tool")
    _message(conn, "tool1", "user", "Tool session", 1003.5)
    _session(conn, "empty", 900.0, cwd = _APP)
    _session(conn, "tg", 2000.0, source = "telegram", title = None, last_activity_at = 2005.0)
    _message(conn, "tg", "user", "Hello from Telegram", 2001.0)
    _message(conn, "tg", "assistant", "Hi!", 2002.0)
    conn.commit()
    conn.close()


def test_hermes_lists_chats_by_folder_and_skips_children(home):
    _fixture(home)
    projects = {p.slug: [s.name for s in p.sessions] for p in hermes.SOURCE.list_projects(home)}
    assert projects == {_APP: ["s1"], None: ["tg"]}
    assert hermes.SOURCE.session_count() == 2


def test_hermes_reads_the_compression_lineage_once(home):
    _fixture(home)
    transcript = hermes.SOURCE.read_transcript(home / "state.db" / "s1", "t1", "s1")
    messages = transcript.messages
    assert (transcript.title, messages[0]["createdAt"]) == ("Fix tests", 1001000)
    assert [m["role"] for m in messages] == ["user", "assistant", "assistant", "user", "assistant"]
    c = messages[1]["content"][0]
    assert (c["toolName"], c["args"], c["result"]) == (
        "terminal",
        {"command": "pytest"},
        "2 failed",
    )
    image = {"type": "image", "image": "data:image/png;base64,AAA="}
    assert messages[3]["content"] == [image, {"type": "text", "text": "Fix them"}]
    assert transcript.updated_at_ms >= 1102000


def test_hermes_run_import_round_trip(home):
    _fixture(home)
    assert run_import(hermes.SOURCE).new_chats == 2
    chat, rows = _chat(hermes.SOURCE, "s1")
    assert (chat["title"], chat["projectId"]) == ("Fix tests", project_id_for(hermes.SOURCE, _APP))
    expected = ["Run the tests", "2 failed", "Two tests fail.", None, "Fix them", "Fixed."]
    assert _texts(rows) == expected
    chat, rows = _chat(hermes.SOURCE, "tg")
    assert (chat["title"], chat["projectId"]) == ("Hello from Telegram", None)
    assert _texts(rows) == ["Hello from Telegram", "Hi!"]
    assert _chat(hermes.SOURCE, "sub")[0] is None
    assert run_import(hermes.SOURCE).new_chats == 0


def test_hermes_reimport_picks_up_an_answer_after_an_undo(home):
    conn = _db(home / "state.db")

    def step(*message):
        if message:
            _message(conn, "u", *message)
        conn.commit()
        run_import(hermes.SOURCE)
        return set(_texts(_chat(hermes.SOURCE, "u")[1]))

    _session(conn, "u", 1000.0, cwd = _APP, title = "Undo")
    _message(conn, "u", "user", "Hi", 1001.0)
    _message(conn, "u", "assistant", "Old answer", 1002.0)
    step()
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Old answer'")
    assert "New answer" in step("assistant", "New answer", 1003.0)
    assert {"New answer", "Thanks"} <= step("user", "Thanks", 1004.0)


def test_hermes_reimport_keeps_turns_between_two_undos(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Undo")
    for role, text, ts in (("user", "Hi", 1.0), ("assistant", "Old answer", 2.0)):
        _message(conn, "u", role, text, ts)
    conn.commit()
    run_import(hermes.SOURCE)
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Old answer'")
    for role, text, ts in (
        ("assistant", "New answer", 3.0),
        ("user", "Thanks", 4.0),
        ("assistant", "Temp", 5.0),
    ):
        _message(conn, "u", role, text, ts)
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Temp'")
    _message(conn, "u", "assistant", "Revised", 6.0)
    conn.commit()
    run_import(hermes.SOURCE)
    assert {"New answer", "Thanks", "Revised"} <= set(_texts(_chat(hermes.SOURCE, "u")[1]))


def _attached(*paths):
    notes = "\n".join(f"[Image attached at: {path}]" for path in paths)
    return f"What is wrong here?\n\n{notes}" + "\n[screenshot]" * len(paths)


def test_hermes_keeps_images_attached_by_path(home, tmp_path):
    shot = tmp_path / "shot.png"
    shot.write_bytes(base64.b64decode(PNG))
    pasted = home / "images" / "clip_1.png"
    pasted.parent.mkdir()
    pasted.write_bytes(base64.b64decode(PNG))
    notes = tmp_path / "notes.png"
    notes.write_text("not an image")
    conn = _db(home / "state.db")
    _session(conn, "v", 1000.0, cwd = _APP)
    _message(conn, "v", "user", _attached(shot, pasted), 1001.0)
    _message(conn, "v", "assistant", "A red square.", 1002.0)
    _message(conn, "v", "user", _attached(shot, tmp_path / "gone.png", notes), 1003.0)
    conn.commit()
    run_import(hermes.SOURCE)
    rows = _chat(hermes.SOURCE, "v")[1]
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    assert rows[0]["content"] == [image, image, {"type": "text", "text": "What is wrong here?"}]
    kept = f"What is wrong here?\n\n[Image attached at: {tmp_path / 'gone.png'}]\n"
    kept += f"[Image attached at: {notes}]\n[screenshot]\n[screenshot]"
    assert rows[2]["content"] == [image, {"type": "text", "text": kept}]
    assert run_import(hermes.SOURCE).messages == 0
    assert hermes.SOURCE.read_transcript(home / "state.db" / "v", "t", "v").title == (
        "What is wrong here?"
    )


def test_hermes_reimport_adds_images_to_chats_imported_without_them(home, tmp_path):
    shot = tmp_path / "shot.png"
    conn = _db(home / "state.db")
    _session(conn, "v", 1000.0, cwd = _APP)
    _message(conn, "v", "user", _attached(shot), 1001.0)
    _message(conn, "v", "assistant", "A red square.", 1002.0)
    conn.commit()
    run_import(hermes.SOURCE)
    assert _chat(hermes.SOURCE, "v")[1][0]["content"] == [{"type": "text", "text": _attached(shot)}]
    shot.write_bytes(base64.b64decode(PNG))
    run_import(hermes.SOURCE)
    rows = _chat(hermes.SOURCE, "v")[1]
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    assert rows[0]["content"] == [image, {"type": "text", "text": "What is wrong here?"}]
    assert _texts(rows) == [None, "What is wrong here?", "A red square."]
    shot.unlink()
    assert run_import(hermes.SOURCE).messages == 0
    assert _chat(hermes.SOURCE, "v")[1][0]["content"][0] == image


def test_hermes_skips_attachment_paths_that_are_not_bounded_files(home, tmp_path, monkeypatch):
    paths = [tmp_path / "big.png", tmp_path]
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "pipe.png")
        paths += [tmp_path / "pipe.png", Path("/dev/zero")]
    paths[0].write_bytes(base64.b64decode(PNG) + bytes(64))
    monkeypatch.setattr(hermes, "MAX_BACKGROUND_IMAGE_BYTES", 64)
    conn = _db(home / "state.db")
    _session(conn, "d", 1000.0, cwd = _APP)
    text = _attached(*paths)
    _message(conn, "d", "user", text, 1001.0)
    conn.commit()
    run_import(hermes.SOURCE)
    assert _chat(hermes.SOURCE, "d")[1][0]["content"] == [{"type": "text", "text": text}]


@pytest.mark.parametrize("change", ["one_gone", "both_gone", "overwritten", "cleared_in_studio"])
def test_hermes_undo_replay_keeps_imported_images(home, tmp_path, change):
    shots = [tmp_path / "a.png", tmp_path / "b.png"]
    for shot in shots:
        shot.write_bytes(base64.b64decode(PNG))
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP)
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Old answer", 2.0, active = 0)
    _message(conn, "u", "user", _attached(*shots), 3.0)
    _message(conn, "u", "assistant", "Temp", 4.0)
    conn.commit()
    run_import(hermes.SOURCE)
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    text = {"type": "text", "text": "What is wrong here?"}
    expected = [image, image, text]
    if change == "cleared_in_studio":
        turn = _chat(hermes.SOURCE, "u")[1][1]
        expected = [text]
        studio_db.sync_chat_messages(turn["threadId"], [{**turn, "content": expected}])
    if change in ("overwritten", "cleared_in_studio"):
        shots[0].write_bytes(base64.b64decode(PNG) + b"changed")
    else:
        for shot in shots[: 1 if change == "one_gone" else 2]:
            shot.unlink()
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Temp'")
    _message(conn, "u", "assistant", "A red square.", 5.0)
    conn.commit()
    run_import(hermes.SOURCE)
    rows = _chat(hermes.SOURCE, "u")[1]
    assert rows[1]["content"] == expected
    assert "A red square." in _texts(rows)


def test_hermes_reads_profiles(home):
    conn = _db(home / "profiles" / "coder" / "state.db")
    _session(conn, "p1", 10.0, cwd = "/Users/me/code/lib")
    _message(conn, "p1", "user", "Profile chat", 11.0)
    conn.commit()
    assert [p.slug for p in hermes.SOURCE.list_projects(home)] == ["/Users/me/code/lib"]


def test_hermes_mcp_servers_from_config(home):
    (home / "config.yaml").write_text(
        "mcp_servers: {time: {command: uvx, args: [mcp-server-time]},"
        " notion: {url: 'https://mcp.notion.com/mcp', headers: {Authorization: Bearer x}},"
        " off: {command: npx, enabled: false}}"
    )
    servers = {s.name: s for s in MCP_READERS["hermes"]()}
    assert sorted(servers) == ["notion", "time"]
    assert servers["notion"].headers == {"Authorization": "Bearer x"}
    assert servers["time"].local
