# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import json
import os
import sqlite3
import sys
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


def test_hermes_reimport_keeps_new_turns_after_consecutive_earlier_undos(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Undo")
    for role, text, ts in (
        ("user", "Hi", 1.0),
        ("assistant", "A1", 2.0),
        ("user", "Q2", 3.0),
        ("assistant", "A2", 4.0),
    ):
        _message(conn, "u", role, text, ts)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 4

    # First /undo removes the latest turn (id=4), imported before the next undo.
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'A2'")
    conn.commit()
    run_import(hermes.SOURCE)

    # Second /undo walks backward to earlier ids (id=2, 3), leaving MAX(id) unchanged.
    conn.execute("UPDATE messages SET active = 0 WHERE content IN ('A1', 'Q2')")
    _message(conn, "u", "assistant", "New A1", 5.0)
    _message(conn, "u", "user", "Follow-up", 6.0)
    conn.commit()
    summary = run_import(hermes.SOURCE)
    assert summary.messages == 2
    assert {"New A1", "Follow-up"} <= set(_texts(_chat(hermes.SOURCE, "u")[1]))


def test_hermes_legacy_multi_undo_checkpoint_preserves_studio_edits(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy undo")
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Old A1", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "Old Q2", 3.0, active = 0, compacted = 0)
    _message(conn, "u", "assistant", "New A1", 4.0)
    _message(conn, "u", "user", "Follow-up", 5.0)
    conn.commit()

    assert run_import(hermes.SOURCE).messages == 3
    chat, rows = _chat(hermes.SOURCE, "u")
    followup = next(r for r in rows if r["content"][0].get("text") == "Follow-up")
    edited = {**followup, "content": [{"type": "text", "text": "Follow-up (edited)"}]}
    studio_db.sync_chat_messages(chat["id"], [edited], prune_missing = False)

    # Simulate a pre-fix checkpoint that recorded only MAX(id) for multiple undone rows.
    studio_db.record_external_import_mark("hermes", "u", 3, "undo3")

    # Unchanged source upgrades the revision without replaying or overwriting Studio edits.
    summary = run_import(hermes.SOURCE)
    assert summary.messages == 0
    assert studio_db.get_external_import_mark("hermes", "u") == (5, "id:2,3")
    assert "Follow-up (edited)" in _texts(_chat(hermes.SOURCE, "u")[1])
    assert "Follow-up" not in _texts(_chat(hermes.SOURCE, "u")[1])

    # A subsequent turn still imports while keeping the Studio edit intact.
    _message(conn, "u", "assistant", "Reply", 6.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 1
    texts = _texts(_chat(hermes.SOURCE, "u")[1])
    assert "Follow-up (edited)" in texts and "Reply" in texts


def test_hermes_legacy_non_undo_migration_does_not_resurrect_deleted_turn(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy delete")
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Answer", 2.0)
    _message(conn, "u", "user", "Follow-up", 3.0)
    conn.commit()

    assert run_import(hermes.SOURCE).messages == 3
    chat, rows = _chat(hermes.SOURCE, "u")
    kept = [r for r in rows if r["content"][0].get("text") != "Follow-up"]
    studio_db.sync_chat_messages(chat["id"], kept, prune_missing = True)
    studio_db.record_external_import_mark("hermes", "u", 3, "")

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 0
    assert studio_db.get_external_import_mark("hermes", "u") == (3, "id")
    assert "Follow-up" not in _texts(_chat(hermes.SOURCE, "u")[1])


def test_hermes_legacy_single_undo_migration_does_not_resurrect_deleted_turn(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy single undo delete")
    _message(conn, "u", "user", "M1", 1.0)
    _message(conn, "u", "assistant", "M2", 2.0)
    _message(conn, "u", "user", "M3", 3.0)
    _message(conn, "u", "assistant", "M4", 4.0, active = 0, compacted = 0)
    conn.commit()

    assert run_import(hermes.SOURCE).messages == 3
    chat, rows = _chat(hermes.SOURCE, "u")
    kept = [r for r in rows if r["content"][0].get("text") != "M3"]
    studio_db.sync_chat_messages(chat["id"], kept, prune_missing = True)
    studio_db.record_external_import_mark("hermes", "u", 3, "undo4")

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 0
    assert studio_db.get_external_import_mark("hermes", "u") == (3, "id:4")
    assert "M3" not in _texts(_chat(hermes.SOURCE, "u")[1])


def test_hermes_rebase_does_not_resurrect_untombstoned_deleted_turn(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Rebase delete")
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Old A1", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "Old Q2", 3.0, active = 0, compacted = 0)
    _message(conn, "u", "assistant", "Keep", 4.0)
    _message(conn, "u", "user", "ToUndo", 5.0)
    conn.commit()

    assert run_import(hermes.SOURCE).messages == 3
    chat, rows = _chat(hermes.SOURCE, "u")
    # Delete message 4 via untombstoned pruning, then undo 5 externally and append 6.
    kept = [r for r in rows if r["content"][0].get("text") != "Keep"]
    studio_db.sync_chat_messages(chat["id"], kept, prune_missing = True)
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'ToUndo'")
    _message(conn, "u", "user", "Fresh", 6.0)
    conn.commit()

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 1
    texts = _texts(_chat(hermes.SOURCE, "u")[1])
    assert "Fresh" in texts
    assert "Keep" not in texts


def test_hermes_legacy_undo_checkpoint_imports_new_reply_after_mid_thread_undo(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy mid undo")
    _message(conn, "u", "user", "M1", 1.0)
    _message(conn, "u", "assistant", "M2", 2.0)
    _message(conn, "u", "user", "M3", 3.0)
    _message(conn, "u", "assistant", "M4", 4.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M5", 5.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 4
    studio_db.record_external_import_mark("hermes", "u", 4, "undo4")

    # Undo M3 and append M6 while still carrying legacy checkpoint (4, "undo4").
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'M3'")
    _message(conn, "u", "assistant", "M6", 6.0)
    conn.commit()

    run_import(hermes.SOURCE)
    _, rows = _chat(hermes.SOURCE, "u")
    by_text = {r["content"][0].get("text"): r for r in rows}
    assert "M6" in by_text
    assert by_text["M5"]["parentId"] == by_text["M2"]["id"]
    assert by_text["M6"]["parentId"] == by_text["M5"]["id"]


def test_hermes_reparents_surviving_stored_turn_without_overwriting_edits(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Reparent")
    _message(conn, "u", "user", "M1", 1.0)
    _message(conn, "u", "assistant", "M2", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M3", 3.0)
    _message(conn, "u", "assistant", "M4", 4.0)
    _message(conn, "u", "user", "M5", 5.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 4

    chat, rows = _chat(hermes.SOURCE, "u")
    m5 = next(r for r in rows if r["content"][0].get("text") == "M5")
    studio_db.sync_chat_messages(
        chat["id"],
        [{**m5, "content": [{"type": "text", "text": "M5 (edited)"}]}],
        prune_missing = False,
    )

    # Undo M4 and append M6: M5 must reparent from M4 to M3 while keeping its Studio edit.
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'M4'")
    _message(conn, "u", "assistant", "M6", 6.0)
    conn.commit()

    run_import(hermes.SOURCE)
    _, rows = _chat(hermes.SOURCE, "u")
    by_text = {r["content"][0].get("text"): r for r in rows}
    assert "M5 (edited)" in by_text and "M5" not in by_text
    assert by_text["M5 (edited)"]["parentId"] == by_text["M3"]["id"]
    assert by_text["M6"]["parentId"] == by_text["M5 (edited)"]["id"]


def test_hermes_reactivating_earliest_undone_turn_imports_and_reparents(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Reactivate")
    _message(conn, "u", "user", "M1", 1.0)
    _message(conn, "u", "assistant", "M2", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M3", 3.0)
    _message(conn, "u", "assistant", "M4", 4.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M5", 5.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 3

    # Reactivate earliest undone row M2 -> visible [1, 2, 3, 5], undone {4}.
    conn.execute("UPDATE messages SET active = 1 WHERE content = 'M2'")
    conn.commit()

    run_import(hermes.SOURCE)
    _, rows = _chat(hermes.SOURCE, "u")
    by_text = {r["content"][0].get("text"): r for r in rows}
    assert "M2" in by_text
    assert by_text["M2"]["parentId"] == by_text["M1"]["id"]
    assert by_text["M3"]["parentId"] == by_text["M2"]["id"]
    assert by_text["M5"]["parentId"] == by_text["M3"]["id"]


def test_hermes_legacy_undo_checkpoint_imports_reactivated_earlier_turn(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy reactivate")
    _message(conn, "u", "user", "M1", 1.0)
    _message(conn, "u", "assistant", "M2", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M3", 3.0)
    _message(conn, "u", "assistant", "M4", 4.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M5", 5.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 3
    studio_db.record_external_import_mark("hermes", "u", 3, "undo4")

    # Reactivate M2 before upgrading from legacy checkpoint (3, "undo4").
    conn.execute("UPDATE messages SET active = 1 WHERE content = 'M2'")
    conn.commit()

    run_import(hermes.SOURCE)
    _, rows = _chat(hermes.SOURCE, "u")
    by_text = {r["content"][0].get("text"): r for r in rows}
    assert "M2" in by_text
    assert by_text["M2"]["parentId"] == by_text["M1"]["id"]
    assert by_text["M3"]["parentId"] == by_text["M2"]["id"]
    assert by_text["M5"]["parentId"] == by_text["M3"]["id"]


def test_hermes_legacy_undo_checkpoint_still_imports_after_second_earlier_undo(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy consecutive undo")
    for role, text, ts in (
        ("user", "Hi", 1.0),
        ("assistant", "A1", 2.0),
        ("user", "Q2", 3.0),
        ("assistant", "A2", 4.0),
    ):
        _message(conn, "u", role, text, ts)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 4

    # First undo under legacy checkpoint format "(3, 'undo4')".
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'A2'")
    conn.commit()
    studio_db.record_external_import_mark("hermes", "u", 3, "undo4")

    # Second earlier undo + new turns before upgrading the mark.
    conn.execute("UPDATE messages SET active = 0 WHERE content IN ('A1', 'Q2')")
    _message(conn, "u", "assistant", "New A1", 5.0)
    _message(conn, "u", "user", "Follow-up", 6.0)
    conn.commit()

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 2
    assert studio_db.get_external_import_mark("hermes", "u") == (6, "id:2,3,4")
    assert {"New A1", "Follow-up"} <= set(_texts(_chat(hermes.SOURCE, "u")[1]))


def test_hermes_distinct_undo_sets_with_same_bounds_and_count_do_not_collide(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Same bounds")
    _message(conn, "u", "user", "M1", 1.0)
    _message(conn, "u", "assistant", "M2", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "M3", 3.0, active = 0, compacted = 0)
    _message(conn, "u", "assistant", "M4", 4.0)
    _message(conn, "u", "user", "M5", 5.0, active = 0, compacted = 0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 2

    # Change undone set from {2, 3, 5} to {2, 4, 5}: same MAX, MIN, COUNT but different set.
    conn.execute("UPDATE messages SET active = 1 WHERE content = 'M3'")
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'M4'")
    conn.commit()
    summary = run_import(hermes.SOURCE)
    assert summary.messages == 1
    assert "M3" in _texts(_chat(hermes.SOURCE, "u")[1])


def test_hermes_reimport_does_not_skip_new_turn_before_earliest_undo(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Pre-undo turn")
    _message(conn, "u", "user", "First", 1.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 1

    # Between imports: turn 2 is added, turns 3 and 4 are undone, and turn 5 is appended.
    _message(conn, "u", "assistant", "Before undo", 2.0)
    _message(conn, "u", "user", "Undone Q", 3.0, active = 0, compacted = 0)
    _message(conn, "u", "assistant", "Undone A", 4.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "After undo", 5.0)
    conn.commit()

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 2
    assert {"First", "Before undo", "After undo"} <= set(_texts(_chat(hermes.SOURCE, "u")[1]))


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


def test_hermes_reads_a_path_only_for_its_screenshot_marker(home, tmp_path):
    shot, other, late = tmp_path / "shot.png", tmp_path / "other.png", tmp_path / "late.png"
    shot.write_bytes(base64.b64decode(PNG))
    bmp = tmp_path / "a.bmp"
    bmp.write_bytes(b"BM" + bytes(64))
    gif = tmp_path / "a b.gif"
    gif.write_bytes(base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"))
    other.write_bytes(base64.b64decode(PNG) + b"2")
    note, bare = f"[Image attached at: {shot}]", f"[Image attached: {shot}]"
    inline = [
        {"type": "text", "text": f"Inline\n\n{note}"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
    ]
    turns = [
        f"[screenshot detail=low]\nFirst\n\n[Image attached at: {late}]",
        f"Typed\n\n{note}",
        hermes._CONTENT_JSON_PREFIX + json.dumps(inline),
        f"Extra\n\n{note}\n{note}\n[screenshot]",
        f"Surplus\n\n{note}\n[screenshot]\n[screenshot]",
        f"Bitmap\n\n[Image attached at: {bmp}]\n[screenshot]",
        f"Two\n\n{bare}\n[Image attached at: {other}]\n{note}\n[screenshot]\n[screenshot]\n[screenshot]",
        f"Desktop\n@image:{other}\n@image:`{gif}`\n[screenshot]\n[screenshot]",
    ]
    conn = _db(home / "state.db")
    _session(conn, "m", 1000.0, cwd = _APP)
    for n, turn in enumerate(turns):
        _message(conn, "m", "user", turn, 1001.0 + n)
    conn.commit()
    run_import(hermes.SOURCE)
    assert _chat(hermes.SOURCE, "m")[0]["title"] == "[screenshot detail=low]"
    assert run_import(hermes.SOURCE).messages == 0

    late.write_bytes(base64.b64decode(PNG))
    run_import(hermes.SOURCE)
    thread, rows = _chat(hermes.SOURCE, "m")
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    second = {
        "type": "image",
        "image": "data:image/png;base64," + base64.b64encode(other.read_bytes()).decode(),
    }
    assert thread["title"] == "First"
    assert [m["content"] for m in rows] == [
        [image, {"type": "text", "text": "First"}],
        [{"type": "text", "text": f"Typed\n\n{note}"}],
        [image, {"type": "text", "text": f"Inline\n\n{note}"}],
        [{"type": "text", "text": f"Extra\n\n{note}\n{note}\n[screenshot]"}],
        [{"type": "text", "text": f"Surplus\n\n{note}\n[screenshot]\n[screenshot]"}],
        [{"type": "text", "text": f"Bitmap\n\n[Image attached at: {bmp}]\n[screenshot]"}],
        [second, image, {"type": "text", "text": f"Two\n\n{bare}\n[screenshot]"}],
        [
            second,
            {
                "type": "image",
                "image": "data:image/gif;base64," + base64.b64encode(gif.read_bytes()).decode(),
            },
            {"type": "text", "text": "Desktop"},
        ],
    ]


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX symlink traversal")
@pytest.mark.parametrize(
    "session", ["telegram", "desktop", "desktop_branch", "nested_branch", "orphaned_branch"]
)
def test_hermes_reads_only_its_own_files_for_a_messaging_session(
    home, tmp_path, monkeypatch, session
):
    outside, kept = tmp_path / "outside.png", home / "native-inputs" / "abc" / "kept.png"
    kept.parent.mkdir(parents = True)
    for shot in (outside, kept):
        shot.write_bytes(base64.b64decode(PNG))
    link = home / "native-inputs" / "link.png"
    link.symlink_to(outside)
    (home / "native-inputs" / "deep").symlink_to(tmp_path / "a" / "b", target_is_directory = True)
    (tmp_path / "a" / "b").mkdir(parents = True)
    (tmp_path / "a" / "up.png").write_bytes(base64.b64decode(PNG))
    up = f"{home}/native-inputs/deep/../up.png"
    conn = _db(home / "state.db")

    def branch(of):
        return {"parent_session_id": of, "model_config": json.dumps({"_branched_from": of})}

    if session in ("desktop_branch", "nested_branch"):
        _session(conn, "t", 900.0, source = "telegram")
    if session == "nested_branch":
        _session(conn, "m", 950.0, source = "desktop", **branch("t"))
    source = "telegram" if session == "telegram" else "desktop"
    # Deleting the parent clears parent_session_id; the _branched_from marker stays.
    parent = {
        "desktop_branch": branch("t"),
        "nested_branch": branch("m"),
        "orphaned_branch": {**branch("t"), "parent_session_id": None},
    }.get(session, {})
    _session(conn, "g", 1000.0, source = source, **parent)
    for n, shot in enumerate((outside, link, up, kept)):
        _message(conn, "g", "user", _attached(shot), 1001.0 + n)
    conn.commit()
    resolved = []
    realpath = os.path.realpath
    monkeypatch.setattr(
        os.path, "realpath", lambda p, *a, **k: resolved.append(str(p)) or realpath(p, *a, **k)
    )
    run_import(hermes.SOURCE)
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    read = [image, {"type": "text", "text": "What is wrong here?"}]
    local = session == "desktop"
    assert [m["content"] for m in _chat(hermes.SOURCE, "g")[1]] == [
        read if local else [{"type": "text", "text": _attached(outside)}],
        read if local else [{"type": "text", "text": _attached(link)}],
        read if local else [{"type": "text", "text": _attached(up)}],
        read,
    ]
    # An outside path is refused by name, before anything touches it.
    assert local or str(outside) not in resolved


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


def test_hermes_undo_replay_adds_an_image_that_appeared(home, tmp_path):
    shot = tmp_path / "a.png"
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP)
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Old answer", 2.0, active = 0)
    _message(conn, "u", "user", _attached(shot), 3.0)
    _message(conn, "u", "assistant", "Temp", 4.0)
    conn.commit()
    run_import(hermes.SOURCE)
    shot.write_bytes(base64.b64decode(PNG))
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Temp'")
    _message(conn, "u", "assistant", "A red square.", 5.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 2
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    rows = _chat(hermes.SOURCE, "u")[1]
    assert rows[1]["content"] == [image, {"type": "text", "text": "What is wrong here?"}]


def test_hermes_reparent_and_image_upgrade_land_in_same_sync(home, tmp_path):
    shot = tmp_path / "a.png"
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP)
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Middle", 2.0)
    _message(conn, "u", "user", _attached(shot), 3.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 3

    # Simultaneously: the image appears on disk AND message 2 is undone, reparenting message 3 -> 1.
    shot.write_bytes(base64.b64decode(PNG))
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Middle'")
    conn.commit()

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 1
    rows = {r["id"]: r for r in _chat(hermes.SOURCE, "u")[1]}
    image = {"type": "image", "image": f"data:image/png;base64,{PNG}"}
    msg1 = next(r for r in rows.values() if r["content"] == [{"type": "text", "text": "Hi"}])
    msg3 = next(
        r
        for r in rows.values()
        if r["content"] == [image, {"type": "text", "text": "What is wrong here?"}]
    )
    assert msg3["parentId"] == msg1["id"]
    assert run_import(hermes.SOURCE).messages == 0

    # If the user edits message 3 in Studio before another reparent, the edit survives.
    edited_content = [{"type": "text", "text": "Edited in Studio"}]
    studio_db.sync_chat_messages(
        msg3["threadId"], [{**msg3, "content": edited_content}], prune_missing = False
    )
    conn.execute("UPDATE messages SET active = 1 WHERE content = 'Middle'")
    conn.commit()
    run_import(hermes.SOURCE)
    rows = {r["id"]: r for r in _chat(hermes.SOURCE, "u")[1]}
    msg2 = next(r for r in rows.values() if r["content"] == [{"type": "text", "text": "Middle"}])
    assert rows[msg3["id"]]["content"] == edited_content
    assert rows[msg3["id"]]["parentId"] == msg2["id"]


def test_hermes_reparent_and_late_tool_result_emit_single_update(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP)
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Middle", 2.0)
    _message(conn, "u", "assistant", "", 3.0, tool_calls = json.dumps([call]))
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 3

    # Undo Middle while the open tool call on message 3 gets its late tool result.
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Middle'")
    _message(conn, "u", "tool", "done", 4.0, tool_call_id = "c1")
    conn.commit()

    summary = run_import(hermes.SOURCE)
    assert summary.messages == 1
    rows = {r["id"]: r for r in _chat(hermes.SOURCE, "u")[1]}
    msg1 = next(r for r in rows.values() if r["content"] == [{"type": "text", "text": "Hi"}])
    msg3 = next(r for r in rows.values() if r["content"][0].get("type") == "tool-call")
    assert msg3["parentId"] == msg1["id"]
    assert msg3["content"][0]["result"] == "done"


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


def test_hermes_legacy_multi_undo_migration_does_not_resurrect_deleted_turn(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Legacy multi undo delete")
    _message(conn, "u", "user", "Hi", 1.0)
    _message(conn, "u", "assistant", "Old A1", 2.0, active = 0, compacted = 0)
    _message(conn, "u", "user", "Old Q2", 3.0, active = 0, compacted = 0)
    _message(conn, "u", "assistant", "New A1", 4.0)
    _message(conn, "u", "user", "Follow-up", 5.0)
    conn.commit()
    assert run_import(hermes.SOURCE).messages == 3
    chat, rows = _chat(hermes.SOURCE, "u")
    kept = [r for r in rows if r["content"][0].get("text") != "Follow-up"]
    studio_db.sync_chat_messages(chat["id"], kept, prune_missing = True)
    studio_db.record_external_import_mark("hermes", "u", 3, "undo3")

    assert run_import(hermes.SOURCE).messages == 0
    assert "Follow-up" not in _texts(_chat(hermes.SOURCE, "u")[1])


def test_hermes_unchanged_reimport_skips_parent_walks_for_deleted_rows(home, monkeypatch):
    import core.external_import as external_import

    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = _APP, title = "Many deleted")
    for i in range(60):
        _message(conn, "u", "user" if i % 2 == 0 else "assistant", f"M{i}", float(i + 1))
    conn.commit()
    run_import(hermes.SOURCE)
    chat, rows = _chat(hermes.SOURCE, "u")
    studio_db.sync_chat_messages(chat["id"], rows[:2], prune_missing = True)

    walks = []
    real = external_import._reseat_parent
    monkeypatch.setattr(external_import, "_reseat_parent", lambda *a: walks.append(a) or real(*a))
    assert run_import(hermes.SOURCE).messages == 0
    assert walks == []
