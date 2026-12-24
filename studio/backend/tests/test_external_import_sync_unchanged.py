# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The background sync reads a session again only after its files or its chat in Studio changed."""

import json
import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest

import core.external_import as external_import
import storage.studio_db as studio_db
from core.external_import import claude, hermes, sources, sync, thread_id_for

STAMP = "2026-08-01T10:00:00Z"
OLD = 1_780_000_000


def _write(
    path: Path,
    records: list[dict],
    mtime: int = OLD,
) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding = "utf-8")
    os.utime(path, (mtime, mtime))
    return path


def _claude(
    text,
    uuid = "u1",
    cwd = "/Users/me/app",
):
    message = {"role": "user", "content": text}
    return {"type": "user", "uuid": uuid, "timestamp": STAMP, "cwd": cwd, "message": message}


def _codex(text):
    payload = {"type": "user_message", "message": text}
    return {"timestamp": STAMP, "type": "event_msg", "payload": payload}


def _codex_meta(sid, **extra):
    payload = {"id": sid, "cwd": "/Users/me/app", "source": "cli", **extra}
    return {"timestamp": STAMP, "type": "session_meta", "payload": payload}


def _rollout(home, sid):
    return home / "sessions/2026/08/01" / f"rollout-2026-08-01T10-00-00-{sid}.jsonl"


def _jan(text):
    return {"id": "m1", "role": "user", "content": [{"type": "text", "text": {"value": text}}]}


# {source: (session id, its file in the source's home, records holding one prompt)}
SESSIONS = {
    "claude": ("s1", "projects/-Users-me-app/s1.jsonl", [_claude("Fix it")]),
    "codex": (
        "s1",
        "sessions/2026/08/01/rollout-2026-08-01T10-00-00-s1.jsonl",
        [_codex_meta("s1"), _codex("Fix it")],
    ),
    "jan": ("s1", "threads/s1/messages.jsonl", [_jan("Fix it")]),
    "pi": (
        "s1",
        "sessions/app/x_s1.jsonl",
        [
            {"type": "session", "cwd": "/Users/me/app"},
            {
                "type": "message",
                "id": "e1",
                "timestamp": STAMP,
                "message": {"role": "user", "content": "Fix it"},
            },
        ],
    ),
    "gemini": (
        "session-s1",
        "tmp/app/chats/session-s1.jsonl",
        [
            {"sessionId": "s1"},
            {"id": "m1", "type": "user", "timestamp": STAMP, "content": "Fix it"},
        ],
    ),
    "dsh": (
        "s1",
        "sessions/app/s1/session.jsonl",
        [
            {"type": "session", "cwd": "/Users/me/app"},
            {
                "type": "user/message",
                "data": {
                    "id": "m1",
                    "source": {"kind": "user"},
                    "content": [{"type": "text", "text": "Fix it"}],
                },
            },
        ],
    ),
}


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.delenv("PI_CODING_AGENT_SESSION_DIR", raising = False)
    for key in SESSIONS:
        monkeypatch.setenv(sources()[key].home_env[0], str(tmp_path / key))
    return tmp_path


@pytest.fixture
def reads(monkeypatch):
    """Names of the session files read since the last look."""
    seen = []
    real = external_import._import_session

    def counted(source, path, *args, **kwargs):
        seen.append(path.name)
        return real(source, path, *args, **kwargs)

    monkeypatch.setattr(external_import, "_import_session", counted)

    def taken():
        names, seen[:] = list(seen), []
        return names

    return taken


def _sync(key):
    return sync.import_source(key, automatic = True)


def _start(studio, key, reads):
    """One imported session a first sync has already read without finding anything new."""
    sid, file, records = SESSIONS[key]
    path = _write(studio / key / file, records)
    assert sync.import_source(key).messages == 1
    assert _sync(key).messages == 0
    assert reads() == [path.name] * 2
    return path, thread_id_for(sources()[key], sid)


def _texts(thread_id):
    return [
        part["text"]
        for message in studio_db.list_chat_messages(thread_id)
        for part in message["content"]
    ]


@pytest.mark.parametrize("key", SESSIONS)
def test_an_unchanged_session_is_not_read_again(studio, reads, key):
    path, _ = _start(studio, key, reads)

    again = _sync(key)

    assert reads() == []
    assert (again.chats, again.new_chats, again.messages, again.skipped) == (1, 0, 0, 0)
    assert (again.projects, again.warnings) == (0 if key == "jan" else 1, [])
    # A manual import still reads everything, and so does the sync after it.
    assert sync.import_source(key).chats == 1
    assert _sync(key).chats == 1
    assert reads() == [path.name] * 2


@pytest.mark.parametrize("key", SESSIONS)
def test_a_changed_session_is_read_again(studio, reads, key):
    path, _ = _start(studio, key, reads)
    os.utime(path, (OLD + 60, OLD + 60))

    _sync(key)

    assert reads() == [path.name]


def test_appended_turns_arrive(studio, reads):
    path, thread_id = _start(studio, "claude", reads)
    _write(path, [_claude("Fix it"), _claude("And that", "u2")], OLD)

    assert _sync("claude").messages == 1
    assert sorted(_texts(thread_id)) == ["And that", "Fix it"]


def test_a_same_size_replacement_that_keeps_its_time_is_seen(studio, reads):
    path, _ = _start(studio, "claude", reads)
    copy = _write(path.with_name("copy.tmp"), [_claude("Fix me")])
    assert copy.stat().st_size == path.stat().st_size
    os.replace(copy, path)

    _sync("claude")

    assert reads() == [path.name]


def test_a_file_written_moments_ago_is_not_remembered(studio, reads):
    path, _ = _start(studio, "claude", reads)
    soon = time.time() + 60
    os.utime(path, (soon, soon))

    for _ in range(3):
        _sync("claude")

    assert reads() == [path.name] * 3


def test_a_second_file_of_the_same_chat_is_read_after_the_first(studio, reads):
    path, _ = _start(studio, "claude", reads)
    _write(path.parent.with_name("-Users-me-copy") / path.name, [_claude("Fix it")])
    for _ in range(3):
        _sync("claude")
    reads()
    _sync("claude")
    assert reads() == []

    os.utime(path, (OLD + 60, OLD + 60))
    _sync("claude")
    assert reads() == [path.name] * 2


def test_a_codex_fork_is_read_again_when_its_base_changes(studio, reads):
    home = studio / "codex"
    base = _write(_rollout(home, "s1"), [_codex_meta("s1"), _codex("Fix it")])
    fork = _write(
        _rollout(home, "s2"), [_codex_meta("s2", history_base = {"thread_id": "s1"}), _codex("Go")]
    )
    sync.import_source("codex")
    _sync("codex")
    _sync("codex")
    assert reads() == [base.name, fork.name] * 2

    _write(base, [_codex_meta("s1"), _codex("Fix it"), _codex("Then test it")])
    _sync("codex")
    assert reads() == [base.name, fork.name]
    _sync("codex")
    reads()

    base.unlink()
    _sync("codex")
    assert reads() == [fork.name]


def test_a_codex_rename_arrives(studio, reads):
    _, thread_id = _start(studio, "codex", reads)
    _write(studio / "codex/session_index.jsonl", [{"id": "s1", "thread_name": "Header fix"}])

    _sync("codex")

    assert studio_db.get_chat_thread(thread_id)["title"] == "Header fix"


def test_a_jan_rename_arrives(studio, reads):
    _, thread_id = _start(studio, "jan", reads)
    _write(studio / "jan/threads/s1/thread.json", [{"title": "Header fix"}])

    _sync("jan")

    assert studio_db.get_chat_thread(thread_id)["title"] == "Header fix"


def test_a_claude_session_that_moves_folder_is_read_again(studio, reads):
    path, _ = _start(studio, "claude", reads)
    moved = path.parent.with_name("-Users-me-api") / path.name
    moved.parent.mkdir()
    os.replace(path, moved)

    _sync("claude")

    assert reads() == [path.name]


def test_a_chat_changed_in_studio_is_read_again_and_keeps_the_change(studio, reads):
    path, thread_id = _start(studio, "claude", reads)
    studio_db.update_chat_thread(thread_id, {"title": "Mine"})

    _sync("claude")

    assert reads() == [path.name]
    assert studio_db.get_chat_thread(thread_id)["title"] == "Mine"
    _sync("claude")
    assert reads() == []


def test_a_chat_deleted_in_studio_stays_deleted_until_a_manual_import(studio, reads):
    path, thread_id = _start(studio, "claude", reads)
    studio_db.delete_chat_threads([thread_id])

    for expected in ([path.name], []):
        summary = _sync("claude")
        assert (summary.chats, summary.skipped, summary.projects) == (0, 1, 0)
        assert reads() == expected
        assert studio_db.get_chat_thread(thread_id) is None

    assert sync.import_source("claude").new_chats == 1
    assert _texts(thread_id) == ["Fix it"]


def test_a_session_that_warned_is_tried_again(studio, reads):
    path, _ = _start(studio, "gemini", reads)
    broken = _write(path.with_name("session-s2.json"), [{"messages": []}])
    broken.write_text("{", encoding = "utf-8")
    os.utime(broken, (OLD, OLD))

    for _ in range(3):
        assert len(_sync("gemini").warnings) == 1
    assert reads() == [broken.name] * 3


def test_a_session_that_could_not_be_read_is_tried_again(studio, reads, monkeypatch):
    path, _ = _start(studio, "claude", reads)
    os.utime(path, (OLD + 60, OLD + 60))

    def locked(*_args):
        raise OSError("locked")

    source = replace(claude.SOURCE, read_transcript = locked)
    monkeypatch.setattr(sync, "sources", lambda: {"claude": source})
    for _ in range(2):
        assert len(_sync("claude").warnings) == 1
    assert reads() == [path.name] * 2


def test_a_session_whose_project_changes_is_read_again(studio, reads, monkeypatch):
    path, _ = _start(studio, "claude", reads)
    # The folder became a worktree of another checkout; the session file is the same.
    monkeypatch.setattr(claude, "project_root", lambda cwd: "/Users/me/main")

    _sync("claude")

    assert reads() == [path.name]


def test_the_claude_project_list_reads_an_unchanged_session_once(studio, monkeypatch):
    path = _write(studio / "claude/projects/-Users-me-app/s1.jsonl", [_claude("Fix it")])
    opened = []
    real = Path.open
    monkeypatch.setattr(Path, "open", lambda p, *a, **k: opened.append(p) or real(p, *a, **k))
    home = studio / "claude"

    names = [claude.list_projects(home)[0].name for _ in range(3)]
    assert (names, opened.count(path)) == (["/Users/me/app"] * 3, 1)

    _write(path, [_claude("Fix it", cwd = "/Users/me/api")], OLD + 60)
    assert claude.list_projects(home)[0].name == "/Users/me/api"


def test_one_hermes_chat_does_not_read_every_session(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, parent_session_id TEXT,
            started_at REAL, ended_at REAL, end_reason TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
            tool_call_id TEXT, tool_calls TEXT, timestamp REAL);
        INSERT INTO sessions VALUES ('a', 'cli', NULL, 1, 2, 'compression'),
            ('b', 'cli', 'a', 2, 3, 'compression'), ('c', 'cli', 'b', 3, NULL, NULL),
            ('sub', 'tool', 'a', 1, NULL, NULL), ('other', 'cli', NULL, 1, NULL, NULL);
        INSERT INTO messages (session_id, role, content, timestamp) VALUES
            ('a', 'user', 'one', 1), ('b', 'user', 'two', 2), ('c', 'user', 'three', 3),
            ('sub', 'user', 'hidden', 1), ('other', 'user', 'other', 1);
        """
    )
    conn.close()
    tables = []
    real = hermes._lineage
    monkeypatch.setattr(
        hermes, "_lineage", lambda sid, table: tables.append(set(table)) or real(sid, table)
    )

    transcript = hermes.read_transcript(db / "a", "t", "a")

    assert [m["content"][0]["text"] for m in transcript.messages] == ["one", "two", "three"]
    assert tables == [{"a", "b", "c"}]
