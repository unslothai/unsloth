# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sqlite3
from pathlib import Path

import pytest

import storage.studio_db as studio_db
from core.external_import import hermes, project_id_for, run_import, thread_id_for
from core.external_import.setup import MCP_READERS

# sessions / messages as Hermes creates them (persistence/sqlite/_schema_ddl.py).
_SCHEMA = """
    CREATE TABLE sessions (
        id TEXT PRIMARY KEY, runtime_revision INTEGER NOT NULL DEFAULT 0, runtime_generation INTEGER
        NOT NULL DEFAULT 0, source TEXT NOT NULL, created_source TEXT, user_id TEXT, session_key
        TEXT, chat_id TEXT, chat_type TEXT, thread_id TEXT, display_name TEXT, origin_json TEXT,
        expiry_finalized INTEGER DEFAULT 0, model TEXT, model_config TEXT, system_prompt TEXT,
        system_prompt_hash TEXT, parent_session_id TEXT, started_at REAL NOT NULL, ended_at REAL,
        end_reason TEXT, message_count INTEGER DEFAULT 0, tool_call_count INTEGER DEFAULT 0,
        input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, cache_read_tokens INTEGER
        DEFAULT 0, cache_write_tokens INTEGER DEFAULT 0, reasoning_tokens INTEGER DEFAULT 0, cwd
        TEXT, git_branch TEXT, git_repo_root TEXT, git_metadata_generation INTEGER NOT NULL DEFAULT
        0, billing_provider TEXT, billing_base_url TEXT, billing_mode TEXT, estimated_cost_usd REAL,
        actual_cost_usd REAL, cost_status TEXT, cost_source TEXT, pricing_version TEXT, title TEXT,
        title_source TEXT, last_activity_at REAL, last_activity_description TEXT,
        last_activity_provenance TEXT, api_call_count INTEGER DEFAULT 0, handoff_state TEXT,
        handoff_platform TEXT, handoff_error TEXT, compression_failure_cooldown_until REAL,
        compression_failure_error TEXT, compression_fallback_streak INTEGER NOT NULL DEFAULT 0,
        compression_ineffective_count INTEGER NOT NULL DEFAULT 0, compression_recovery_deadline
        REAL, compression_overload_streak INTEGER NOT NULL DEFAULT 0, profile_name TEXT,
        transport_profile TEXT, rewind_count INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL
        DEFAULT 0, auto_archived INTEGER NOT NULL DEFAULT 0, pinned INTEGER NOT NULL DEFAULT 0,
        hidden INTEGER NOT NULL DEFAULT 0, last_read_at REAL, tool_names TEXT, transcript_revision
        INTEGER NOT NULL DEFAULT 0, prompt_cache_clock TEXT, project_id TEXT
    );
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id), role
        TEXT NOT NULL, content TEXT, tool_call_id TEXT, tool_calls TEXT, tool_name TEXT,
        effect_disposition TEXT, timestamp REAL NOT NULL, token_count INTEGER, finish_reason TEXT,
        reasoning TEXT, reasoning_content TEXT, reasoning_details TEXT, codex_reasoning_items TEXT,
        codex_message_items TEXT, platform_message_id TEXT, observed INTEGER DEFAULT 0,
        _compressed_summary INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1, compacted
        INTEGER NOT NULL DEFAULT 0, api_content TEXT, display_kind TEXT, display_metadata TEXT,
        display_identity BLOB, display_order INTEGER, message_uid TEXT, absorbed_message_uids TEXT,
        tool_call_uids TEXT, tool_call_uid TEXT
    );
"""


@pytest.fixture(autouse = True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(tmp_path / "Documents"))
    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME", raising = False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path("/Users/me")))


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


def _session(conn, sid, started, **extra):
    row = {"id": sid, "source": "cli", "started_at": started, **extra}
    conn.execute(
        f"INSERT INTO sessions ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
        list(row.values()),
    )


def _message(conn, sid, role, content, ts, **extra):
    row = {"session_id": sid, "role": role, "content": content, "timestamp": ts, **extra}
    conn.execute(
        f"INSERT INTO messages ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
        list(row.values()),
    )


def _call(cid, name, args):
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _chat(sid):
    thread = studio_db.get_chat_thread(thread_id_for(hermes.SOURCE, sid))
    return thread, studio_db.list_chat_messages(thread["id"]) if thread else []


def _texts(rows):
    return [p.get("text") or p.get("result") for m in rows for p in m["content"]]


def _fixture(home):
    conn = _db(home / "state.db")
    # A CLI chat compressed once: the root's history, then the continuation's.
    _session(
        conn,
        "s1",
        1000.0,
        cwd = "/Users/me/code/app",
        title = "Fix tests",
        end_reason = "compression",
        ended_at = 1100.0,
    )
    _message(conn, "s1", "user", "Run the tests", 1001.0, message_uid = "u1")
    _message(
        conn,
        "s1",
        "assistant",
        "",
        1002.0,
        tool_calls = json.dumps([_call("c1", "terminal", {"command": "pytest"})]),
    )
    _message(conn, "s1", "tool", "2 failed", 1003.0, tool_call_id = "c1")
    _message(
        conn,
        "s1",
        "assistant",
        "Two tests fail.",
        1004.0,
        message_uid = "a1",
        active = 0,
        compacted = 1,
    )
    _message(conn, "s1", "user", "Undone turn", 1005.0, active = 0, compacted = 0)
    _session(conn, "s1b", 1100.0, parent_session_id = "s1", cwd = "/Users/me/code/app")
    _message(conn, "s1b", "user", "Summary of earlier turns", 1100.0, _compressed_summary = 1)
    # The kept tail copied into the continuation, same uid.
    _message(conn, "s1b", "assistant", "Two tests fail.", 1004.0, message_uid = "a1")
    _message(
        conn,
        "s1b",
        "user",
        "\x00json:"
        + json.dumps(
            [
                {"type": "text", "text": "<memory-context>old facts</memory-context>Fix them"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}},
            ]
        ),
        1101.0,
    )
    _message(conn, "s1b", "assistant", "Fixed.", 1102.0, finish_reason = "stop")
    # A subagent run, a /branch copy, an empty session and a gateway chat.
    _session(
        conn,
        "sub",
        1003.0,
        parent_session_id = "s1",
        source = "cli",
        model_config = json.dumps({"_delegate_from": "s1"}),
    )
    _message(conn, "sub", "user", "Subagent task", 1003.5)
    _session(conn, "tool1", 1003.0, parent_session_id = "s1", source = "tool")
    _message(conn, "tool1", "user", "Tool session", 1003.5)
    _session(conn, "empty", 900.0, cwd = "/Users/me/code/app")
    _session(conn, "tg", 2000.0, source = "telegram", title = None, last_activity_at = 2005.0)
    _message(conn, "tg", "user", "Hello from Telegram", 2001.0)
    _message(conn, "tg", "assistant", "Hi!", 2002.0)
    conn.commit()
    conn.close()


def test_hermes_lists_chats_by_folder_and_skips_children(home):
    _fixture(home)
    projects = {p.slug: [s.name for s in p.sessions] for p in hermes.SOURCE.list_projects(home)}
    assert projects == {"/Users/me/code/app": ["s1"], None: ["tg"]}
    assert hermes.SOURCE.session_count() == 2


def test_hermes_reads_the_compression_lineage_once(home):
    _fixture(home)
    transcript = hermes.SOURCE.read_transcript(home / "state.db" / "s1", "t1", "s1")
    assert transcript.title == "Fix tests"
    messages = transcript.messages
    assert [m["role"] for m in messages] == ["user", "assistant", "assistant", "user", "assistant"]
    call = messages[1]["content"][0]
    assert (call["toolName"], call["args"], call["result"]) == (
        "terminal",
        {"command": "pytest"},
        "2 failed",
    )
    assert messages[3]["content"] == [
        {"type": "image", "image": "data:image/png;base64,AAA="},
        {"type": "text", "text": "Fix them"},
    ]
    assert messages[0]["createdAt"] == 1001000
    assert transcript.updated_at_ms >= 1102000


def test_hermes_run_import_round_trip(home):
    _fixture(home)
    assert run_import(hermes.SOURCE).new_chats == 2
    chat, rows = _chat("s1")
    assert chat["title"] == "Fix tests"
    assert chat["projectId"] == project_id_for(hermes.SOURCE, "/Users/me/code/app")
    assert _texts(rows) == [
        "Run the tests",
        "2 failed",
        "Two tests fail.",
        None,
        "Fix them",
        "Fixed.",
    ]
    chat, rows = _chat("tg")
    assert (chat["title"], chat["projectId"]) == ("Hello from Telegram", None)
    assert _texts(rows) == ["Hello from Telegram", "Hi!"]
    assert _chat("sub")[0] is None
    assert run_import(hermes.SOURCE).new_chats == 0


def test_hermes_reimport_picks_up_an_answer_after_an_undo(home):
    conn = _db(home / "state.db")
    _session(conn, "u", 1000.0, cwd = "/Users/me/code/app", title = "Undo")
    _message(conn, "u", "user", "Hi", 1001.0)
    _message(conn, "u", "assistant", "Old answer", 1002.0)
    conn.commit()
    run_import(hermes.SOURCE)
    conn.execute("UPDATE messages SET active = 0 WHERE content = 'Old answer'")
    _message(conn, "u", "assistant", "New answer", 1003.0)
    conn.commit()
    run_import(hermes.SOURCE)
    assert "New answer" in _texts(_chat("u")[1])
    _message(conn, "u", "user", "Thanks", 1004.0)
    conn.commit()
    run_import(hermes.SOURCE)
    assert {"New answer", "Thanks"} <= set(_texts(_chat("u")[1]))


def test_hermes_reads_profiles(home):
    conn = _db(home / "profiles" / "coder" / "state.db")
    _session(conn, "p1", 10.0, cwd = "/Users/me/code/lib")
    _message(conn, "p1", "user", "Profile chat", 11.0)
    conn.commit()
    conn.close()
    assert [p.slug for p in hermes.SOURCE.list_projects(home)] == ["/Users/me/code/lib"]


def test_hermes_mcp_servers_from_config(home):
    (home / "config.yaml").write_text(
        """
mcp_servers:
  time:
    command: uvx
    args: ["mcp-server-time"]
  notion:
    url: https://mcp.notion.com/mcp
    headers: {Authorization: Bearer x}
  off:
    command: npx
    enabled: false
"""
    )
    servers = {s.name: s for s in MCP_READERS["hermes"]()}
    assert sorted(servers) == ["notion", "time"]
    assert servers["notion"].headers == {"Authorization": "Bearer x"}
    assert servers["time"].local
