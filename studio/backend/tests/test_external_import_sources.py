# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import storage.studio_db as studio_db
from auth.authentication import get_current_subject
from core.external_import import (
    claude,
    codex,
    opencode,
    project_id_for,
    project_root,
    run_import,
    thread_id_for,
    unsloth,
)
from routes.external_import import router

from .test_external_import import _append, _rollout, _session, _write, c_asst, c_user


@pytest.fixture(autouse = True)
def isolated_project_workspaces(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(tmp_path / "Documents"))
    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME", raising = False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path("/Users/me")))


@pytest.fixture
def claude_home(tmp_path, monkeypatch):
    home = tmp_path / "claude"
    monkeypatch.setenv("UNSLOTH_CLAUDE_HOME", str(home))
    return home


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    home = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(home))
    return home


def _ts(second):
    return f"2026-08-01T10:00:{second:02d}Z"


def _thread(source, sid):
    return studio_db.get_chat_thread(thread_id_for(source, sid))


def _texts(source, sid):
    return [
        part["text"]
        for m in studio_db.list_chat_messages(thread_id_for(source, sid))
        for part in m["content"]
        if part["type"] == "text"
    ]


def test_claude_reads_claude_config_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_CLAUDE_HOME", raising = False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "moved"))
    _session(tmp_path / "moved")
    assert claude.SOURCE.session_count() == 1


def test_claude_titles_follow_rename_then_generated_title(claude_home):
    path = _session(claude_home)
    _append(path, [{"type": "ai-title", "aiTitle": "Header fix"}])
    run_import(claude.SOURCE)
    assert _thread(claude.SOURCE, "s1")["title"] == "Header fix"

    _append(path, [{"type": "custom-title", "customTitle": "Renamed"}])
    _append(path, [{"type": "ai-title", "aiTitle": "Later generated"}])
    run_import(claude.SOURCE)
    assert _thread(claude.SOURCE, "s1")["title"] == "Renamed"

    studio_db.update_chat_thread(thread_id_for(claude.SOURCE, "s1"), {"title": "Mine"})
    _append(path, [{"type": "custom-title", "customTitle": "Renamed again"}])
    run_import(claude.SOURCE)
    assert _thread(claude.SOURCE, "s1")["title"] == "Mine"


def test_claude_an_empty_rename_falls_back_to_the_generated_title(claude_home):
    path = _session(claude_home)
    _append(
        path,
        [
            {"type": "custom-title", "customTitle": "Old"},
            {"type": "ai-title", "aiTitle": "Generated"},
            {"type": "custom-title", "customTitle": ""},
        ],
    )
    run_import(claude.SOURCE)
    assert _thread(claude.SOURCE, "s1")["title"] == "Generated"


def test_claude_drops_injected_notes_and_shows_shell_runs(claude_home):
    reminder = "<system-reminder>\nscratch folder notes\n</system-reminder>\n"
    _session(
        claude_home,
        records = [
            c_user("u1", reminder + "Fix the header", ts = _ts(0)),
            c_asst("a1", [{"type": "text", "text": "Fixed it."}], parent = "u1", ts = _ts(1)),
            c_user(
                "u2",
                "<task-notification>\n<task-id>b1</task-id>\n</task-notification>",
                parent = "a1",
                origin = {"kind": "task-notification"},
                ts = _ts(2),
            ),
            c_user("u3", "[Request interrupted by user]", parent = "u2", ts = _ts(3)),
            c_user(
                "u4",
                "<bash-input>ls</bash-input><bash-stdout>a.txt</bash-stdout><bash-stderr></bash-stderr>",
                parent = "u3",
                ts = _ts(4),
            ),
            c_user(
                "u5",
                "<bash-input>true</bash-input><bash-stdout></bash-stdout>",
                parent = "u4",
                ts = _ts(5),
            ),
        ],
    )
    run_import(claude.SOURCE)
    assert _texts(claude.SOURCE, "s1") == [
        "Fix the header",
        "Fixed it.",
        "!ls\n\n```\na.txt\n```",
        "!true",
    ]
    assert _thread(claude.SOURCE, "s1")["title"] == "Fix the header"


def test_claude_an_import_from_before_notes_were_dropped_only_gains_new_turns(
    claude_home, monkeypatch
):
    path = _session(
        claude_home,
        records = [
            c_user("u1", "<system-reminder>x</system-reminder>\nFix it", ts = _ts(0)),
            c_asst("a1", [{"type": "text", "text": "Done."}], parent = "u1", ts = _ts(1)),
            c_user("u2", "<task-notification>t</task-notification>", parent = "a1", ts = _ts(2)),
            c_asst("a2", [{"type": "text", "text": "Noted."}], parent = "u2", ts = _ts(3)),
        ],
    )
    # What the previous reader kept and recorded: every turn, under the "commands" revision.
    with monkeypatch.context() as old:
        old.setattr(claude, "_visible", lambda parts, record: parts)
        old.setattr(claude, "_REVISION", "commands")
        run_import(claude.SOURCE)
    assert len(_texts(claude.SOURCE, "s1")) == 4
    assert _thread(claude.SOURCE, "s1")["title"].startswith("<system-reminder>")

    _append(
        path,
        [
            c_user("u3", "Next", parent = "a2", ts = _ts(4)),
            c_asst("a3", [{"type": "text", "text": "Ok."}], parent = "u3", ts = _ts(5)),
        ],
    )
    summary = run_import(claude.SOURCE)
    assert summary.messages == 2
    assert _texts(claude.SOURCE, "s1")[-2:] == ["Next", "Ok."]
    assert _thread(claude.SOURCE, "s1")["title"] == "Fix it"
    assert run_import(claude.SOURCE).messages == 0


def _cwd_session(home, slug, sid, cwd):
    return _session(
        home,
        slug = slug,
        sid = sid,
        records = [
            c_user("u1", f"hi from {sid}", cwd = cwd),
            c_asst("a1", [{"type": "text", "text": "hey"}], parent = "u1", cwd = cwd),
        ],
    )


def test_claude_files_worktrees_with_their_checkout_and_scratch_folders_together(claude_home):
    _cwd_session(claude_home, "-Users-me-app", "main", "/Users/me/app")
    _cwd_session(
        claude_home,
        "-Users-me-app--claude-worktrees-fix",
        "wt",
        "/Users/me/app/.claude/worktrees/fix",
    )
    scratch = "/Users/me/Library/Application Support/Claude/scratch-workspaces/a/b/scratch-1"
    _cwd_session(claude_home, claude.dashed(scratch), "s1", scratch)
    _cwd_session(
        claude_home, "-private-var-folders-x-T-tmp1", "tmp", "/private/var/folders/x/T/tmp1"
    )

    projects = {
        p.name: sorted(s.stem for s in p.sessions) for p in claude.list_projects(claude_home)
    }
    assert projects == {"app": ["main", "wt"], "No folder": ["s1", "tmp"]}


def test_a_reimport_moves_chats_out_of_the_folders_an_earlier_build_made(claude_home, monkeypatch):
    scratch = "/Users/me/Library/Application Support/Claude/scratch-workspaces/a/b/scratch-1"
    _cwd_session(claude_home, claude.dashed(scratch), "s1", scratch)
    _cwd_session(claude_home, claude.dashed(scratch + "x"), "s2", scratch + "x")
    _cwd_session(claude_home, "-Users-me-app", "main", "/Users/me/app")
    # An earlier build: one project per folder, named from the dashed folder.
    with monkeypatch.context() as old:
        old.setattr(claude, "_session_cwd", lambda path: "")
        run_import(claude.SOURCE)
    old_s1 = project_id_for(claude.SOURCE, claude.dashed(scratch))
    old_s2 = project_id_for(claude.SOURCE, claude.dashed(scratch + "x"))
    app = project_id_for(claude.SOURCE, "-Users-me-app")
    assert studio_db.get_chat_project(app)["name"] == "Claude · app"
    # s2's old project got instructions, so it stays even after its chat moves.
    studio_db.update_chat_project(old_s2, {"instructions": "keep me"})
    studio_db.update_chat_thread(thread_id_for(claude.SOURCE, "main"), {"projectId": None})

    assert run_import(claude.SOURCE).new_chats == 0
    no_folder = project_id_for(claude.SOURCE, claude.NO_FOLDER_SLUG)
    assert _thread(claude.SOURCE, "s1")["projectId"] == no_folder
    assert _thread(claude.SOURCE, "s2")["projectId"] == no_folder
    assert _thread(claude.SOURCE, "main")["projectId"] is None
    assert studio_db.get_chat_project(no_folder)["name"] == "Claude · No folder"
    assert studio_db.get_chat_project(old_s1) is None
    assert studio_db.get_chat_project(old_s2) is not None


def test_project_root_follows_a_linked_worktree(tmp_path, monkeypatch):
    import core.external_import as external_import

    monkeypatch.setattr(
        external_import, "_SCRATCH", re.compile(r"/Documents/Codex/")
    )  # tmp_path is a temp folder
    checkout = tmp_path / "repo"
    linked = tmp_path / "elsewhere" / "repo-feature"
    linked.mkdir(parents = True)
    (linked / ".git").write_text(f"gitdir: {checkout}/.git/worktrees/repo-feature\n")
    assert project_root(str(linked)) == str(checkout)
    assert project_root(str(tmp_path / "plain")) == str(tmp_path / "plain")
    assert project_root("/Users/me/Documents/Codex/2026-07-01/fix-it") is None


def test_codex_uses_its_own_thread_names(codex_home):
    _rollout(codex_home, sid = "a")
    _rollout(codex_home, sid = "b")
    _write(
        codex_home / "session_index.jsonl",
        [
            {"id": "a", "thread_name": "First name"},
            {"id": "a", "thread_name": "Renamed"},
            {"id": "b", "thread_name": ""},
        ],
    )
    run_import(codex.SOURCE)
    assert _thread(codex.SOURCE, "a")["title"] == "Renamed"
    assert _thread(codex.SOURCE, "b")["title"] not in ("", "Renamed")


def test_codex_scratch_chats_share_one_project(codex_home):
    _rollout(codex_home, sid = "a", cwd = "/Users/me/Documents/Codex/2026-07-01/fix-it")
    _rollout(codex_home, sid = "b", cwd = "/Users/me/Documents/Codex/2026-07-02/other")
    _rollout(codex_home, sid = "c", cwd = "/Users/me/app")
    summary = run_import(codex.SOURCE)
    assert summary.projects == 2
    names = {
        studio_db.get_chat_project(_thread(codex.SOURCE, s)["projectId"])["name"] for s in "abc"
    }
    assert names == {"Codex · No folder", "Codex · app"}


def _opencode_v1(home: Path) -> Path:
    home.mkdir(parents = True, exist_ok = True)
    db = home / "opencode.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE session (id TEXT PRIMARY KEY, project_id TEXT, parent_id TEXT, directory TEXT,
            title TEXT, time_created INTEGER, time_updated INTEGER, time_archived INTEGER);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,
            time_updated INTEGER, data TEXT);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,
            time_created INTEGER, time_updated INTEGER, data TEXT);
        """
    )
    sessions = [
        ("ses_1", None, "/Users/me/app", "Fix login", 1000, 5000),
        ("ses_2", None, "/Users/me/app", "New session - 2026-08-25T01:07:08.571Z", 1000, 2000),
        ("ses_sub", "ses_1", "/Users/me/app", "Subagent", 1000, 2000),
    ]
    conn.executemany(
        "INSERT INTO session (id, parent_id, directory, title, time_created, time_updated) VALUES (?,?,?,?,?,?)",
        sessions,
    )
    messages = [
        ("msg_1", "ses_1", {"role": "user", "time": {"created": 1100}}),
        ("msg_2", "ses_1", {"role": "assistant", "time": {"created": 1200}}),
        ("msg_3", "ses_1", {"role": "assistant", "summary": True, "time": {"created": 1300}}),
        ("msg_4", "ses_2", {"role": "user", "time": {"created": 1100}}),
    ]
    conn.executemany(
        "INSERT INTO message (id, session_id, time_created, time_updated, data) VALUES (?,?,9,9,?)",
        [(m, s, json.dumps(d)) for m, s, d in messages],
    )
    parts = [
        ("prt_1", "msg_1", "ses_1", {"type": "text", "text": "Fix the login"}),
        ("prt_2", "msg_1", "ses_1", {"type": "text", "text": "context", "synthetic": True}),
        ("prt_3", "msg_2", "ses_1", {"type": "reasoning", "text": "thinking"}),
        (
            "prt_4",
            "msg_2",
            "ses_1",
            {
                "type": "tool",
                "callID": "call_1",
                "tool": "read",
                "state": {"status": "completed", "input": {"path": "a.py"}, "output": "print(1)"},
            },
        ),
        ("prt_5", "msg_2", "ses_1", {"type": "text", "text": "Fixed."}),
        ("prt_6", "msg_3", "ses_1", {"type": "text", "text": "Summary of the session"}),
        ("prt_7", "msg_4", "ses_2", {"type": "text", "text": "Second chat"}),
    ]
    conn.executemany(
        "INSERT INTO part (id, message_id, session_id, time_created, time_updated, data) VALUES (?,?,?,9,9,?)",
        [(p, m, s, json.dumps(d)) for p, m, s, d in parts],
    )
    conn.commit()
    conn.close()
    return db


def test_opencode_imports_its_sqlite_sessions(tmp_path, monkeypatch):
    home = tmp_path / "opencode"
    monkeypatch.setenv("UNSLOTH_OPENCODE_HOME", str(home))
    _opencode_v1(home)
    assert opencode.SOURCE.session_count() == 2

    summary = run_import(opencode.SOURCE)
    assert (summary.new_chats, summary.projects) == (2, 1)
    assert _thread(opencode.SOURCE, "ses_1")["title"] == "Fix login"
    assert _thread(opencode.SOURCE, "ses_2")["title"] == "Second chat"
    rows = studio_db.list_chat_messages(thread_id_for(opencode.SOURCE, "ses_1"))
    assert [m["role"] for m in rows] == ["user", "assistant"]
    assert rows[0]["content"] == [{"type": "text", "text": "Fix the login"}]
    call, reply = rows[1]["content"]
    assert (call["toolName"], call["args"], call["result"]) == (
        "read",
        {"path": "a.py"},
        "print(1)",
    )
    assert reply == {"type": "text", "text": "Fixed."}
    assert (
        studio_db.get_chat_project(rows and _thread(opencode.SOURCE, "ses_1")["projectId"])["name"]
        == "OpenCode · app"
    )
    assert run_import(opencode.SOURCE).messages == 0


def test_opencode_reads_the_2x_tables_first(tmp_path, monkeypatch):
    home = tmp_path / "opencode"
    monkeypatch.setenv("UNSLOTH_OPENCODE_HOME", str(home))
    db = _opencode_v1(home)
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE session_v2 (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT,
            time_created INTEGER, time_updated INTEGER);
        CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,
            time_created INTEGER, time_updated INTEGER, data TEXT);
        CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT,
            call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
        INSERT INTO session_v2 VALUES ('ses_1', NULL, '/Users/me/app', 'Fix login', 1000, 5000);
        """
    )
    conn.executemany(
        "INSERT INTO session_message VALUES (?, 'ses_1', ?, ?, ?, ?, ?)",
        [
            ("msg_a", "user", 1, 1100, 1100, json.dumps({"text": "Fix it (v2)"})),
            ("msg_b", "assistant", 2, 1200, 1200, json.dumps({})),
            ("msg_c", "shell", 3, 1300, 1300, json.dumps({"command": "ls", "output": "a.py\n"})),
        ],
    )
    conn.executemany(
        "INSERT INTO session_part VALUES ('msg_b', 'ses_1', ?, ?, NULL, 1200, 1200, ?)",
        [
            (
                0,
                "tool",
                json.dumps(
                    {
                        "type": "tool",
                        "id": "c1",
                        "name": "bash",
                        "state": {
                            "status": "completed",
                            "input": {"cmd": "ls"},
                            "content": [{"type": "text", "text": "a.py"}],
                        },
                    }
                ),
            ),
            (1, "text", json.dumps({"type": "text", "text": "Done (v2)."})),
        ],
    )
    conn.commit()
    conn.close()

    run_import(opencode.SOURCE)
    rows = studio_db.list_chat_messages(thread_id_for(opencode.SOURCE, "ses_1"))
    assert [p.get("text") or p.get("result") for m in rows for p in m["content"]] == [
        "Fix it (v2)",
        "a.py",
        "Done (v2).",
        "!ls\n\n```\na.py\n```",
    ]


def _other_install(tmp_path, monkeypatch) -> Path:
    """Chats written by a second Studio home, then the test's own home is restored."""
    own = os.environ["UNSLOTH_STUDIO_HOME"]
    other = tmp_path / "other-studio"
    other.mkdir()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(other))
    studio_db.upsert_chat_project(
        {"id": "p1", "name": "Research", "instructions": "Be brief", "createdAt": 1, "updatedAt": 1}
    )
    for thread_id, project, archived in (("t1", "p1", False), ("t2", None, True)):
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": f"Chat {thread_id}",
                "modelType": "base",
                "modelId": "unsloth/model-GGUF",
                "projectId": project,
                "archived": archived,
                "createdAt": 10,
                "updatedAt": 20,
            }
        )
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": f"{thread_id}-m1",
                    "threadId": thread_id,
                    "parentId": None,
                    "role": "user",
                    "content": [{"type": "text", "text": "hello"}],
                    "createdAt": 11,
                },
                {
                    "id": f"{thread_id}-m2",
                    "threadId": thread_id,
                    "parentId": f"{thread_id}-m1",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hi"}],
                    "createdAt": 12,
                },
            ],
        )
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", own)
    return other


def test_unsloth_merges_another_installs_chats_and_projects(tmp_path, monkeypatch):
    other = _other_install(tmp_path, monkeypatch)
    summary = run_import(unsloth.SOURCE, home = other)
    assert (summary.new_chats, summary.messages, summary.projects) == (2, 4, 1)

    t1, t2 = _thread(unsloth.SOURCE, "t1"), _thread(unsloth.SOURCE, "t2")
    project = studio_db.get_chat_project(t1["projectId"])
    assert (project["name"], project["instructions"]) == ("Research", "Be brief")
    assert (t1["title"], t1["modelId"], t1["archived"]) == ("Chat t1", "unsloth/model-GGUF", False)
    assert (t2["projectId"], t2["archived"]) == (None, True)
    rows = studio_db.list_chat_messages(t1["id"])
    assert rows[1]["parentId"] == rows[0]["id"]
    assert run_import(unsloth.SOURCE, home = other).messages == 0
    assert run_import(unsloth.SOURCE, home = other / "studio.db").new_chats == 0


def _source_message(other: Path, monkeypatch, message: dict) -> None:
    own = os.environ["UNSLOTH_STUDIO_HOME"]
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(other))
    studio_db.sync_chat_messages("t1", [message], prune_missing = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", own)


def test_unsloth_reimport_finds_new_turns_after_a_source_deletion(tmp_path, monkeypatch):
    other = _other_install(tmp_path, monkeypatch)
    run_import(unsloth.SOURCE, home = other)
    thread_id = _thread(unsloth.SOURCE, "t1")["id"]
    first = studio_db.list_chat_messages(thread_id)[0]["id"]
    studio_db.sync_chat_messages(thread_id, [], prune_missing = True)
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("DELETE FROM chat_messages WHERE id = 't1-m2'")
    reply = {"threadId": "t1", "parentId": "t1-m1", "role": "assistant"}
    _source_message(
        other,
        monkeypatch,
        {**reply, "id": "t1-m3", "content": [{"type": "text", "text": "again"}], "createdAt": 13},
    )
    assert run_import(unsloth.SOURCE, home = other).messages == 1
    rows = studio_db.list_chat_messages(thread_id)
    assert [r["content"][0]["text"] for r in rows] == ["again"]
    assert first not in {r["id"] for r in rows}


def test_unsloth_import_detaches_source_run_links(tmp_path, monkeypatch):
    other = _other_install(tmp_path, monkeypatch)
    links = {"generationRunId": "run-1", "generationStatus": "running", "serverManaged": True}
    _source_message(
        other,
        monkeypatch,
        {
            "id": "t1-m3",
            "threadId": "t1",
            "parentId": "t1-m2",
            "role": "assistant",
            "content": [{"type": "text", "text": "report", "researchRunId": "r-1"}],
            "metadata": {**links, "custom": {"researchRunId": "r-1", "keep": 1}},
            "createdAt": 13,
        },
    )
    run_import(unsloth.SOURCE, home = other)
    row = studio_db.list_chat_messages(_thread(unsloth.SOURCE, "t1")["id"])[-1]
    assert row["content"] == [{"type": "text", "text": "report"}]
    assert row["metadata"] == {"custom": {"keep": 1}}


def test_unsloth_refuses_its_own_folder_and_a_folder_without_chats(tmp_path):
    studio_db.list_chat_threads()  # creates this install's studio.db
    with pytest.raises(ValueError):
        run_import(unsloth.SOURCE, home = Path(os.environ["UNSLOTH_STUDIO_HOME"]))
    with pytest.raises(FileNotFoundError):
        run_import(unsloth.SOURCE, home = tmp_path / "nothing")


def test_unsloth_routes_import_by_path(tmp_path, monkeypatch):
    other = _other_install(tmp_path, monkeypatch)
    app = FastAPI()
    app.include_router(router, prefix = "/api/import")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app)
    assert client.post("/api/import/unsloth", json = {"path": "relative/path"}).status_code == 400
    assert (
        client.post("/api/import/unsloth", json = {"path": str(tmp_path / "none")}).status_code == 400
    )
    body = client.post("/api/import/unsloth", json = {"path": str(other)}).json()
    assert (body["new_chats"], body["messages"]) == (2, 4)
    assert client.get("/api/import/unsloth/candidates").status_code == 200


def _client():
    app = FastAPI()
    app.include_router(router, prefix = "/api/import")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def test_a_reviewed_import_leaves_out_unchecked_projects_and_remembers_it(claude_home):
    _cwd_session(claude_home, "-Users-me-app", "a", "/Users/me/app")
    _cwd_session(claude_home, "-Users-me-api", "b", "/Users/me/api")
    client = _client()
    projects = client.get("/api/import/claude/projects").json()
    assert sorted((p["key"], p["name"], p["chats"]) for p in projects) == [
        ("-Users-me-api", "api", 1),
        ("-Users-me-app", "app", 1),
    ]

    body = client.post("/api/import/claude", json = {"excluded": ["-Users-me-api"]}).json()
    assert body["new_chats"] == 1
    assert _thread(claude.SOURCE, "b") is None
    _cwd_session(claude_home, "-Users-me-app", "c", "/Users/me/app")
    assert client.post("/api/import/claude").json()["new_chats"] == 1
    assert _thread(claude.SOURCE, "b") is None
    overview = client.get("/api/import/overview").json()
    assert overview["sources"]["claude"]["excluded"] == ["-Users-me-api"]
    assert overview["sources"]["claude"]["lastImportedAt"] > 0


def test_sync_reimports_only_sources_imported_before_and_only_when_on(
    claude_home, codex_home, monkeypatch
):
    from core.external_import import sync

    started = []
    monkeypatch.setattr(sync, "start_sync_now", lambda: started.append(True))
    _session(claude_home)
    _rollout(codex_home, sid = "x")
    client = _client()
    client.post("/api/import/claude")

    path = claude_home / "projects" / "-Users-me-app" / "s1.jsonl"
    _append(path, [c_user("u9", "More", parent = "a1", ts = _ts(30))])
    assert sync.sync_all() == {}  # off by default

    assert client.put("/api/import/settings", json = {"autoSync": True}).json()["autoSync"] is True
    assert started == [True]
    results = sync.sync_all()
    assert set(results) == {"claude"}  # Codex was never imported, so it is not synced
    assert results["claude"].messages == 1
    assert _thread(codex.SOURCE, "x") is None
    client.put("/api/import/settings", json = {"autoSync": True})
    assert started == [True]  # already on: no second kick


def test_a_saved_selection_applies_to_the_next_import(claude_home):
    _cwd_session(claude_home, "-Users-me-app", "a", "/Users/me/app")
    _cwd_session(claude_home, "-Users-me-api", "b", "/Users/me/api")
    client = _client()
    saved = client.put("/api/import/claude/selection", json = {"excluded": ["-Users-me-app"]}).json()
    assert saved["excluded"] == ["-Users-me-app"]
    client.post("/api/import/claude")
    assert _thread(claude.SOURCE, "a") is None and _thread(claude.SOURCE, "b") is not None


def test_a_selection_saved_during_a_sync_survives_it(claude_home, monkeypatch):
    from core import external_import
    from core.external_import import sync

    _cwd_session(claude_home, "-Users-me-app", "a", "/Users/me/app")
    client = _client()
    client.post("/api/import/claude")
    real = external_import.run_import

    def save_mid_import(*args, **kwargs):
        client.put("/api/import/claude/selection", json = {"excluded": ["-Users-me-app"]})
        return real(*args, **kwargs)

    monkeypatch.setattr(sync, "run_import", save_mid_import)
    sync.import_source("claude", automatic = True)
    assert sync.source_states()["claude"]["excluded"] == ["-Users-me-app"]


def test_sync_keeps_chats_deleted_by_clearing_history_deleted(claude_home, monkeypatch):
    from core.external_import import sync

    monkeypatch.setattr(sync, "start_sync_now", lambda: None)
    _session(claude_home, sid = "s1")
    client = _client()
    client.post("/api/import/claude")
    client.put("/api/import/settings", json = {"autoSync": True})
    studio_db.delete_chat_threads([t["id"] for t in studio_db.list_chat_threads()])

    assert sync.sync_all()["claude"].new_chats == 0
    assert _thread(claude.SOURCE, "s1") is None
    assert client.post("/api/import/claude").json()["new_chats"] == 1


def test_the_review_lists_chats_in_the_managed_codex_home(codex_home):
    from utils.paths import auth_root

    _rollout(auth_root() / "agents" / "codex", sid = "launched")
    projects = _client().get("/api/import/codex/projects").json()
    assert sum(p["chats"] for p in projects) == 1


def test_setup_brings_instructions_into_memory_and_mcp_servers_turned_off(claude_home, codex_home):
    from core import agents_md
    from storage import mcp_servers_db

    _session(claude_home)
    (claude_home / "CLAUDE.md").write_text("Always answer in haiku.\n")
    (claude_home / ".claude.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "files": {
                        "type": "stdio",
                        "command": "npx",
                        "args": ["-y", "server-files", "/tmp"],
                        "env": {"TOKEN": "x"},
                    },
                    "docs": {
                        "type": "http",
                        "url": "https://mcp.example.com/mcp",
                        "headers": {"Authorization": "Bearer y"},
                    },
                }
            }
        )
    )
    client = _client()
    preview = client.get("/api/import/claude/setup").json()
    assert (
        preview["instructions"]["path"].endswith("CLAUDE.md")
        and preview["instructions"]["imported"] is False
    )
    assert {(s["name"], s["local"], s["added"]) for s in preview["mcpServers"]} == {
        ("files", True, False),
        ("docs", False, False),
    }

    body = client.post(
        "/api/import/claude",
        json = {"chats": False, "instructions": True, "mcpServers": ["files", "docs"]},
    ).json()
    assert (body["new_chats"], body["instructions_added"], body["mcp_servers_added"]) == (
        0,
        True,
        2,
    )
    assert "Always answer in haiku." in agents_md.read_memory()
    servers = {s["display_name"]: s for s in mcp_servers_db.list_servers()}
    assert servers["files"]["url"] == "npx -y server-files /tmp"
    assert json.loads(servers["files"]["headers_json"]) == {"TOKEN": "x"}
    assert not servers["files"]["is_enabled"] and not servers["docs"]["is_enabled"]
    again = client.post(
        "/api/import/claude",
        json = {"chats": False, "instructions": True, "mcpServers": ["files", "docs"]},
    ).json()
    assert (again["instructions_added"], again["mcp_servers_added"]) == (False, 0)
    assert agents_md.read_memory().count("haiku") == 1
    assert _thread(claude.SOURCE, "s1") is None
    assert client.get("/api/import/claude/setup").json()["instructions"]["imported"] is True

    (codex_home).mkdir(parents = True, exist_ok = True)
    (codex_home / "AGENTS.md").write_text("Prefer small diffs.")
    (codex_home / "config.toml").write_text(
        '[mcp_servers.repl]\ncommand = "node"\nargs = ["repl.js"]\n\n[mcp_servers.off]\ncommand = "x"\nenabled = false\n'
    )
    codex_setup = client.get("/api/import/codex/setup").json()
    assert [s["name"] for s in codex_setup["mcpServers"]] == ["repl"]
    client.post("/api/import/codex", json = {"chats": False, "instructions": True})
    memory = agents_md.read_memory()
    assert (
        "Always answer in haiku." in memory
        and "## From Codex" in memory
        and "Prefer small diffs." in memory
    )


def test_setup_imports_without_tomllib(tmp_path):
    import subprocess
    import sys

    (tmp_path / "config.toml").write_text('[mcp_servers.repl]\ncommand = "node"\n')
    code = (
        "import sys; sys.modules['tomllib'] = sys.modules['tomli'] = None\n"
        "from core.external_import import setup\n"
        "assert setup.tomllib is None and setup.MCP_READERS['codex']() == []\n"
    )
    env = {**os.environ, "CODEX_HOME": str(tmp_path)}
    cwd = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], cwd = cwd, env = env, check = True)
