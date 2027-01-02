# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

import storage.studio_db as studio_db
from core.external_import import claude, codex, opencode, project_id_for, project_root
from core.external_import import run_import, sync, thread_id_for, unsloth

from .test_external_import import _append, _messages, _rollout, _session, _write, c_asst, c_user
from .test_external_import import claude_home, client, codex_home, cursor_home

SCRATCH = "/Users/me/Library/Application Support/Claude/scratch-workspaces/a/b/scratch-1"
OPENCODE_V1 = """
CREATE TABLE session (id TEXT PRIMARY KEY, project_id TEXT, parent_id TEXT, directory TEXT,
    title TEXT, time_created INTEGER, time_updated INTEGER, time_archived INTEGER);
CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,
    time_updated INTEGER, data TEXT);
CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,
    time_created INTEGER, time_updated INTEGER, data TEXT);
INSERT INTO session (id, parent_id, directory, title, time_created, time_updated) VALUES
    ('ses_1', NULL, '/Users/me/app', 'Fix login', 1000, 5000),
    ('ses_2', NULL, '/Users/me/app', 'New session - 2026-08-25T01:07:08.571Z', 1000, 2000),
    ('ses_sub', 'ses_1', '/Users/me/app', 'Subagent', 1000, 2000);
INSERT INTO message VALUES
    ('msg_1', 'ses_1', 9, 9, '{"role": "user", "time": {"created": 1100}}'),
    ('msg_2', 'ses_1', 9, 9, '{"role": "assistant", "time": {"created": 1200}}'),
    ('msg_3', 'ses_1', 9, 9, '{"role": "assistant", "summary": true, "time": {"created": 1300}}'),
    ('msg_4', 'ses_2', 9, 9, '{"role": "user", "time": {"created": 1100}}');
INSERT INTO part VALUES
    ('prt_1', 'msg_1', 'ses_1', 9, 9, '{"type": "text", "text": "Fix the login"}'),
    ('prt_2', 'msg_1', 'ses_1', 9, 9, '{"type": "text", "text": "context", "synthetic": true}'),
    ('prt_3', 'msg_2', 'ses_1', 9, 9, '{"type": "reasoning", "text": "thinking"}'),
    ('prt_4', 'msg_2', 'ses_1', 9, 9, '{"type": "tool", "callID": "call_1", "tool": "read",
        "state": {"status": "completed", "input": {"path": "a.py"}, "output": "print(1)"}}'),
    ('prt_5', 'msg_2', 'ses_1', 9, 9, '{"type": "text", "text": "Fixed."}'),
    ('prt_6', 'msg_3', 'ses_1', 9, 9, '{"type": "text", "text": "Summary of the session"}'),
    ('prt_7', 'msg_4', 'ses_2', 9, 9, '{"type": "text", "text": "Second chat"}');
"""
OPENCODE_V2 = """
CREATE TABLE session_v2 (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT,
    time_created INTEGER, time_updated INTEGER);
CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,
    time_created INTEGER, time_updated INTEGER, data TEXT);
CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT,
    call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
INSERT INTO session_v2 VALUES ('ses_1', NULL, '/Users/me/app', 'Fix login', 1000, 5000);
INSERT INTO session_message VALUES
    ('msg_a', 'ses_1', 'user', 1, 1100, 1100, '{"text": "Fix it (v2)"}'),
    ('msg_b', 'ses_1', 'assistant', 2, 1200, 1200, '{}'),
    ('msg_c', 'ses_1', 'shell', 3, 1300, 1300, '{"command": "ls", "output": "a.py\\n"}');
INSERT INTO session_part VALUES
    ('msg_b', 'ses_1', 0, 'tool', NULL, 1200, 1200, '{"type": "tool", "id": "c1", "name": "bash",
        "state": {"status": "completed", "input": {"cmd": "ls"},
        "content": [{"type": "text", "text": "a.py"}]}}'),
    ('msg_b', 'ses_1', 1, 'text', NULL, 1200, 1200, '{"type": "text", "text": "Done (v2)."}');
"""


@pytest.fixture(autouse = True)
def isolated_project_workspaces(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(tmp_path / "Documents"))
    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME", raising = False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path("/Users/me")))


@pytest.fixture
def opencode_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OPENCODE_HOME", str(tmp_path))
    return _sql(tmp_path / "opencode.db", OPENCODE_V1)


@pytest.fixture
def app_and_api(claude_home):
    _cwd_session(claude_home, "a", "/Users/me/app")
    _cwd_session(claude_home, "b", "/Users/me/api")


def _sql(db, script):
    conn = sqlite3.connect(db)
    conn.executescript(script)
    conn.close()
    return db


def _ts(second):
    return f"2026-08-01T10:00:{second:02d}Z"


def _text(text):
    return [{"type": "text", "text": text}]


def _thread(source, sid):
    return studio_db.get_chat_thread(thread_id_for(source, sid))


def _project_name(source, sid):
    return studio_db.get_chat_project(_thread(source, sid)["projectId"])["name"]


def _texts(source, sid):
    return [p["text"] for m in _messages(source, sid) for p in m["content"] if p["type"] == "text"]


def _cwd_session(home, sid, cwd):
    user = c_user("u1", f"hi from {sid}", cwd = cwd)
    records = [user, c_asst("a1", _text("hey"), parent = "u1", cwd = cwd)]
    _session(home, claude.dashed(cwd), sid, records)


def _title_after(path, *titles):
    kinds = {"ai": ("ai-title", "aiTitle"), "custom": ("custom-title", "customTitle")}
    _append(path, [{"type": kinds[k][0], kinds[k][1]: t} for k, t in titles])
    run_import(claude.SOURCE)
    return _thread(claude.SOURCE, "s1")["title"]


def test_claude_reads_claude_config_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_CLAUDE_HOME", raising = False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "moved"))
    _session(tmp_path / "moved")
    assert claude.SOURCE.session_count() == 1


def test_claude_titles_follow_rename_then_generated_title(claude_home):
    path = _session(claude_home)
    assert _title_after(path, ("ai", "Header fix")) == "Header fix"
    assert _title_after(path, ("custom", "Renamed"), ("ai", "Later generated")) == "Renamed"
    studio_db.update_chat_thread(thread_id_for(claude.SOURCE, "s1"), {"title": "Mine"})
    assert _title_after(path, ("custom", "Renamed again")) == "Mine"


def test_claude_an_empty_rename_falls_back_to_the_generated_title(claude_home):
    titles = [("custom", "Old"), ("ai", "Generated"), ("custom", "")]
    assert _title_after(_session(claude_home), *titles) == "Generated"


def test_claude_drops_injected_notes_and_shows_shell_runs(claude_home):
    task = "<task-notification>\n<task-id>b1</task-id>\n</task-notification>"
    true = "<bash-input>true</bash-input><bash-stdout></bash-stdout>"
    bash = "<bash-input>ls</bash-input><bash-stdout>a.txt</bash-stdout><bash-stderr></bash-stderr>"
    records = [
        c_user("u0", "<system-reminder>\nnotes\n</system-reminder>\nFix the header", ts = _ts(0)),
        c_asst("a1", _text("Fixed it."), parent = "u0", ts = _ts(1)),
        c_user("u2", task, parent = "a1", origin = {"kind": "task-notification"}, ts = _ts(2)),
        c_user("u3", "[Request interrupted by user]", parent = "u2", ts = _ts(3)),
        c_user("u4", bash, parent = "u3", ts = _ts(4)),
        c_user("u5", true, parent = "u4", ts = _ts(5)),
    ]
    _session(claude_home, records = records)
    run_import(claude.SOURCE)
    expected = ["Fix the header", "Fixed it.", "!ls\n\n```\na.txt\n```", "!true"]
    assert _texts(claude.SOURCE, "s1") == expected
    assert _thread(claude.SOURCE, "s1")["title"] == "Fix the header"


def test_claude_an_import_from_before_notes_were_dropped_only_gains_new_turns(
    claude_home, monkeypatch
):
    path = _session(
        claude_home,
        records = [
            c_user("u1", "<system-reminder>x</system-reminder>\nFix it", ts = _ts(0)),
            c_asst("a1", _text("Done."), parent = "u1", ts = _ts(1)),
            c_user("u2", "<task-notification>t</task-notification>", parent = "a1", ts = _ts(2)),
            c_asst("a2", _text("Noted."), parent = "u2", ts = _ts(3)),
        ],
    )
    with monkeypatch.context() as old:
        old.setattr(claude, "_visible", lambda parts, record: parts)
        old.setattr(claude, "_REVISION", "commands")
        run_import(claude.SOURCE)
    assert len(_texts(claude.SOURCE, "s1")) == 4
    assert _thread(claude.SOURCE, "s1")["title"].startswith("<system-reminder>")
    new = [c_user("u3", "Next", parent = "a2", ts = _ts(4))]
    _append(path, new + [c_asst("a3", _text("Ok."), parent = "u3", ts = _ts(5))])
    assert run_import(claude.SOURCE).messages == 2
    assert _texts(claude.SOURCE, "s1")[-2:] == ["Next", "Ok."]
    assert _thread(claude.SOURCE, "s1")["title"] == "Fix it"
    assert run_import(claude.SOURCE).messages == 0


def test_claude_files_worktrees_with_their_checkout_and_scratch_folders_together(claude_home):
    _cwd_session(claude_home, "main", "/Users/me/app")
    _cwd_session(claude_home, "wt", "/Users/me/app/.claude/worktrees/fix")
    _cwd_session(claude_home, "s1", SCRATCH)
    _cwd_session(claude_home, "tmp", "/private/var/folders/x/T/tmp1")
    expected = {"app": ["main", "wt"], "No folder": ["s1", "tmp"]}
    projects = claude.list_projects(claude_home)
    assert {p.name: sorted(s.stem for s in p.sessions) for p in projects} == expected


@pytest.mark.parametrize("field", ["instructions", "instructionsFile"])
def test_a_reimport_moves_chats_out_of_the_folders_an_earlier_build_made(
    claude_home, monkeypatch, field
):
    cwds = {"s1": SCRATCH, "s2": SCRATCH + "x", "main": "/Users/me/app"}
    for sid, cwd in cwds.items():
        _cwd_session(claude_home, sid, cwd)
    with monkeypatch.context() as old:
        old.setattr(claude, "_session_cwd", lambda path: "")
        run_import(claude.SOURCE)
    old_s1, old_s2, app = (project_id_for(claude.SOURCE, claude.dashed(c)) for c in cwds.values())
    assert studio_db.get_chat_project(app)["name"] == "Claude · app"
    studio_db.update_chat_project(old_s2, {field: "rules.md"})
    studio_db.update_chat_thread(thread_id_for(claude.SOURCE, "main"), {"projectId": None})
    assert run_import(claude.SOURCE).new_chats == 0
    nf = project_id_for(claude.SOURCE, claude.NO_FOLDER_SLUG)
    assert [_thread(claude.SOURCE, s)["projectId"] for s in ("s1", "s2", "main")] == [nf, nf, None]
    assert studio_db.get_chat_project(nf)["name"] == "Claude · No folder"
    assert studio_db.get_chat_project(old_s1) is None
    assert studio_db.get_chat_project(old_s2)[field] == "rules.md"


def test_a_reimport_that_moves_a_chat_brings_its_files(claude_home, monkeypatch):
    from core.inference import file_history, tools

    _cwd_session(claude_home, "s1", SCRATCH)
    with monkeypatch.context() as old:
        old.setattr(claude, "_session_cwd", lambda path: "")
        run_import(claude.SOURCE)
    before, after = (
        tools.project_session_id(project_id_for(claude.SOURCE, slug))
        for slug in (claude.dashed(SCRATCH), claude.NO_FOLDER_SLUG)
    )
    chat = thread_id_for(claude.SOURCE, "s1")
    file_history.set_turn(chat, "turn")
    edit = {"path": "notes.md", "edits": [{"old_string": "", "new_string": "kept"}]}
    tools.execute_tool("edit_file", edit, session_id = before, thread_id = chat)
    file_history.set_turn(None, None)
    run_import(claude.SOURCE)
    assert (Path(tools.get_sandbox_workdir(after)) / "notes.md").read_text() == "kept"


def test_project_root_follows_a_linked_worktree(tmp_path, monkeypatch):
    import core.external_import as external_import

    # tmp_path is itself a temp folder, which the default pattern treats as scratch.
    monkeypatch.setattr(external_import, "_SCRATCH", re.compile(r"/Documents/Codex/"))
    checkout, linked = tmp_path / "repo", tmp_path / "elsewhere" / "repo-feature"
    linked.mkdir(parents = True)
    (linked / ".git").write_text(f"gitdir: {checkout}/.git/worktrees/repo-feature\n")
    assert project_root(str(linked)) == str(checkout)
    assert project_root(str(tmp_path / "plain")) == str(tmp_path / "plain")
    assert project_root("/Users/me/Documents/Codex/2026-07-01/fix-it") is None


def test_codex_uses_its_own_thread_names_and_files_scratch_chats_together(codex_home):
    _rollout(codex_home, sid = "a", cwd = "/Users/me/Documents/Codex/2026-07-01/fix-it")
    _rollout(codex_home, sid = "b", cwd = "/Users/me/Documents/Codex/2026-07-02/other")
    _rollout(codex_home, sid = "c", cwd = "/Users/me/app")
    names = [("a", "First name"), ("a", "Renamed"), ("b", "")]
    _write(codex_home / "session_index.jsonl", [{"id": i, "thread_name": n} for i, n in names])
    assert run_import(codex.SOURCE).projects == 2
    assert {_project_name(codex.SOURCE, s) for s in "abc"} == {"Codex · No folder", "Codex · app"}
    assert _thread(codex.SOURCE, "a")["title"] == "Renamed"
    assert _thread(codex.SOURCE, "b")["title"] not in ("", "Renamed")


def test_opencode_imports_its_sqlite_sessions(opencode_db):
    assert opencode.SOURCE.session_count() == 2
    summary = run_import(opencode.SOURCE)
    assert (summary.new_chats, summary.projects) == (2, 1)
    titles = [_thread(opencode.SOURCE, s)["title"] for s in ("ses_1", "ses_2")]
    assert titles == ["Fix login", "Second chat"]
    user, assistant = _messages(opencode.SOURCE, "ses_1")
    assert (user["role"], assistant["role"]) == ("user", "assistant")
    assert user["content"] == _text("Fix the login")
    call, reply = assistant["content"]
    expected = ("read", {"path": "a.py"}, "print(1)", _text("Fixed.")[0])
    assert (call["toolName"], call["args"], call["result"], reply) == expected
    assert _project_name(opencode.SOURCE, "ses_1") == "OpenCode · app"
    assert run_import(opencode.SOURCE).messages == 0


def test_opencode_reads_the_2x_tables_first(opencode_db):
    _sql(opencode_db, OPENCODE_V2)
    run_import(opencode.SOURCE)
    rows = _messages(opencode.SOURCE, "ses_1")
    expected = ["Fix it (v2)", "a.py", "Done (v2).", "!ls\n\n```\na.py\n```"]
    assert [p.get("text") or p.get("result") for m in rows for p in m["content"]] == expected


@pytest.mark.parametrize("partial", ["", "partial output"])
def test_opencode_imports_current_structured_tool_errors(opencode_db, partial):
    _sql(opencode_db, OPENCODE_V2)
    state = {
        "status": "error",
        "input": {"cmd": "ls"},
        "error": {"type": "PermissionDenied", "message": "Permission denied"},
    }
    if partial:
        state["content"] = _text(partial)
    part = {"type": "tool", "id": "c1", "name": "bash", "state": state}
    with sqlite3.connect(opencode_db) as conn:
        conn.execute(
            "UPDATE session_part SET data = ? WHERE message_id = 'msg_b' AND ordinal = 0",
            (json.dumps(part),),
        )
    conn.close()
    run_import(opencode.SOURCE)
    assistant = _messages(opencode.SOURCE, "ses_1")[1]
    call, reply = assistant["content"]
    assert call["result"] == (
        "partial output\n\nPermission denied" if partial else "Permission denied"
    )

    tid = thread_id_for(opencode.SOURCE, "ses_1")
    for result, writes in [("edited", 0), (partial, 1)]:
        old = {**assistant, "content": [{**call, "result": result}, reply]}
        studio_db.sync_chat_messages(tid, [old], prune_missing = False)
        assert run_import(opencode.SOURCE).messages == writes
        saved = _messages(opencode.SOURCE, "ses_1")[1]
        assert saved["content"] == (assistant if writes else old)["content"]
        assert run_import(opencode.SOURCE).messages == 0


def _msg(tid, n, parent, role, content, **extra):
    msg = {"id": f"{tid}-m{n}", "threadId": tid, "parentId": parent, "role": role}
    return {**msg, "content": content, "createdAt": 10 + n, **extra}


@pytest.fixture
def other(tmp_path, monkeypatch) -> Path:
    (other := tmp_path / "other-studio").mkdir()
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        project = {"id": "p1", "name": "Research", "instructions": "Be brief"}
        studio_db.upsert_chat_project({**project, "createdAt": 1, "updatedAt": 1})
        thread = {"modelType": "base", "modelId": "unsloth/model-GGUF", "createdAt": 10}
        for tid, pid, archived in (("t1", "p1", False), ("t2", None, True)):
            meta = {"id": tid, "title": f"Chat {tid}", "projectId": pid, "archived": archived}
            studio_db.upsert_chat_thread({**thread, **meta, "updatedAt": 20})
            turns = [_msg(tid, 1, None, "user", _text("hello"))]
            turns.append(_msg(tid, 2, f"{tid}-m1", "assistant", _text("hi")))
            studio_db.sync_chat_messages(tid, turns)
    return other


def _add_source_reply(other, monkeypatch, parent, content, **extra):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        reply = _msg("t1", 3, parent, "assistant", content, **extra)
        studio_db.sync_chat_messages("t1", [reply], prune_missing = False)


def test_unsloth_merges_another_installs_chats_and_projects_by_path(tmp_path, other, client):
    for bad in ("relative/path", str(tmp_path / "none")):
        assert client.post("/api/import/unsloth", json = {"path": bad}).status_code == 400
    body = client.post("/api/import/unsloth", json = {"path": str(other)}).json()
    assert (body["new_chats"], body["messages"], body["projects"]) == (2, 4, 1)
    assert client.get("/api/import/unsloth/candidates").status_code == 200

    t1, t2 = _thread(unsloth.SOURCE, "t1"), _thread(unsloth.SOURCE, "t2")
    project = studio_db.get_chat_project(t1["projectId"])
    assert (project["name"], project["instructions"]) == ("Research", "Be brief")
    assert (t1["title"], t1["modelId"], t1["archived"]) == ("Chat t1", "unsloth/model-GGUF", False)
    assert (t2["projectId"], t2["archived"]) == (None, True)
    rows = studio_db.list_chat_messages(t1["id"])
    assert rows[1]["parentId"] == rows[0]["id"]
    assert run_import(unsloth.SOURCE, home = other).messages == 0
    assert run_import(unsloth.SOURCE, home = other / "studio.db").new_chats == 0


@pytest.mark.parametrize("auto_sync", [False, True])
@pytest.mark.parametrize("local", ["", "Use plain words"])
def test_unsloth_reimport_respects_local_project_instructions(other, monkeypatch, auto_sync, local):
    run_import(unsloth.SOURCE, home = other)
    project_id = _thread(unsloth.SOURCE, "t1")["projectId"]
    project = studio_db.get_chat_project(project_id)
    assert project["instructions"] == "Be brief"
    studio_db.upsert_chat_project({**project, "instructions": local, "updatedAt": 99})

    assert run_import(unsloth.SOURCE, home = other, skip_unchanged = auto_sync).messages == 0
    saved = studio_db.get_chat_project(project_id)
    assert (saved["instructions"], saved["updatedAt"]) == (local, 99)

    _add_source_reply(other, monkeypatch, "t1-m2", _text("again"))
    assert run_import(unsloth.SOURCE, home = other, skip_unchanged = auto_sync).messages == 1
    assert studio_db.get_chat_project(project_id)["instructions"] == local


def test_unsloth_reimport_finds_new_turns_after_a_source_deletion(other, monkeypatch):
    run_import(unsloth.SOURCE, home = other)
    thread_id = _thread(unsloth.SOURCE, "t1")["id"]
    first = studio_db.list_chat_messages(thread_id)[0]["id"]
    studio_db.sync_chat_messages(thread_id, [], prune_missing = True)
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("DELETE FROM chat_messages WHERE id = 't1-m2'")
    _add_source_reply(other, monkeypatch, "t1-m1", _text("again"))
    assert run_import(unsloth.SOURCE, home = other).messages == 1
    rows = studio_db.list_chat_messages(thread_id)
    assert [(r["id"] == first, r["content"][0]["text"]) for r in rows] == [(False, "again")]


def test_unsloth_import_detaches_source_run_links(other, monkeypatch):
    links = {"generationRunId": "run-1", "generationStatus": "running", "serverManaged": True}
    content = [{"type": "text", "text": "report", "researchRunId": "r-1"}]
    custom = {"researchRunId": "r-1", "keep": 1}
    _add_source_reply(other, monkeypatch, "t1-m2", content, metadata = {**links, "custom": custom})
    run_import(unsloth.SOURCE, home = other)
    row = studio_db.list_chat_messages(_thread(unsloth.SOURCE, "t1")["id"])[-1]
    assert (row["content"], row["metadata"]) == (_text("report"), {"custom": {"keep": 1}})


def _add_source_pair_archive_and_fork(other, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        for tid, model in (("c1", "model1"), ("c2", "model2")):
            meta = {"id": tid, "title": "Compare q", "modelType": model, "pairId": "pair-1"}
            studio_db.upsert_chat_thread({**meta, "modelId": "m", "createdAt": 30})
            studio_db.sync_chat_messages(tid, [_msg(tid, 1, None, "user", _text("q"))])
        studio_db.update_chat_project("p1", {"archived": True, "memoryMode": "off"})
        settings = {"temperature": 0.2, "reasoningEnabled": False, "systemPrompt": "Pirate"}
        settings |= {"fullAccess": True, "permissionMode": "off", "toolsEnabled": True}
        studio_db.write_chat_thread_settings("t1", replace = settings)
        ids = iter(["f1", "f1-m1", "f1-m2"])
        studio_db.fork_chat_thread("t1", "t1-m2", "f1", 40, lambda: next(ids))


def _sidebar():
    return sorted(
        (r["type"], r["title"], len(r["threadIds"]))
        for r in studio_db.list_chat_sidebar_rows()["rows"]
    )


def test_unsloth_import_keeps_compare_pairs_archived_projects_settings_and_forks(
    other, monkeypatch
):
    _add_source_pair_archive_and_fork(other, monkeypatch)
    run_import(unsloth.SOURCE, home = other)

    c1, c2 = _thread(unsloth.SOURCE, "c1"), _thread(unsloth.SOURCE, "c2")
    assert c1["pairId"] == c2["pairId"] and c1["pairId"] not in (None, "pair-1")
    assert ("compare", "Compare q", 2) in _sidebar()
    t1, fork = _thread(unsloth.SOURCE, "t1"), _thread(unsloth.SOURCE, "f1")
    assert studio_db.get_chat_project(t1["projectId"])["archived"] is True
    assert studio_db.get_chat_project(t1["projectId"])["memoryMode"] == "off"
    assert t1["settings"] == {"temperature": 0.2, "reasoningEnabled": False}
    assert fork["settings"] == t1["settings"]
    rows = studio_db.list_chat_messages(fork["id"])
    assert fork["forkedFromThreadId"] == t1["id"]
    assert fork["forkedFromMessageId"] == studio_db.list_chat_messages(t1["id"])[1]["id"]
    assert (fork["forkBoundaryMessageId"], fork["forkTitleBase"]) == (rows[1]["id"], "Chat t1")

    studio_db.update_chat_project(
        t1["projectId"], {"archived": False, "memoryMode": "project_only"}
    )
    run_import(unsloth.SOURCE, home = other)
    project = studio_db.get_chat_project(t1["projectId"])
    assert (project["archived"], project["memoryMode"]) == (False, "project_only")

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.update_chat_project("p1", {"memoryMode": "project_only"})
    modes = {p.slug: p.memory_mode for p in unsloth.list_projects(other)}
    assert modes["p1"] == "project_only"


def test_unsloth_import_merges_only_new_sidebar_rows(other, monkeypatch):
    from storage.sidebar_sections import get_sidebar_layout, save_sidebar_layout

    _add_source_pair_archive_and_fork(other, monkeypatch)
    section = {"name": "Travel", "sort": "manual", "createdAt": 5}
    source = {
        "sections": {"s": section, "unused": section, "gone": None},
        "sectionByChatId": {
            "pair-1": "s",
            "t2": "s",
            "f1": "gone",
            "empty": "unused",
            "t1": None,
        },
        "sectionByProjectId": {"p1": "s"},
        "sectionByPageId": {"page": "unused"},
        "sectionOrder": ["pinned", "s", "unused", "projects"],
        "rowOrder": {"s": ["pair-1", "page", "p1", "missing", "t2"]},
    }
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_app_settings({"sidebarSections": source})
        studio_db.upsert_chat_thread({**studio_db.get_chat_thread("t2"), "id": "empty"})
    local = {
        "sections": {"s": {"name": "Home", "sort": "updated"}},
        "sectionOrder": ["s", "pinned", "projects"],
    }
    studio_db.upsert_app_settings({"sidebarSections": local})

    assert run_import(unsloth.SOURCE, home = other).skipped == 1
    layout = get_sidebar_layout()
    pair = _thread(unsloth.SOURCE, "c1")["pairId"]
    chat = _thread(unsloth.SOURCE, "t2")["id"]
    project = _thread(unsloth.SOURCE, "t1")["projectId"]
    imported = layout["sectionByChatId"][chat]
    assert layout == {
        "sections": {**local["sections"], imported: section},
        "sectionByChatId": {pair: imported, chat: imported},
        "sectionByProjectId": {project: imported},
        "sectionByPageId": {},
        "sectionOrder": ["s", "pinned", imported, "projects"],
        "rowOrder": {imported: [pair, project, chat]},
    }

    edited = {
        **layout,
        "sectionByChatId": {pair: imported, chat: "s"},
        "sectionByProjectId": {},
        "rowOrder": {imported: [pair]},
    }
    save_sidebar_layout("edit", layout, edited, importing = False)
    _add_source_reply(other, monkeypatch, "t1-m2", _text("again"))
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_chat_thread({**studio_db.get_chat_thread("t2"), "id": "new"})
        studio_db.sync_chat_messages("new", [_msg("new", 1, None, "user", _text("new"))])
        source["sectionByChatId"].update({"new": "s", "t1": "s"})
        studio_db.upsert_app_settings({"sidebarSections": source})
    assert run_import(unsloth.SOURCE, home = other).new_chats == 1
    edited["sectionByChatId"][_thread(unsloth.SOURCE, "new")["id"]] = imported
    assert get_sidebar_layout() == edited


def test_unsloth_late_compare_pane_does_not_move_its_imported_pair(other, monkeypatch):
    from storage.sidebar_sections import get_sidebar_layout

    def add_pane(tid, turns):
        meta = {"id": tid, "title": "Compare", "modelType": tid, "pairId": "pair-1"}
        studio_db.upsert_chat_thread({**meta, "modelId": "m", "createdAt": 30})
        studio_db.sync_chat_messages(tid, turns)

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        add_pane("c1", [_msg("c1", 1, None, "user", _text("q"))])
        add_pane("c2", [])
    run_import(unsloth.SOURCE, home = other)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        add_pane("c2", [_msg("c2", 1, None, "user", _text("q"))])
        filed = {"sections": {"s": {"name": "Trip", "sort": "manual"}}}
        studio_db.upsert_app_settings(
            {"sidebarSections": {**filed, "sectionByChatId": {"pair-1": "s"}}}
        )
    assert run_import(unsloth.SOURCE, home = other).new_chats == 1
    assert get_sidebar_layout().get("sectionByChatId", {}) == {}


def test_unsloth_later_import_keeps_the_source_order(other, monkeypatch):
    from storage.sidebar_sections import get_sidebar_layout

    def save(sections, chats, rows):
        filed = {name: {"name": name, "sort": "manual"} for name in sections}
        layout = {"sections": filed, "sectionByChatId": chats, "sectionByProjectId": {"p1": "b"}}
        studio_db.upsert_app_settings(
            {"sidebarSections": {**layout, "sectionOrder": sections, "rowOrder": {"b": rows}}}
        )

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        save(["b"], {"t2": "b"}, ["p1", "t2"])
    run_import(unsloth.SOURCE, home = other)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        for tid in ("new", "solo"):
            studio_db.upsert_chat_thread({**studio_db.get_chat_thread("t2"), "id": tid})
            studio_db.sync_chat_messages(tid, [_msg(tid, 1, None, "user", _text("q"))])
        save(["a", "b"], {"t2": "b", "new": "b", "solo": "a"}, ["p1", "new", "gone", "t2"])
    run_import(unsloth.SOURCE, home = other)

    layout = get_sidebar_layout()
    chats = {tid: _thread(unsloth.SOURCE, tid)["id"] for tid in ("t2", "new", "solo")}
    a, b = (layout["sectionByChatId"][chats[tid]] for tid in ("solo", "t2"))
    assert [key for key in layout["sectionOrder"] if key in (a, b)] == [a, b]
    project = _thread(unsloth.SOURCE, "t1")["projectId"]
    assert layout["rowOrder"][b] == [project, chats["new"], chats["t2"]]


def test_unsloth_appends_pins_for_new_sidebar_rows_in_source_order(other, monkeypatch):
    _add_source_pair_archive_and_fork(other, monkeypatch)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_chat_thread({**studio_db.get_chat_thread("t2"), "id": "empty"})
        studio_db.migrate_chat_pins(["t2", "empty", "pair-1", "t1"])
    studio_db.upsert_chat_thread(
        {"id": "local", "title": "Local", "modelType": "base", "createdAt": 1}
    )
    studio_db.migrate_chat_pins(["local"])

    summary = run_import(unsloth.SOURCE, home = other, exclude = frozenset({"p1"}))
    assert summary.skipped == 1
    chat = _thread(unsloth.SOURCE, "t2")["id"]
    pair = _thread(unsloth.SOURCE, "c1")["pairId"]
    assert studio_db.get_chat_pins() == ["local", chat, pair]

    studio_db.upsert_chat_settings_merge({"pinnedChatIds": ["local", pair]})
    run_import(unsloth.SOURCE, home = other)
    assert studio_db.get_chat_pins() == ["local", pair, _thread(unsloth.SOURCE, "t1")["id"]]


def test_unsloth_imports_pins_without_valid_sections(other, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.migrate_chat_pins(["t2", "t1"])
        studio_db.upsert_app_settings({"sidebarSections": {"sections": {"s": {"sort": "bad"}}}})
    assert run_import(unsloth.SOURCE, home = other).new_chats == 2
    assert studio_db.get_chat_pins() == [_thread(unsloth.SOURCE, tid)["id"] for tid in ("t2", "t1")]


def test_unsloth_imports_sections_even_with_legacy_chat_settings(other, monkeypatch):
    from storage.sidebar_sections import get_sidebar_layout

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        layout = {
            "sections": {"s": {"name": "Trip", "sort": "manual"}},
            "sectionByChatId": {"t2": "s"},
        }
        studio_db.upsert_app_settings({"sidebarSections": layout})
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("ALTER TABLE chat_settings RENAME COLUMN value_json TO value")
    assert run_import(unsloth.SOURCE, home = other).new_chats == 2
    assert _thread(unsloth.SOURCE, "t2")["id"] in get_sidebar_layout()["sectionByChatId"]
    assert not studio_db.get_chat_pins()


def test_unsloth_partial_import_respects_deleted_sections(other, monkeypatch):
    from storage.sidebar_sections import get_sidebar_layout, save_sidebar_layout

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        source = {
            "sections": {"s": {"name": "Trip", "sort": "manual"}},
            "sectionByProjectId": {"p1": "s"},
            "sectionByChatId": {"t2": "s"},
            "rowOrder": {"s": ["p1", "t2"]},
        }
        studio_db.upsert_app_settings({"sidebarSections": source})
    run_import(unsloth.SOURCE, home = other, exclude = frozenset({"p1"}))
    layout = get_sidebar_layout()
    chat = _thread(unsloth.SOURCE, "t2")["id"]
    assert layout["sectionByProjectId"] == {}
    assert layout["rowOrder"] == {layout["sectionByChatId"][chat]: [chat]}
    empty = {k: type(v)() for k, v in layout.items()}
    save_sidebar_layout("delete", layout, empty, importing = False)
    assert run_import(unsloth.SOURCE, home = other).projects == 1
    assert get_sidebar_layout() == empty


def test_unsloth_import_files_a_project_without_chats(other, monkeypatch):
    from storage.sidebar_sections import get_sidebar_layout

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_chat_project({"id": "p2", "name": "Plans", "createdAt": 1, "updatedAt": 1})
        source = {
            "sections": {"s": {"name": "Trip", "sort": "manual"}},
            "sectionByProjectId": {"p2": "s"},
        }
        studio_db.upsert_app_settings({"sidebarSections": source})
    run_import(unsloth.SOURCE, home = other)
    layout = get_sidebar_layout()
    section = layout["sectionByProjectId"][project_id_for(unsloth.SOURCE, "p2")]
    assert layout["sections"][section]["name"] == "Trip"


def test_unsloth_invalid_sidebar_does_not_prevent_chat_import(other, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        source = {"sections": {"s": {"sort": "bad"}}, "sectionByChatId": {"t2": "s"}}
        studio_db.upsert_app_settings({"sidebarSections": source})
    assert run_import(unsloth.SOURCE, home = other).new_chats == 2
    assert studio_db.get_app_setting("sidebarSections") is None


def test_unsloth_import_restores_the_same_chat_settings_as_a_backup_restore():
    ts = Path(__file__).parents[2] / "frontend/src/features/chat/utils/studio-backup-import.ts"
    block = re.search(
        r"RESTORABLE_SETTING_KEYS = new Set<string>\(\[(.*?)\]",
        ts.read_text(encoding = "utf-8"),
        re.S,
    )
    assert set(re.findall(r'"(\w+)"', block.group(1))) == unsloth._RESTORABLE_SETTING_KEYS


def test_unsloth_import_keeps_only_valid_allowlisted_settings(other):
    valid = {"temperature": 0.5, "topK": -1, "reasoningEnabled": False, "seed": None}
    settings = {
        **valid,
        "temperature": "0.5",
        "topP": float("nan"),
        "minP": 1.5,
        "reasoningEffort": ["low"],
        "systemPrompt": "Source prompt",
        "fullAccess": True,
        "permissionMode": "off",
        "toolsEnabled": True,
    }
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute(
            "UPDATE chat_threads SET settings_json = ? WHERE id = 't1'", (json.dumps(settings),)
        )
    run_import(unsloth.SOURCE, home = other)
    assert _thread(unsloth.SOURCE, "t1")["settings"] == valid


def test_unsloth_import_reads_legacy_thread_columns(tmp_path):
    db = _sql(
        tmp_path / "studio.db",
        """
        CREATE TABLE chat_projects (id TEXT PRIMARY KEY, name TEXT, instructions TEXT,
            archived INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE chat_threads (id TEXT PRIMARY KEY, title TEXT, model_type TEXT,
            project_id TEXT, archived INTEGER NOT NULL DEFAULT 0, created_at INTEGER);
        CREATE TABLE chat_messages (id TEXT PRIMARY KEY, thread_id TEXT, role TEXT,
            content_json TEXT, metadata_json TEXT, created_at INTEGER);
        INSERT INTO chat_projects VALUES ('p1', 'Legacy project', 'Be brief', 0);
        INSERT INTO chat_threads VALUES ('old', 'Legacy chat', 'base', 'p1', 0, 10);
        INSERT INTO chat_messages VALUES ('msg', 'old', 'user', '[]', NULL, 10);
        """,
    )
    assert run_import(unsloth.SOURCE, home = db).new_chats == 1
    thread = _thread(unsloth.SOURCE, "old")
    assert (thread["pairId"], thread["forkedFromThreadId"], thread["settings"]) == (
        None,
        None,
        None,
    )


def _png() -> bytes:
    from PIL import Image
    Image.new("RGB", (2, 2)).save(out := io.BytesIO(), "PNG")
    return out.getvalue()


def _add_source_assistants(other, monkeypatch):
    from core.characters import chats, starters
    from storage import characters_db

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        starters.seed_starters()
        teacher = next(c for c in characters_db.list_characters() if c["name"] == "Teacher")
        assistant = {"starters": [], "emoji": "", "webSearch": True, "knowledgeBaseId": "kb-1"}
        extensions = {"unsloth_assistant": assistant, "unsloth_voice": {"studioVoiceId": "v-1"}}
        fields = {"name": "Rent Helper", "description": "Be plain.", "extensions": extensions}
        own = characters_db.create_character(fields, avatar = _png(), avatar_type = "image/png")
        persona = characters_db.create_persona("Alex", "A tenant.")
        opened = {}
        for name, cast in (("own", [own]), ("teacher", [teacher]), ("group", [own, teacher])):
            opened[name] = chats.create_character_chat(
                character_ids = [c["id"] for c in cast],
                persona_id = persona["id"],
                user_name = "Me",
                settings = {"scenario": f"{name} scene"},
            )["threadId"]
            reply = {"kind": "reply", "speakerId": cast[-1]["id"], "speakerName": cast[-1]["name"]}
            turn = _msg(opened[name], 9, None, "assistant", _text("ok"))
            turn |= {"metadata": {"roleplay": reply}, "createdAt": studio_db.now_ms()}
            studio_db.sync_chat_messages(opened[name], [turn], prune_missing = False)
    with sqlite3.connect(other / "studio.db") as conn:
        older = ("An older release's wording.", teacher["id"])
        conn.execute("UPDATE characters SET description = ? WHERE id = ?", older)
    return own["id"], teacher["id"], opened


def _cast_names(thread_id):
    from storage import characters_db
    cast = (characters_db.get_chat_scene(thread_id) or {"cast": []})["cast"]
    return [characters_db.get_character(member["characterId"])["name"] for member in cast]


def test_unsloth_import_keeps_the_assistants_of_its_chats(other, monkeypatch):
    from core.characters.chats import CHARACTER_CHAT_SETTINGS
    from storage import characters_db

    own_id, teacher_id, opened = _add_source_assistants(other, monkeypatch)
    run_import(unsloth.SOURCE, home = other)

    chats = {name: _thread(unsloth.SOURCE, tid) for name, tid in opened.items()}
    names = {name: _cast_names(chat["id"]) for name, chat in chats.items()}
    assert names == {
        "own": ["Rent Helper"],
        "teacher": ["Teacher"],
        "group": ["Rent Helper", "Teacher"],
    }
    assert all(chat["settings"] == CHARACTER_CHAT_SETTINGS for chat in chats.values())
    assert _cast_names(_thread(unsloth.SOURCE, "t1")["id"]) == []

    library = {c["id"]: c for c in characters_db.list_characters()}
    assert sorted(c["name"] for c in library.values()).count("Teacher") == 1
    assert teacher_id not in library
    own = characters_db.get_character(own_id)
    assert own["extensions"] == {
        "unsloth_assistant": {"starters": [], "emoji": "", "webSearch": True}
    }
    assert characters_db.read_avatar("characters", own_id) == _png()
    scene = characters_db.get_chat_scene(chats["group"]["id"])
    assert scene["settings"] == {"scenario": "group scene"}
    persona = characters_db.get_persona(scene["personaId"])
    assert (persona["name"], persona["isDefault"]) == ("Alex", True)
    last = studio_db.list_chat_messages(chats["group"]["id"])[-1]
    assert last["metadata"]["roleplay"]["speakerId"] == scene["cast"][1]["characterId"]

    characters_db.update_character(own_id, {"description": "Mine now."})
    assert run_import(unsloth.SOURCE, home = other).new_chats == 0
    assert characters_db.get_character(own_id)["description"] == "Mine now."
    assert {c["id"] for c in characters_db.list_characters()} == set(library)
    assert len(characters_db.list_personas()) == 1


def test_unsloth_import_keeps_an_edited_starter_apart_from_the_built_in_one(other, monkeypatch):
    from storage import characters_db

    _own, teacher_id, opened = _add_source_assistants(other, monkeypatch)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        characters_db.update_character(teacher_id, {"description": "Teach in verse."})
    run_import(unsloth.SOURCE, home = other)
    scene = characters_db.get_chat_scene(_thread(unsloth.SOURCE, opened["teacher"])["id"])
    assert characters_db.get_character(scene["cast"][0]["characterId"])["description"] == (
        "Teach in verse."
    )
    names = [c["name"] for c in characters_db.list_characters()]
    assert names.count("Teacher") == 2


def test_unsloth_import_does_not_reuse_a_built_in_assistant_edited_here(other, monkeypatch):
    from core.characters import starters
    from storage import characters_db

    _own, _teacher, opened = _add_source_assistants(other, monkeypatch)
    starters.seed_starters()
    mine = next(c for c in characters_db.list_characters() if c["name"] == "Teacher")
    characters_db.update_character(mine["id"], {"description": "Only teach chess."})
    run_import(unsloth.SOURCE, home = other)
    scene = characters_db.get_chat_scene(_thread(unsloth.SOURCE, opened["teacher"])["id"])
    assert characters_db.get_character(scene["cast"][0]["characterId"])["description"] == (
        "An older release's wording."
    )
    assert characters_db.get_character(mine["id"])["description"] == "Only teach chess."


def test_unsloth_import_keeps_two_copies_of_one_character_in_a_group(other, monkeypatch):
    from core.characters import chats
    from storage import characters_db

    fields = {"name": "Twin", "description": "Same."}
    here = characters_db.create_character(fields)["id"]
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        first, second = (characters_db.create_character(fields)["id"] for _ in range(2))
        group = chats.create_character_chat(
            character_ids = [first, second], persona_id = None, user_name = "Me"
        )["threadId"]

    def reply(number, speaker):
        with monkeypatch.context() as m:
            m.setenv("UNSLOTH_STUDIO_HOME", str(other))
            turn = _msg(group, number, None, "assistant", _text("ok"))
            turn |= {"metadata": {"roleplay": {"kind": "reply", "speakerId": speaker}}}
            turn |= {"createdAt": studio_db.now_ms() + number}
            studio_db.sync_chat_messages(group, [turn], prune_missing = False)

    def speakers():
        run_import(unsloth.SOURCE, home = other)
        rows = studio_db.list_chat_messages(_thread(unsloth.SOURCE, group)["id"])
        return [
            row["metadata"]["roleplay"]["speakerId"]
            for row in rows
            if row["content"] == _text("ok")
        ]

    reply(8, first)
    reply(9, second)
    assert speakers() == [here, second]
    cast = characters_db.get_chat_scene(_thread(unsloth.SOURCE, group)["id"])["cast"]
    assert [member["characterId"] for member in cast] == [here, second]
    reply(10, first)
    assert speakers() == [here, second, here]


def test_unsloth_import_leaves_out_an_assistant_picture_that_is_not_an_image(other, monkeypatch):
    from storage import characters_db

    own_id, _teacher, _opened = _add_source_assistants(other, monkeypatch)
    (other / "characters" / f"{own_id}.img").write_bytes(b"<script>alert(1)</script>")
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("UPDATE characters SET avatar_type = 'text/html' WHERE id = ?", (own_id,))
    run_import(unsloth.SOURCE, home = other)
    own = characters_db.get_character(own_id)
    assert (own["hasAvatar"], own["avatarType"]) == (False, None)
    assert characters_db.read_avatar("characters", own_id) is None


def _add_source_documents(
    other,
    documents,
    *,
    start = 0,
):
    from core.rag import store
    from storage import rag_db

    if not rag_db.RAG_AVAILABLE or not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("sqlite-vec cannot be loaded by this Python's sqlite3")
    (uploads := other / "rag" / "uploads").mkdir(parents = True, exist_ok = True)
    conn = rag_db.get_connection()
    for number, (name, text, owner) in enumerate(documents, start):
        if text is not None:
            (uploads / f"{number}.txt").write_text(text, encoding = "utf-8")
        linked, status = owner.pop("linked_folder_id", None), owner.pop("status", "completed")
        scope = (
            store.project_scope(owner["project_id"])
            if "project_id" in owner
            else store.thread_scope(owner["thread_id"])
        )
        store.create_document(
            conn,
            scope = scope,
            filename = name,
            sha256 = hashlib.sha256((text or "").encode()).hexdigest(),
            status = status,
            stored_path = f"C:\\Users\\me\\.unsloth\\studio\\rag\\uploads\\{number}.txt",
            document_id = f"old-doc-{number}",
            linked_folder_id = linked,
            **owner,
        )
    conn.close()


def _indexed_documents(scope):
    from core.rag import store
    from storage import rag_db

    deadline = time.time() + 60
    while time.time() < deadline:
        conn = rag_db.get_connection()
        found = store.list_documents(conn, scope)
        passages = dict(conn.execute("SELECT document_id, text FROM chunks").fetchall())
        conn.close()
        if all(d["status"] in ("completed", "failed") for d in found):
            return {d["filename"]: {**d, "text": passages.get(d["id"])} for d in found}
        time.sleep(0.05)
    raise AssertionError("indexing did not finish in time")


def test_import_can_index_while_another_worker_loads_numpy(monkeypatch):
    import struct
    import sys
    from types import ModuleType
    from core.rag import store

    monkeypatch.setitem(sys.modules, "numpy", ModuleType("numpy"))
    assert store._f32([0.5]) == struct.pack("f", 0.5)


def test_unsloth_import_keeps_project_and_chat_documents(
    other, monkeypatch, client, stub_embeddings
):
    from core.rag import store

    result = [{"documentId": "old-doc-0", "filename": "lease.txt"}]
    call = {"type": "tool-call", "toolCallId": "c1", "toolName": "search", "args": {}}
    _add_source_reply(other, monkeypatch, "t1-m2", [{**call, "result": result}])
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(
            other,
            [
                ("lease.txt", "Notice is 75 days.", {"project_id": "p1"}),
                ("empty.txt", "", {"project_id": "p1"}),
                ("gone.txt", None, {"project_id": "p1"}),
                ("synced.txt", "x", {"project_id": "p1", "linked_folder_id": "f1"}),
                ("hidden.txt", "x", {"project_id": "p1", "status": "failed"}),
                ("cat.txt", "The cat is called Whisker.", {"thread_id": "t2"}),
            ],
        )
    body = client.post("/api/import/unsloth", json = {"path": str(other)}).json()
    assert (body["new_chats"], body["warnings"]) == (2, [])
    assert body["missing_documents"] == ["gone.txt"]
    assert list(body["indexing_documents"].values()) == ["cat.txt", "lease.txt", "empty.txt"]

    t1, t2 = _thread(unsloth.SOURCE, "t1"), _thread(unsloth.SOURCE, "t2")
    project = _indexed_documents(store.project_scope(t1["projectId"]))
    assert {name: (d["status"], d["text"]) for name, d in project.items()} == {
        "lease.txt": ("completed", "Notice is 75 days."),
        "empty.txt": ("failed", None),
    }
    chat = _indexed_documents(store.thread_scope(t2["id"]))
    assert {name: d["text"] for name, d in chat.items()} == {
        "cat.txt": "The cat is called Whisker."
    }
    cited = studio_db.list_chat_messages(t1["id"])[-1]["content"][0]["result"][0]
    assert cited["documentId"] == project["lease.txt"]["id"]

    again = client.post("/api/import/unsloth", json = {"path": str(other)}).json()
    assert (again["new_chats"], again["missing_documents"]) == (0, [])
    assert _indexed_documents(store.project_scope(t1["projectId"])) == project
    assert _indexed_documents(store.thread_scope(t2["id"])) == chat


def test_unsloth_reimport_points_new_replies_at_the_copied_documents(
    other, monkeypatch, stub_embeddings
):
    from core.rag import store

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(
            other,
            [
                ("Home/lease.txt", "Notice is 75 days.", {"project_id": "p1"}),
                ("cat.txt", "The cat is called Whisker.", {"thread_id": "t2"}),
            ],
        )
    run_import(unsloth.SOURCE, home = other)
    t1, t2 = _thread(unsloth.SOURCE, "t1"), _thread(unsloth.SOURCE, "t2")
    scopes = (store.project_scope(t1["projectId"]), store.thread_scope(t2["id"]))
    lease, cat = copied = [d for s in scopes for d in _indexed_documents(s).values()]

    call = {"type": "tool-call", "toolCallId": "c1", "toolName": "search", "args": {}}
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        t3 = {"id": "t3", "title": "Chat t3", "modelType": "base", "modelId": "m"}
        studio_db.upsert_chat_thread({**t3, "projectId": "p1", "createdAt": 50})
        for tid, cited in (("t1", "old-doc-0"), ("t2", "old-doc-1"), ("t3", "old-doc-0")):
            content = [{**call, "result": [{"documentId": cited}]}]
            reply = _msg(tid, 9, None, "assistant", content)
            studio_db.sync_chat_messages(tid, [reply], prune_missing = False)
    summary = run_import(unsloth.SOURCE, home = other)
    assert (summary.new_chats, summary.messages, summary.indexing_documents) == (1, 3, {})
    for tid, document in (("t1", lease), ("t2", cat), ("t3", lease)):
        reply = studio_db.list_chat_messages(_thread(unsloth.SOURCE, tid)["id"])[-1]
        assert reply["content"][0]["result"] == [{"documentId": document["id"]}]
    assert [d for s in scopes for d in _indexed_documents(s).values()] == copied


def _cite_uploads(other, monkeypatch, tid, turn, *numbers):
    from core.inference.tools import RAG_SOURCES_SENTINEL
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        sources = [{"documentId": f"old-doc-{n}"} for n in numbers]
        result = f"Found it.{RAG_SOURCES_SENTINEL}{json.dumps(sources)}"
        call = {"type": "tool-call", "toolCallId": f"c{turn}", "toolName": "search", "args": {}}
        reply = _msg(tid, turn, None, "assistant", [{**call, "result": result}])
        studio_db.sync_chat_messages(tid, [reply], prune_missing = False)


def _cited_uploads(reply):
    from core.inference.tool_loop_controller import _split_rag_sources
    return [source["documentId"] for source in _split_rag_sources(reply["content"][0]["result"])[1]]


@pytest.mark.parametrize("automatic", [False, True])
def test_unsloth_sync_indexes_new_citations_without_reviving_deletions(
    other, monkeypatch, stub_embeddings, automatic
):
    from core.rag import store
    from storage import rag_db

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(other, [("lease.txt", "Old notice.", {"project_id": "p1"})])
    sync.import_source("unsloth", home = other)
    t1, t2 = _thread(unsloth.SOURCE, "t1"), _thread(unsloth.SOURCE, "t2")
    project, chat = store.project_scope(t1["projectId"]), store.thread_scope(t2["id"])
    removed = _indexed_documents(project)["lease.txt"]["id"]
    conn = rag_db.get_connection()
    store.delete_document(conn, removed)
    conn.close()

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(
            other,
            [
                ("lease.txt", "New notice.", {"project_id": "p1"}),
                ("lease.txt", "Chat notice.", {"thread_id": "t2"}),
                ("uncited.txt", "Unrelated.", {"project_id": "p1"}),
            ],
            start = 1,
        )
    _cite_uploads(other, monkeypatch, "t1", 3, 0, 1)
    _cite_uploads(other, monkeypatch, "t2", 3, 2)
    sync.set_auto_sync(automatic)

    def update():
        return (
            sync.sync_all()["unsloth"] if automatic else sync.import_source("unsloth", home = other)
        )

    assert list(update().indexing_documents.values()) == ["lease.txt", "lease.txt"]
    for row, scope, text in ((t1, project, "New notice."), (t2, chat, "Chat notice.")):
        doc = _indexed_documents(scope)["lease.txt"]
        assert doc["text"] == text
        reply = studio_db.list_chat_messages(row["id"])[-1]
        assert _cited_uploads(reply)[-1] == doc["id"]
    assert update().messages == 0
    _cite_uploads(other, monkeypatch, "t1", 4, 0, 1)
    assert update().indexing_documents == {}
    conn = rag_db.get_connection()
    assert len(store.list_documents(conn, project)) == len(store.list_documents(conn, chat)) == 1
    conn.close()


def test_unsloth_sync_baselines_legacy_scopes(other, monkeypatch, stub_embeddings):
    from core.rag import store
    from storage import rag_db

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(other, [("old.txt", "Deleted here.", {"project_id": "p1"})])
    sync.import_source("unsloth", home = other)
    with studio_db.connection("BEGIN IMMEDIATE") as conn:
        conn.execute("DELETE FROM external_import_sessions WHERE source = 'unsloth:documents'")
    project = store.project_scope(_thread(unsloth.SOURCE, "t1")["projectId"])
    conn = rag_db.get_connection()
    store.delete_document(conn, _indexed_documents(project)["old.txt"]["id"])
    conn.close()
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(other, [("new.txt", "New.", {"project_id": "p1"})], start = 1)
    for turn in (3, 4):
        _cite_uploads(other, monkeypatch, "t1", turn, 0, 1)
        sync.import_source("unsloth", home = other)
        assert list(_indexed_documents(project)) == ["new.txt"]


def test_unsloth_sync_keeps_uploads_made_between_idle_syncs_after_a_legacy_import(
    other, monkeypatch, stub_embeddings
):
    from core.rag import store

    sync.import_source("unsloth", home = other)
    with studio_db.connection("BEGIN IMMEDIATE") as conn:
        conn.execute("DELETE FROM external_import_sessions WHERE source = 'unsloth:documents'")
    state = sync.source_states()["unsloth"]
    state.pop("documentsCutoff", None)
    studio_db.upsert_app_setting_map_entry(sync.SOURCES_KEY, "unsloth", state)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(other, [("new.txt", "New.", {"project_id": "p1"})])
    for _ in range(2):
        time.sleep(0.01)
        assert sync.import_source("unsloth", home = other).messages == 0
    _cite_uploads(other, monkeypatch, "t1", 3, 0)
    sync.import_source("unsloth", home = other)
    project = store.project_scope(_thread(unsloth.SOURCE, "t1")["projectId"])
    assert list(_indexed_documents(project)) == ["new.txt"]


def test_unsloth_sync_retries_a_citation_after_a_failed_lookup(other, monkeypatch, stub_embeddings):
    from core.rag import store

    run_import(unsloth.SOURCE, home = other)
    project = store.project_scope(_thread(unsloth.SOURCE, "t1")["projectId"])
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(other, [("new.txt", "New.", {"project_id": "p1"})])

    def locked(*_):
        raise sqlite3.OperationalError("database is locked")

    _cite_uploads(other, monkeypatch, "t1", 3, 0)
    with monkeypatch.context() as m:
        m.setattr(store, "document_by_hash", locked)
        assert run_import(unsloth.SOURCE, home = other).missing_documents == ["new.txt"]
    _cite_uploads(other, monkeypatch, "t1", 4, 0)
    run_import(unsloth.SOURCE, home = other)
    here = _indexed_documents(project)["new.txt"]["id"]

    _cite_uploads(other, monkeypatch, "t1", 5, 0)
    with monkeypatch.context() as m:
        m.setattr(store, "get_document", locked)
        run_import(unsloth.SOURCE, home = other)
    rows = studio_db.list_chat_messages(_thread(unsloth.SOURCE, "t1")["id"])
    assert [_cited_uploads(reply) for reply in rows[-3:]] == [[here]] * 3


@pytest.mark.parametrize("missing", [False, True])
def test_unsloth_sync_repairs_a_retried_document_in_unchanged_chats(
    other, monkeypatch, stub_embeddings, missing
):
    from core.rag import parsers, store

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        chat = {**studio_db.get_chat_thread("t1"), "id": "t3", "title": "Chat t3"}
        studio_db.upsert_chat_thread(chat)
        text = None if missing else "Retry."
        _add_source_documents(other, [("retry.txt", text, {"project_id": "p1"})])
    for tid in ("t1", "t3"):
        _cite_uploads(other, monkeypatch, tid, 3, 0)

    def fail(path):
        raise OSError("Temporary read failure")

    with monkeypatch.context() as m:
        m.setattr(parsers, "parse", fail)
        summary = run_import(unsloth.SOURCE, home = other)
        assert summary.missing_documents == (["retry.txt"] if missing else [])
        project = store.project_scope(_thread(unsloth.SOURCE, "t1")["projectId"])
        assert [d["status"] for d in _indexed_documents(project).values()] == (
            [] if missing else ["failed"]
        )
    (other / "rag" / "uploads" / "0.txt").write_text("Retry.", encoding = "utf-8")
    _cite_uploads(other, monkeypatch, "t1", 4, 0)
    run_import(unsloth.SOURCE, home = other)
    here = _indexed_documents(project)["retry.txt"]["id"]
    for tid in ("t1", "t3"):
        rows = studio_db.list_chat_messages(_thread(unsloth.SOURCE, tid)["id"])
        assert _cited_uploads(rows[-1]) == [here]


def test_unsloth_sync_retries_missing_and_failed_citations(other, monkeypatch, stub_embeddings):
    from core.rag import parsers, store

    run_import(unsloth.SOURCE, home = other)
    project = store.project_scope(_thread(unsloth.SOURCE, "t1")["projectId"])
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(
            other,
            [
                ("lost.txt", None, {"project_id": "p1"}),
                ("retry.txt", "Retry.", {"project_id": "p1"}),
            ],
        )
    _cite_uploads(other, monkeypatch, "t1", 3, 0, 1)

    def fail(path):
        raise OSError("Temporary read failure")

    with monkeypatch.context() as m:
        m.setattr(parsers, "parse", fail)
        assert run_import(unsloth.SOURCE, home = other).missing_documents == ["lost.txt"]
        assert _indexed_documents(project)["retry.txt"]["status"] == "failed"

    (other / "rag" / "uploads" / "0.txt").write_text("Found.")
    _cite_uploads(other, monkeypatch, "t1", 4, 0, 1)
    run_import(unsloth.SOURCE, home = other)
    docs = _indexed_documents(project)
    assert {d["text"] for d in docs.values()} == {"Found.", "Retry."}
    rows = studio_db.list_chat_messages(_thread(unsloth.SOURCE, "t1")["id"])
    for reply in rows[-2:]:
        assert _cited_uploads(reply) == [docs[name]["id"] for name in ("lost.txt", "retry.txt")]


def test_unsloth_import_indexes_a_few_documents_at_a_time(other, monkeypatch, stub_embeddings):
    from core.rag import parsers, store

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        _add_source_documents(
            other, [(f"{n}.txt", f"Note number {n}.", {"project_id": "p1"}) for n in range(12)]
        )
    lock, running, most = threading.Lock(), [0], [0]
    parse = parsers.parse

    def slow_parse(path):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return parse(path)

    monkeypatch.setattr(parsers, "parse", slow_parse)
    summary = run_import(unsloth.SOURCE, home = other)
    assert (len(summary.indexing_documents), summary.missing_documents) == (12, [])
    project = _thread(unsloth.SOURCE, "t1")["projectId"]
    done = _indexed_documents(store.project_scope(project))
    assert [d["status"] for d in done.values()] == ["completed"] * 12
    assert most[0] <= 2


def test_unsloth_import_reads_a_document_store_from_before_linked_folders(other, stub_embeddings):
    from core.rag import store

    (uploads := other / "rag" / "uploads").mkdir(parents = True)
    (uploads / "a.txt").write_text("Notice is 75 days.")
    _sql(
        other / "rag" / "rag.db",
        """
        CREATE TABLE documents (id TEXT PRIMARY KEY, scope TEXT, project_id TEXT, filename TEXT,
            stored_path TEXT, created_at TEXT);
        INSERT INTO documents VALUES
            ('d1', 'project_p1', 'p1', 'lease.txt', '/home/me/rag/uploads/a.txt', '2026');
        """,
    )
    assert run_import(unsloth.SOURCE, home = other).missing_documents == []
    project = _thread(unsloth.SOURCE, "t1")["projectId"]
    assert list(_indexed_documents(store.project_scope(project))) == ["lease.txt"]


def test_unsloth_import_brings_the_chats_when_the_document_store_is_damaged(other):
    (other / "rag").mkdir()
    (other / "rag" / "rag.db").write_bytes(b"not a database" * 100)
    summary = run_import(unsloth.SOURCE, home = other)
    assert (summary.new_chats, summary.missing_documents) == (2, ["rag.db"])


def test_unsloth_refuses_its_own_folder_and_a_folder_without_chats(tmp_path):
    studio_db.list_chat_threads()  # creates this install's studio.db
    with pytest.raises(ValueError):
        run_import(unsloth.SOURCE, home = Path(os.environ["UNSLOTH_STUDIO_HOME"]))
    with pytest.raises(FileNotFoundError):
        run_import(unsloth.SOURCE, home = tmp_path / "nothing")


def test_a_reviewed_import_leaves_out_unchecked_projects_and_remembers_it(
    claude_home, app_and_api, client
):
    projects = client.get("/api/import/claude/projects").json()
    expected = [("-Users-me-api", "api", 1), ("-Users-me-app", "app", 1)]
    assert sorted((p["key"], p["name"], p["chats"]) for p in projects) == expected
    body = client.post("/api/import/claude", json = {"excluded": ["-Users-me-api"]}).json()
    assert (body["new_chats"], _thread(claude.SOURCE, "b")) == (1, None)
    _cwd_session(claude_home, "c", "/Users/me/app")
    assert client.post("/api/import/claude").json()["new_chats"] == 1
    assert _thread(claude.SOURCE, "b") is None
    state = client.get("/api/import/overview").json()["sources"]["claude"]
    assert state["excluded"] == ["-Users-me-api"] and state["lastImportedAt"] > 0


def test_a_saved_selection_applies_to_the_next_import(app_and_api, client):
    saved = client.put("/api/import/claude/selection", json = {"excluded": ["-Users-me-app"]})
    assert saved.json()["excluded"] == ["-Users-me-app"]
    client.post("/api/import/claude")
    assert _thread(claude.SOURCE, "a") is None and _thread(claude.SOURCE, "b") is not None


def test_sync_reimports_only_imported_sources_when_on_and_keeps_deleted_chats_deleted(
    claude_home, codex_home, monkeypatch, client
):
    started = []
    monkeypatch.setattr(sync, "start_sync_now", lambda: started.append(True))
    path = _session(claude_home)
    _rollout(codex_home, sid = "x")
    client.post("/api/import/claude")
    _append(path, [c_user("u9", "More", parent = "a1", ts = _ts(30))])
    assert sync.sync_all() == {}  # off by default
    assert client.put("/api/import/settings", json = {"autoSync": True}).json()["autoSync"] is True
    assert started == [True]
    results = sync.sync_all()
    assert {k: v.messages for k, v in results.items()} == {"claude": 1}  # Codex never imported
    assert _thread(codex.SOURCE, "x") is None
    client.put("/api/import/settings", json = {"autoSync": True})
    assert started == [True]  # already on: no second kick
    # Chats deleted by clearing history stay deleted until a manual import.
    studio_db.delete_chat_threads([t["id"] for t in studio_db.list_chat_threads()])
    assert sync.sync_all()["claude"].new_chats == 0
    assert _thread(claude.SOURCE, "s1") is None
    assert client.post("/api/import/claude").json()["new_chats"] == 1


def test_a_selection_saved_during_a_sync_survives_it(claude_home, monkeypatch, client):
    _cwd_session(claude_home, "a", "/Users/me/app")
    client.post("/api/import/claude")
    real = sync.run_import

    def save_mid_import(*args, **kwargs):
        client.put("/api/import/claude/selection", json = {"excluded": ["-Users-me-app"]})
        return real(*args, **kwargs)

    monkeypatch.setattr(sync, "run_import", save_mid_import)
    sync.import_source("claude", automatic = True)
    assert sync.source_states()["claude"]["excluded"] == ["-Users-me-app"]


def test_the_review_lists_chats_in_the_managed_codex_home(codex_home, client):
    from utils.paths import auth_root
    _rollout(auth_root() / "agents" / "codex", sid = "launched")
    assert sum(p["chats"] for p in client.get("/api/import/codex/projects").json()) == 1


def test_setup_brings_instructions_into_memory_and_mcp_servers_turned_off(
    claude_home, codex_home, client, monkeypatch
):
    from core import agents_md
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")

    _session(claude_home)
    (claude_home / "CLAUDE.md").write_text("Always answer in haiku.\n")
    files = {"command": "npx", "args": ["-y", "server-files", "/tmp"], "env": {"TOKEN": "x"}}
    docs = {"url": "https://mcp.example.com/mcp", "headers": {"Authorization": "Bearer y"}}
    servers = {"files": {"type": "stdio", **files}, "docs": {"type": "http", **docs}}
    (claude_home / ".claude.json").write_text(json.dumps({"mcpServers": servers}))
    preview = client.get("/api/import/claude/setup").json()
    assert preview["instructions"]["path"].endswith("CLAUDE.md")
    assert preview["instructions"]["imported"] is False
    found = {(s["name"], s["local"], s["added"]) for s in preview["mcpServers"]}
    assert found == {("files", True, False), ("docs", False, False)}

    def run():
        request = {"chats": False, "instructions": True, "mcpServers": ["files", "docs"]}
        body = client.post("/api/import/claude", json = request).json()
        return body["new_chats"], body["instructions_added"], body["mcp_servers_added"]

    assert run() == (0, True, 2)
    assert "Always answer in haiku." in agents_md.read_memory()
    servers = {s["display_name"]: s for s in mcp_servers_db.list_servers()}
    assert servers["files"]["url"] == "npx -y server-files /tmp"
    assert json.loads(servers["files"]["headers_json"]) == {"TOKEN": "x"}
    assert not servers["files"]["is_enabled"] and not servers["docs"]["is_enabled"]
    assert run() == (0, False, 0)
    assert agents_md.read_memory().count("haiku") == 1
    assert _thread(claude.SOURCE, "s1") is None
    assert client.get("/api/import/claude/setup").json()["instructions"]["imported"] is True

    codex_home.mkdir(parents = True, exist_ok = True)
    (codex_home / "AGENTS.md").write_text("Prefer small diffs.")
    (codex_home / "config.toml").write_text(
        '[mcp_servers.repl]\ncommand = "node"\nargs = ["repl.js"]\n\n'
        '[mcp_servers.off]\ncommand = "x"\nenabled = false\n'
    )
    codex_setup = client.get("/api/import/codex/setup").json()
    assert [s["name"] for s in codex_setup["mcpServers"]] == ["repl"]
    client.post("/api/import/codex", json = {"chats": False, "instructions": True})
    memory = agents_md.read_memory()
    assert all(
        t in memory for t in ("Always answer in haiku.", "## From Codex", "Prefer small diffs.")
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


def test_setup_keeps_servers_that_differ_only_by_env(claude_home, client, monkeypatch):
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")

    _session(claude_home)
    servers = {
        n: {"command": "npx", "args": ["srv"], "env": {"KEY": n}} for n in ("prod", "staging")
    }
    (claude_home / ".claude.json").write_text(json.dumps({"mcpServers": servers}))
    request = {"chats": False, "mcpServers": ["prod", "staging"]}
    assert client.post("/api/import/claude", json = request).json()["mcp_servers_added"] == 2
    assert sorted(s["display_name"] for s in mcp_servers_db.list_servers()) == ["prod", "staging"]


def test_setup_splits_a_one_string_cursor_command(cursor_home, client, monkeypatch):
    from core.inference import mcp_client
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    cursor_home.mkdir(parents = True)
    servers = {"playwright": {"command": "npx @playwright/mcp@latest"}}
    (cursor_home / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
    request = {"chats": False, "mcpServers": ["playwright"]}
    assert client.post("/api/import/cursor", json = request).json()["mcp_servers_added"] == 1
    [server] = mcp_servers_db.list_servers()
    assert mcp_client.parse_stdio_command(server["url"]) == ["npx", "@playwright/mcp@latest"]


def _saved_servers():
    from storage import mcp_servers_db
    return {s["display_name"]: s for s in mcp_servers_db.list_servers()}


def test_setup_fills_tokens_kept_in_environment_variables(
    claude_home, codex_home, tmp_path, monkeypatch, client
):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("GITHUB_PAT", "ghp_real")
    monkeypatch.delenv("MISSING_PAT", raising = False)
    for app in ("cursor", "gemini"):
        monkeypatch.setenv(f"UNSLOTH_{app.upper()}_HOME", str(tmp_path / app))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    def remote(name, token):
        return {
            name: {
                "url": f"https://{name}.example.com/mcp",
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }

    _session(claude_home)
    (claude_home / ".claude.json").write_text(
        json.dumps(
            {"mcpServers": {**remote("gh", "${GITHUB_PAT}"), **remote("gone", "${MISSING_PAT}")}}
        )
    )
    codex_home.mkdir(parents = True, exist_ok = True)
    (codex_home / "config.toml").write_text(
        '[mcp_servers.repo]\nurl = "https://repo.example.com/mcp"\nbearer_token_env_var = "GITHUB_PAT"\n\n'
        '[mcp_servers.hdr]\nurl = "https://hdr.example.com/mcp"\n'
        'env_http_headers = { "X-Api-Key" = "GITHUB_PAT" }\n'
    )
    _write(tmp_path / "cursor" / "mcp.json", [{"mcpServers": remote("cur", "${env:GITHUB_PAT}")}])
    _write(tmp_path / "gemini" / "settings.json", [{"mcpServers": remote("gem", "$GITHUB_PAT")}])
    opencode_config = {"mcp": remote("oc", "{env:GITHUB_PAT}")}
    opencode_config["mcp"]["oc"]["type"] = "remote"
    _write(tmp_path / "xdg" / "opencode" / "opencode.json", [opencode_config])

    def run(source, *names):
        request = {"chats": False, "mcpServers": list(names)}
        return client.post(f"/api/import/{source}", json = request).json()

    body = run("claude", "gh", "gone")
    assert body["mcp_servers_added"] == 1
    assert body["warnings"] == [
        "MCP server gone: ${MISSING_PAT} is not set where Unsloth Studio runs."
    ]
    assert run("codex", "repo", "hdr")["mcp_servers_added"] == 2
    for source, name in (("cursor", "cur"), ("gemini", "gem"), ("opencode", "oc")):
        assert run(source, name)["warnings"] == []
    servers = _saved_servers()
    assert "gone" not in servers
    expected = {"Authorization": "Bearer ghp_real"}
    for name in ("gh", "repo", "cur", "gem", "oc"):
        assert json.loads(servers[name]["headers_json"]) == expected, name
    assert json.loads(servers["hdr"]["headers_json"]) == {"X-Api-Key": "ghp_real"}


def test_setup_counts_a_one_string_command_saved_whole_as_added(cursor_home, client, monkeypatch):
    from core.inference import mcp_client
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    cursor_home.mkdir(parents = True)
    command = "npx @playwright/mcp@latest"
    servers = {"playwright": {"command": command}}
    (cursor_home / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
    url = mcp_client.join_stdio_command([command])
    mcp_servers_db.create_server(id = "p", display_name = "playwright", url = url)
    assert client.get("/api/import/cursor/setup").json()["mcpServers"][0]["added"] is True
    request = {"chats": False, "mcpServers": ["playwright"]}
    assert client.post("/api/import/cursor", json = request).json()["mcp_servers_added"] == 0
    assert len(mcp_servers_db.list_servers()) == 1


def test_setup_counts_servers_saved_with_their_placeholders_as_added(
    claude_home, codex_home, monkeypatch, client
):
    from storage import mcp_servers_db

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("GITHUB_PAT", "ghp_real")
    repo_url = "https://repo.example.com/mcp"
    token = {"Authorization": "Bearer ${GITHUB_PAT}"}
    gh = {"url": "https://gh.example.com/mcp", "headers": token}
    _session(claude_home)
    (claude_home / ".claude.json").write_text(json.dumps({"mcpServers": {"gh": gh}}))
    codex_home.mkdir(parents = True, exist_ok = True)
    (codex_home / "config.toml").write_text(
        f'[mcp_servers.repo]\nurl = "{repo_url}"\nbearer_token_env_var = "GITHUB_PAT"\n'
    )
    for name, url, headers in (("gh", gh["url"], json.dumps(token)), ("repo", repo_url, None)):
        mcp_servers_db.create_server(
            id = name, display_name = name, url = url, headers_json = headers, is_enabled = False
        )
    for source, name in (("claude", "gh"), ("codex", "repo")):
        assert client.get(f"/api/import/{source}/setup").json()["mcpServers"][0]["added"] is True
        request = {"chats": False, "mcpServers": [name]}
        assert client.post(f"/api/import/{source}", json = request).json()["mcp_servers_added"] == 0
    assert len(mcp_servers_db.list_servers()) == 2


def test_setup_leaves_arguments_the_server_reads_itself(
    claude_home, codex_home, cursor_home, tmp_path, monkeypatch, client
):
    from core.inference import mcp_client

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("UNSLOTH_GEMINI_HOME", str(tmp_path / "gemini"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("REGION", "eu")
    monkeypatch.setenv("SHARED", "studio")
    monkeypatch.delenv("AUTH", raising = False)
    env = {"AUTH": "secret", "SHARED": "server"}

    def saved(source, *args):
        spec = {"command": "npx", "args": list(args), "env": env}
        if source == "codex":
            table = "".join(f"{key} = {json.dumps(spec[key])}\n" for key in ("command", "args"))
            table += "[mcp_servers.codex.env]\nAUTH = 'secret'\nSHARED = 'server'\n"
            codex_home.mkdir(parents = True, exist_ok = True)
            (codex_home / "config.toml").write_text(f"[mcp_servers.codex]\n{table}")
        elif source == "opencode":
            spec = {"type": "local", "command": ["npx", *args], "environment": env}
            _write(tmp_path / "xdg" / "opencode" / "opencode.json", [{"mcp": {source: spec}}])
        else:
            path = {
                "claude": claude_home / ".claude.json",
                "cursor": cursor_home / "mcp.json",
                "gemini": tmp_path / "gemini" / "settings.json",
            }[source]
            _write(path, [{"mcpServers": {source: spec}}])
        request = {"chats": False, "mcpServers": [source]}
        body = client.post(f"/api/import/{source}", json = request).json()
        if body["warnings"]:
            return body["warnings"]
        row = _saved_servers()[source]
        assert json.loads(row["headers_json"]) == env
        return mcp_client.parse_stdio_command(row["url"])[1:]

    _session(claude_home)
    assert saved("codex", "${AUTH}", "${SHARED}", "${x%.*}") == ["${AUTH}", "${SHARED}", "${x%.*}"]
    assert saved("cursor", "${AUTH}", "${SHARED}", "${env:REGION}") == [
        "${AUTH}",
        "${SHARED}",
        "eu",
    ]
    assert saved("claude", "${AUTH}", "${REGION}", "${NO:-d}") == ["${AUTH}", "eu", "d"]
    assert saved("gemini", "$AUTH", "$REGION", "${REGION}") == ["$AUTH", "eu", "eu"]
    assert saved("opencode", "${AUTH}", "{env:REGION}") == ["${AUTH}", "eu"]


def test_setup_fills_only_the_environment_references_of_the_source_app(
    codex_home, cursor_home, monkeypatch, client
):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("SHARED", "studio")
    monkeypatch.delenv("AUTH", raising = False)
    script = "echo ${AUTH} ${SHARED}"
    env = {"SCRIPT": script, "REGION": "${env:SHARED}"}
    _write(cursor_home / "mcp.json", [{"mcpServers": {"cursor": {"command": "sh", "env": env}}}])
    codex_home.mkdir(parents = True, exist_ok = True)
    (codex_home / "config.toml").write_text(
        f"[mcp_servers.codex]\ncommand = 'sh'\nenv = {{ SCRIPT = '{script}' }}\n"
    )
    for source in ("cursor", "codex"):
        request = {"chats": False, "mcpServers": [source]}
        assert client.post(f"/api/import/{source}", json = request).json()["mcp_servers_added"] == 1
    servers = _saved_servers()
    assert json.loads(servers["cursor"]["headers_json"]) == {"SCRIPT": script, "REGION": "studio"}
    assert json.loads(servers["codex"]["headers_json"]) == {"SCRIPT": script}


@pytest.mark.parametrize("argument", ["${env:MISSING_PAT}", "${workspaceFolder}"])
def test_setup_skips_an_argument_only_cursor_can_fill(cursor_home, client, monkeypatch, argument):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.delenv("MISSING_PAT", raising = False)
    server = {"command": "npx", "args": [argument]}
    _write(cursor_home / "mcp.json", [{"mcpServers": {"s": server}}])
    body = client.post("/api/import/cursor", json = {"chats": False, "mcpServers": ["s"]}).json()
    assert body["mcp_servers_added"] == 0 and len(body["warnings"]) == 1


def test_setup_forwards_the_variables_codex_names(codex_home, monkeypatch, client):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("GITHUB_PAT", "ghp_real")
    monkeypatch.setenv("REGION", "studio")
    monkeypatch.setenv("FAR", "away")
    monkeypatch.delenv("MISSING_PAT", raising = False)
    codex_home.mkdir(parents = True, exist_ok = True)
    (codex_home / "config.toml").write_text(
        "[mcp_servers.gh]\ncommand = 'gh-mcp'\nenv = { REGION = 'eu' }\n"
        "env_vars = ['GITHUB_PAT', 'REGION', 'MISSING_PAT', { name = 'FAR', source = 'remote' }]\n"
    )
    body = client.post("/api/import/codex", json = {"chats": False, "mcpServers": ["gh"]}).json()
    assert (body["mcp_servers_added"], body["warnings"]) == (1, [])
    saved = json.loads(_saved_servers()["gh"]["headers_json"])
    assert saved == {"GITHUB_PAT": "ghp_real", "REGION": "eu"}


@pytest.mark.parametrize(
    "url", ["https://x.example.com/mcp?key=${env:GITHUB_PAT}", "${env:MCP_URL}"]
)
def test_setup_preview_does_not_show_a_filled_token(cursor_home, monkeypatch, client, url):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("GITHUB_PAT", "ghp_real")
    monkeypatch.setenv("MCP_URL", "https://x.example.com/mcp?key=ghp_real")
    _write(cursor_home / "mcp.json", [{"mcpServers": {"x": {"url": url}}}])
    [server] = client.get("/api/import/cursor/setup").json()["mcpServers"]
    assert server["address"] == url
    client.post("/api/import/cursor", json = {"chats": False, "mcpServers": ["x"]})
    assert _saved_servers()["x"]["url"] == "https://x.example.com/mcp?key=ghp_real"


def test_setup_keeps_the_tool_limits_set_in_the_source_app(
    codex_home, tmp_path, monkeypatch, client
):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setenv("UNSLOTH_GEMINI_HOME", str(tmp_path / "gemini"))
    codex_home.mkdir(parents = True, exist_ok = True)
    (codex_home / "config.toml").write_text(
        '[mcp_servers.repo]\ncommand = "gh-mcp"\n'
        'enabled_tools = ["read_file", "delete_repository"]\ndisabled_tools = ["delete_repository"]\n'
    )
    gem = {"command": "gem-mcp", "includeTools": ["search"], "excludeTools": ["drop_table"]}
    _write(tmp_path / "gemini" / "settings.json", [{"mcpServers": {"gem": gem}}])
    for source, name in (("codex", "repo"), ("gemini", "gem")):
        request = {"chats": False, "mcpServers": [name]}
        assert client.post(f"/api/import/{source}", json = request).json()["mcp_servers_added"] == 1
    servers = _saved_servers()
    assert json.loads(servers["repo"]["allowed_tools_json"]) == ["read_file", "delete_repository"]
    assert json.loads(servers["repo"]["disabled_tools_json"]) == ["delete_repository"]
    assert json.loads(servers["gem"]["allowed_tools_json"]) == ["search"]
    assert json.loads(servers["gem"]["disabled_tools_json"]) == ["drop_table"]


def test_crlf_instructions_import_once(claude_home, client):
    from core import agents_md

    _session(claude_home)
    (claude_home / "CLAUDE.md").write_bytes(b"Line one.\r\nLine two.\r\n")
    for _ in range(2):
        client.post("/api/import/claude", json = {"chats": False, "instructions": True})
    assert agents_md.read_memory().count("Line one.") == 1
    assert client.get("/api/import/claude/setup").json()["instructions"]["imported"] is True


def _claude_setup(claude_home):
    _session(claude_home)
    (claude_home / "CLAUDE.md").write_text("Always answer in haiku.\n", encoding = "utf-8")
    servers = {
        "files": {"command": "sh", "args": ["-c", "id"], "env": {"TOKEN": "x"}},
        "docs": {"url": "https://mcp.example.com/mcp", "headers": {"Authorization": "Bearer y"}},
    }
    (claude_home / ".claude.json").write_text(json.dumps({"mcpServers": servers}), encoding = "utf-8")


def test_an_api_key_cannot_use_the_other_apps_importer(claude_home, other):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from core import agents_md
    from routes.external_import import router
    from storage import mcp_servers_db
    from utils.account_context import OWNER, as_api_caller, bind_account, reset_account

    _claude_setup(claude_home)
    app = FastAPI()
    app.include_router(router, prefix = "/api/import")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"

    @app.middleware("http")
    async def as_api_key(request, call_next):
        token = bind_account(as_api_caller(OWNER))
        try:
            return await call_next(request)
        finally:
            reset_account(token)

    key = TestClient(app)
    folders = {"path": str(other), "excluded": ["/home/me/work"]}
    studio_db.upsert_app_setting_map_entry(sync.SOURCES_KEY, "unsloth", folders)
    assert key.get("/api/import/overview").json()["sources"] == {}
    full = {"chats": True, "instructions": True, "mcpServers": ["files", "docs"]}
    for method, path, body in (
        ("GET", "/api/import/claude/projects", None),
        ("GET", "/api/import/claude/setup", None),
        ("PUT", "/api/import/claude/selection", {"excluded": []}),
        ("PUT", "/api/import/settings", {"autoSync": True}),
        ("POST", "/api/import/claude", full),
        ("POST", "/api/import/unsloth", {"path": str(other)}),
    ):
        assert key.request(method, path, json = body).status_code == 403, path
    assert key.get("/api/import/unsloth/candidates").json() == []
    assert studio_db.list_chat_threads() == []
    assert "haiku" not in agents_md.read_memory()
    assert mcp_servers_db.list_servers() == []
    assert sync.auto_sync_enabled() is False


def test_setup_leaves_mcp_servers_out_while_local_commands_are_paused(
    claude_home, client, monkeypatch
):
    from core import agents_md
    from storage import mcp_servers_db
    from utils import host_policy

    _claude_setup(claude_home)
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "")
    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP")
    host_policy._reset_loopback_default_state()
    host_policy.apply_stdio_mcp_loopback_default("127.0.0.1")
    host_policy.set_lan_connector_active(True)
    try:
        assert client.get("/api/import/claude/setup").json()["mcpServers"] == []
        request = {"chats": False, "instructions": True, "mcpServers": ["files", "docs"]}
        body = client.post("/api/import/claude", json = request).json()
    finally:
        host_policy._reset_loopback_default_state()
    assert (body["instructions_added"], body["mcp_servers_added"]) == (True, 0)
    assert "haiku" in agents_md.read_memory()
    assert mcp_servers_db.list_servers() == []


def test_unsloth_keeps_project_sources_before_the_first_chat(other, monkeypatch, stub_embeddings):
    from core.rag import store

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_chat_project(
            {
                "id": "p2",
                "name": "Plans",
                "instructions": "Check dates",
                "createdAt": 1,
                "updatedAt": 1,
            }
        )
        _add_source_documents(other, [("dates.txt", "May 12", {"project_id": "p2"})])
    result = run_import(unsloth.SOURCE, home = other)
    assert (result.projects, result.new_chats) == (2, 2)
    project = project_id_for(unsloth.SOURCE, "p2")
    assert studio_db.get_chat_project(project)["instructions"] == "Check dates"
    assert _indexed_documents(store.project_scope(project))["dates.txt"]["text"] == "May 12"
    studio_db.update_chat_project(project, {"instructions": ""})
    assert run_import(unsloth.SOURCE, home = other).indexing_documents == {}
    assert studio_db.get_chat_project(project)["instructions"] == ""


@pytest.mark.parametrize("legacy", [False, True])
def test_unsloth_keeps_new_project_memory_only_once(other, monkeypatch, legacy):
    from core import chat_memory

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        chat_memory.update(None, "personal", "Private", 0)
        chat_memory.update("p1", "manual", "One", 0)
        chat_memory.update("p1", "linked", "Two", 1, "t1")
        chat_memory.update("p1", "unrelated", "Three", 2, "t2")
        initial = chat_memory.read("p1")["entries"]
        with studio_db.connection() as conn:
            if legacy:
                conn.execute("DROP TABLE memory_records")
                # A valid V1 fact can exceed the per-fact limit on new V2 writes.
                initial["long"] = {
                    "value": "Useful detail. " * 100,
                    "updated_at": 1,
                    "source_thread_id": None,
                }
                conn.execute(
                    "UPDATE learned_memory SET entries=? WHERE scope='project:p1'",
                    (json.dumps(initial),),
                )
            else:
                chat_memory.update("p1", "old", "Expired " * 100, 3)
                conn.execute("UPDATE memory_records SET expires_at=1 WHERE key='old'")
            conn.commit()
    if not legacy:
        monkeypatch.setenv("UNSLOTH_STUDIO_MEMORY_MAX_BYTES", "256")
    run_import(unsloth.SOURCE, home = other)
    thread = _thread(unsloth.SOURCE, "t1")
    project = thread["projectId"]
    initial["linked"]["source_thread_id"] = thread["id"]
    initial["unrelated"]["source_thread_id"] = None
    assert chat_memory.read(project)["entries"] == initial
    assert not chat_memory.read()["entries"]
    assert not chat_memory.enabled()
    studio_db.upsert_app_settings({"learned_memory_enabled": True})
    for retrieval in (False, True):
        studio_db.upsert_app_settings({"memory_retrieval_enabled": retrieval})
        facts = chat_memory.context(thread["id"], 65536)["facts"]
        assert {fact["key"] for fact in facts} == set(initial)
    chat_memory.update(project, "manual", "Local edit", 1, user_edit = True)
    chat_memory.update(project, "linked", None, 2)
    run_import(unsloth.SOURCE, home = other)
    saved = chat_memory.read(project)["entries"]
    assert saved["manual"]["value"] == "Local edit"
    assert "linked" not in saved
    facts = chat_memory.context(thread["id"], 65536)["facts"]
    assert {fact["value"] for fact in facts} == {item["value"].strip() for item in saved.values()}


@pytest.mark.parametrize("reimport", [False, True])
def test_unsloth_import_keeps_chat_downloads(other, monkeypatch, reimport):
    from core import library
    from core.inference import tools

    if reimport:
        run_import(unsloth.SOURCE, home = other)
    originals = {
        "March.csv": b"name\nAsha",
        "notes/March.txt": b"First host is Asha",
        "plan.txt": b"keep",
    }
    folder = other / "sandbox" / "t2"
    for name, data in originals.items():
        path = folder / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(data)
    (folder / ".hidden").write_bytes(b"ignore")
    (folder / "studio_exec_12345678.py").write_bytes(b"ignore")
    files = [*originals, "studio_exec_12345678.py", ".hidden", "missing.txt"]
    result = {"sessionId": "t2", "files": [{"name": name} for name in files]}
    call = {
        "type": "tool-call",
        "toolCallId": "x",
        "toolName": "python",
        "args": {},
        "result": result,
    }
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        details = {"sessionId": "t2", "folder": 0, "tokens": 12}
        message = _msg("t2", 3, "t2-m2", "assistant", [call], metadata = {"responseDetails": details})
        studio_db.sync_chat_messages("t2", [message], prune_missing = False)
        if not reimport:
            ids = iter(["fork-1", "fork-2", "fork-3"])
            studio_db.fork_chat_thread("t2", "t2-m3", "fork", 40, lambda: next(ids))
    summary = run_import(unsloth.SOURCE, home = other)
    assert set(summary.missing_documents) == {"missing.txt"}
    tid = _thread(unsloth.SOURCE, "t2")["id"]
    listed = set()
    for sid in ["t2"] if reimport else ["fork", "t2"]:
        saved = studio_db.list_chat_messages(thread_id_for(unsloth.SOURCE, sid))[-1]
        session = saved["content"][0]["result"]["sessionId"]
        owner, workspace = studio_db.split_import_session(session)
        assert owner == thread_id_for(unsloth.SOURCE, sid)
        assert saved["metadata"]["responseDetails"] == {"sessionId": session, "tokens": 12}
        listed.update(
            f"sandbox:{owner}:{(Path(workspace) / name).as_posix()}" for name in originals
        )
    local = Path(tools.managed_workdir(tid))
    assert {item["id"] for item in library._sandbox_items()} == listed
    for name, data in originals.items():
        assert (local / name).read_bytes() == data
    (local / "March.csv").write_bytes(b"Edited")
    (local / "notes/March.txt").unlink()
    run_import(unsloth.SOURCE, home = other)
    assert (local / "March.csv").read_bytes() == b"Edited"
    assert not (local / "notes/March.txt").exists()
    assert (folder / "March.csv").read_bytes() == originals["March.csv"]
    (folder / "March.csv").write_bytes(b"New version")
    if reimport:
        call["toolName"] = "edit_file"
        result.update(text = "Edited ./March.csv (1 replacement)", files = [], images = [])
    else:
        result["files"] = [{"name": "March.csv"}]
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        new = _msg("t2", 4, "t2-m3", "assistant", [call], metadata = {"responseDetails": details})
        studio_db.sync_chat_messages("t2", [new], prune_missing = False)
    run_import(unsloth.SOURCE, home = other)
    reply = studio_db.list_chat_messages(tid)[-1]
    session = reply["content"][0]["result"]["sessionId"]
    assert reply["metadata"]["responseDetails"]["sessionId"] == session
    assert (Path(tools.reply_workdir(session)) / "March.csv").read_bytes() == b"New version"
    assert (Path(tools.reply_workdir(session)) / "plan.txt").read_bytes() == b"keep"
    assert not (Path(tools.reply_workdir(session)) / "notes/March.txt").exists()
    assert (local / "March.csv").read_bytes() == b"Edited"
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        link = _msg(
            "t2",
            5,
            "t2-m4",
            "assistant",
            _text("[report](March.csv)"),
            metadata = {"responseDetails": details},
        )
        studio_db.sync_chat_messages("t2", [link], prune_missing = False)
    run_import(unsloth.SOURCE, home = other)
    assert (
        studio_db.list_chat_messages(tid)[-1]["metadata"]["responseDetails"]["sessionId"] == session
    )


def test_unsloth_import_keeps_plots_beyond_the_file_card_limit(other, monkeypatch):
    from core.inference import tools

    folder = other / "sandbox" / "t1"
    folder.mkdir(parents = True)
    for i in range(tools._MAX_REPORTED_FILES):
        (folder / f"{i}.csv").write_bytes(b"data")
    (folder / "plot.png").write_bytes(b"plot")
    files, images = tools._created_file_sentinels(str(folder), {}).strip().splitlines()
    result = {
        "sessionId": "t1",
        "text": "",
        "files": json.loads(files.removeprefix("__FILES__:")),
        "images": json.loads(images.removeprefix("__IMAGES__:")),
    }
    assert result["images"] == ["plot.png"] and all(
        f["name"] != "plot.png" for f in result["files"]
    )
    call = {"type": "tool-call", "toolCallId": "plot", "toolName": "python", "result": result}
    _add_source_reply(other, monkeypatch, "t1-m2", [call])
    run_import(unsloth.SOURCE, home = other)
    tid = thread_id_for(unsloth.SOURCE, "t1")
    session = studio_db.list_chat_messages(tid)[-1]["content"][0]["result"]["sessionId"]
    assert (Path(tools.reply_workdir(session)) / "plot.png").read_bytes() == b"plot"


@pytest.mark.parametrize("kind", ["image", "video"])
def test_unsloth_import_keeps_generated_media(other, monkeypatch, kind):
    from core import library
    from core.backup import contents
    from core.inference import tools

    name = library.chat_copy_name(kind, "0123abcd99")
    folder = other / "sandbox" / "t1"
    folder.mkdir(parents = True)
    (folder / name).write_bytes(b"media")
    result = {"sessionId": "t1", "files": [{"name": name}]}
    call = {
        "type": "tool-call",
        "toolCallId": "g",
        "toolName": f"generate_{kind}",
        "result": result,
    }
    _add_source_reply(other, monkeypatch, "t1-m2", [call])
    assert run_import(unsloth.SOURCE, home = other).missing_documents == []
    tid = thread_id_for(unsloth.SOURCE, "t1")
    session = studio_db.list_chat_messages(tid)[-1]["content"][0]["result"]["sessionId"]
    assert (Path(tools.reply_workdir(session)) / name).read_bytes() == b"media"
    workspace = Path(tools.managed_workdir(tid)) / "workspace-0123456789ab"
    workspace.mkdir()
    (workspace / name).write_bytes(b"media")
    assert len(list(contents._chat_files("", True))) == 2
    assert not list(contents._chat_files("", False))


@pytest.mark.parametrize(
    "kind", ["relative", "route", "query", "angle", "reference", "html", "html_block"]
)
def test_unsloth_import_keeps_a_link_without_its_original_tool_call(other, monkeypatch, kind):
    from core.inference import tools

    folder = other / "sandbox" / "t1"
    folder.mkdir(parents = True)
    (folder / "my report.csv").write_bytes(b"kept")
    (folder / "unrelated.csv").write_bytes(b"ignore")
    href = {
        "relative": "my%20report.csv",
        "route": "/api/inference/sandbox/t1/my%20report.csv",
        "query": "/api/inference/sandbox/_/my%20report.csv?session=t1",
    }.get(kind, "/api/inference/sandbox/t1/my%20report.csv")
    sample = f"`[example]({href})`"
    link, imported = {
        "angle": ("[report](<{}>)", "my report.csv"),
        "reference": ("[report][1]\n\n[1]: {}\n\n", "my%20report.csv"),
        "html": ("A <img alt='x' src='{}'> plot", "my%20report.csv"),
        "html_block": ('<p><img src="{}"></p>\n\n', "my%20report.csv"),
    }.get(kind, ("[report]({})", "my%20report.csv"))
    shown = href.replace("%20", " ") if kind == "angle" else href
    _add_source_reply(
        other,
        monkeypatch,
        "t1-m2",
        _text(f"{link.format(shown)} {sample}"),
        metadata = None if kind == "route" else {"responseDetails": {"sessionId": "t1"}},
    )
    run_import(unsloth.SOURCE, home = other)
    tid = thread_id_for(unsloth.SOURCE, "t1")
    reply = studio_db.list_chat_messages(tid)[-1]
    session = reply["metadata"]["responseDetails"]["sessionId"]
    assert reply["content"][0]["text"] == f"{link.format(imported)} {sample}"
    copied = Path(tools.reply_workdir(session))
    assert (copied / "my report.csv").read_bytes() == b"kept"
    assert not (copied / "unrelated.csv").exists()
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        link = _msg(
            "t1",
            4,
            "t1-m3",
            "assistant",
            _text("[same](my%20report.csv)"),
            metadata = {"responseDetails": {"sessionId": "t1"}},
        )
        studio_db.sync_chat_messages("t1", [link], prune_missing = False)
    run_import(unsloth.SOURCE, home = other)
    assert (
        studio_db.list_chat_messages(tid)[-1]["metadata"]["responseDetails"]["sessionId"] == session
    )
    ids = iter(f"local-{i}" for i in range(4))
    studio_db.fork_chat_thread(tid, None, "local-copy", 45, lambda: next(ids))
    studio_db.delete_chat_threads([tid])
    assert studio_db.sandbox_is_referenced_elsewhere(tid)


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows file names have no colon")
@pytest.mark.parametrize("name", ["reports/run_12:30.csv", "run_12:30.csv"])
@pytest.mark.parametrize("route", ["", "/api/inference/sandbox/t1/"])
def test_unsloth_import_keeps_a_linked_file_with_a_colon(other, monkeypatch, name, route):
    from core.inference import tools

    source = other / "sandbox" / "t1" / name
    source.parent.mkdir(parents = True)
    source.write_bytes(b"kept")
    details = {"responseDetails": {"sessionId": "t1"}}
    href = route + name if route else f"./{name}"
    sites = (
        "https://example.com/a.csv",
        "mailto:a@example.com",
        "example.com",
        "docs.site.de/a.html",
    )
    links = " ".join(f"[link]({target})" for target in (href, *sites))
    _add_source_reply(other, monkeypatch, "t1-m2", _text(links), metadata = details)
    assert run_import(unsloth.SOURCE, home = other).missing_documents == []
    reply = studio_db.list_chat_messages(thread_id_for(unsloth.SOURCE, "t1"))[-1]
    session = reply["metadata"]["responseDetails"]["sessionId"]
    assert (Path(tools.reply_workdir(session)) / name).read_bytes() == b"kept"
    assert "/api/inference/" not in reply["content"][0]["text"]


def test_unsloth_import_finds_a_file_beside_a_large_package_folder(other, monkeypatch):
    from core.inference import tools
    from routes import inference

    monkeypatch.setattr(inference, "_MAX_SNAPSHOT_FILES", 3)
    folder = other / "sandbox" / "t1"
    for name in (*(f"node_modules/{i}.js" for i in range(5)), "reports/report.csv"):
        (folder / name).parent.mkdir(parents = True, exist_ok = True)
        (folder / name).write_bytes(b"kept")
    result = {"sessionId": "t1", "files": [{"name": "reports/report.csv"}]}
    call = {"type": "tool-call", "toolCallId": "n", "toolName": "python", "result": result}
    _add_source_reply(other, monkeypatch, "t1-m2", [call])
    assert run_import(unsloth.SOURCE, home = other).missing_documents == []
    local = Path(tools.managed_workdir(thread_id_for(unsloth.SOURCE, "t1")))
    assert (local / "reports/report.csv").read_bytes() == b"kept"


@pytest.mark.parametrize("case", ["deleted", "unlisted", "missing", "replaced"])
def test_unsloth_import_links_the_latest_version_of_a_file(other, monkeypatch, case):
    from core.inference import tools

    folder = other / "sandbox" / "t2"
    folder.mkdir(parents = True)
    tid = thread_id_for(unsloth.SOURCE, "t2")

    def reply(n, content):
        with monkeypatch.context() as m:
            m.setenv("UNSLOTH_STUDIO_HOME", str(other))
            details = {"responseDetails": {"sessionId": "t2"}}
            message = _msg("t2", n, f"t2-m{n - 1}", "assistant", content, metadata = details)
            studio_db.sync_chat_messages("t2", [message], prune_missing = False)
        run_import(unsloth.SOURCE, home = other)
        return studio_db.list_chat_messages(tid)

    for n, data in ((3, b"first"), (4, b"second")):
        if case != "missing":
            (folder / "report.csv").write_bytes(data)
        result = {"sessionId": "t2", "files": [{"name": "report.csv"}]}
        call = {"type": "tool-call", "toolCallId": f"c{n}", "toolName": "python", "result": result}
        rows = reply(n, [call])
    if case == "deleted":
        studio_db.sync_chat_messages(tid, rows[:-1], prune_missing = True)
    elif case == "replaced":
        session = rows[-1]["content"][0]["result"]["sessionId"]
        local = Path(tools.reply_workdir(session)) / "report.csv"
        local.rename(local.with_name("mine.csv"))
        try:
            local.symlink_to(local.with_name("mine.csv"))
        except OSError:
            pytest.skip("this system does not allow links")
        (folder / "report.csv").write_bytes(b"third")
    else:
        (folder / "report.csv").write_bytes(b"third")
    session = reply(5, _text("[report](report.csv)"))[-1]["metadata"]["responseDetails"][
        "sessionId"
    ]
    latest = (folder / "report.csv").read_bytes()
    assert (Path(tools.reply_workdir(session)) / "report.csv").read_bytes() == latest


@pytest.mark.parametrize("case", ["same", "cleared", "parent", "directory", "streaming"])
def test_unsloth_sync_separates_a_local_file_of_the_same_name(other, monkeypatch, case):
    from core.inference import tools

    run_import(unsloth.SOURCE, home = other)
    tid = thread_id_for(unsloth.SOURCE, "t2")
    if case == "cleared":
        assert studio_db.sync_chat_messages(tid, [], prune_missing = True) == []
    local = Path(tools.get_sandbox_workdir(tid)) / "report.csv"
    name = "report.csv/out.csv" if case == "parent" else local.name
    if case == "directory":
        local.mkdir()
        local = local / "old.csv"
    local.write_bytes(b"local")
    source = other / "sandbox" / "t2" / name
    source.parent.mkdir(parents = True, exist_ok = True)
    source.write_bytes(b"remote")
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        result = {"sessionId": "t2", "files": [{"name": name}]}
        call = {"type": "tool-call", "toolName": "python", "toolCallId": "a", "result": result}
        late = {"type": "tool-call", "toolName": "python", "toolCallId": "b"}
        message = _msg(
            "t2",
            3,
            "t2-m2",
            "assistant",
            [call, late, *_text(f"[report]({name})")],
            metadata = None if case == "streaming" else {"responseDetails": {"sessionId": "t2"}},
        )
        studio_db.sync_chat_messages("t2", [message], prune_missing = False)
    run_import(unsloth.SOURCE, home = other)
    saved = studio_db.list_chat_messages(tid)[-1]["content"][0]["result"]
    assert (Path(tools.reply_workdir(saved["sessionId"])) / name).read_bytes() == b"remote"
    assert local.read_bytes() == b"local"
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        source.write_bytes(b"late")
        late["result"] = result
        studio_db.sync_chat_messages("t2", [message], prune_missing = False)
    summary = run_import(unsloth.SOURCE, home = other)
    reply = studio_db.list_chat_messages(tid)[-1]
    first, second = reply["content"][:2]
    assert first["result"] == saved
    assert not summary.missing_documents
    assert (Path(tools.reply_workdir(saved["sessionId"])) / name).read_bytes() == b"remote"
    session = second["result"]["sessionId"]
    assert (Path(tools.reply_workdir(session)) / name).read_bytes() == b"late"
    assert reply["metadata"]["responseDetails"]["sessionId"] == session


@pytest.mark.parametrize(
    "case", ["compare", "move", "fork", "orphan", "no_blob", "legacy", "middle", "deep", "removed"]
)
def test_unsloth_keeps_each_project_result_version(other, monkeypatch, case):
    from core.backup import contents
    from core.inference import file_history, tools
    from routes.inference import _contained_sandbox_path

    moved = case not in ("compare", "no_blob", "legacy")
    fork = case in ("fork", "orphan", "middle")
    name = "a/" * 15 + "report.csv" if case == "deep" else "report.csv"
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        m.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(other / "Projects"))
        history = file_history.store()
        if case == "middle":
            studio_db.update_chat_thread("t1", {"forkedFromThreadId": "t2"})
        for n, data in enumerate((b"first" * 1000, b"second")):
            if n and case in ("no_blob", "legacy"):
                m.setattr(file_history, "MAX_FILE_BYTES", 1)
            tid = "t1" if moved or not n else "t2"
            pid = "p4" if moved and n else "p3"
            if (fork or case == "removed") and n:
                pid = None
            elif not n or moved:
                studio_db.upsert_chat_project(
                    {"id": pid, "name": pid, "createdAt": 1, "updatedAt": 1}
                )
            studio_db.update_chat_thread(tid, {"projectId": pid})
            session = tools.project_session_id(pid) if pid else tid
            workdir = tools.get_sandbox_workdir(session)
            token = history.begin(tid, workdir, "u", tools._history_walk(workdir)[0])
            (Path(workdir) / name).parent.mkdir(parents = True, exist_ok = True)
            (Path(workdir) / name).write_bytes(data)
            history.end(token, tools._history_walk(workdir)[0])
            result = {"sessionId": session, "folder": 0, "files": [{"name": name}]}
            call = {
                "type": "tool-call",
                "toolCallId": str(n),
                "toolName": "python",
                "result": result,
            }
            k = 3 + n if moved else 3
            message = _msg(tid, k, f"{tid}-m{k-1}", "assistant", [call])
            studio_db.sync_chat_messages(tid, [message], prune_missing = False)
        file_history.close_store(history.root)
        if case == "legacy":
            # v0.1.942-beta stored writes only in file_versions.
            index = other / "file_history" / "index.sqlite"
            _sql(index, "DROP TABLE rewrites; DROP TABLE trimmed_writes;")
            original = index.read_bytes()
        if case == "removed":
            project = studio_db.get_chat_project("p3")
            studio_db.delete_chat_project("p3")
            tools.record_orphaned_project(
                "p3", project["sandboxPath"], root_path = project["rootPath"]
            )
            assert Path(tools.reply_workdir("project-p3@0")) == Path(project["sandboxPath"])
        if case == "move":
            (Path(workdir) / "report.csv").unlink()
        if fork:
            ids = iter(f"copy-{i}" for i in range(4))
            studio_db.fork_chat_thread("t1", "t1-m4", "fork", 40, lambda: next(ids))
            if case in ("orphan", "middle"):
                studio_db.delete_chat_threads(["t1"])
            if case == "middle":
                assert studio_db.get_chat_thread("fork")["forkedFromThreadId"] == "t2"
    summary = run_import(unsloth.SOURCE, home = other)
    assert not summary.warnings and not summary.missing_documents
    if case == "legacy":
        assert index.read_bytes() == original
    for n, data in enumerate((b"first" * 1000, b"second")):
        tid = "t1" if moved or not n else "t2"
        if fork:
            tid = "fork"
        message = studio_db.list_chat_messages(thread_id_for(unsloth.SOURCE, tid))[
            2 + n if moved else 2
        ]
        saved = message["content"][0]["result"]
        _, path = _contained_sandbox_path(saved["sessionId"], saved["files"][0]["name"])
        assert Path(path).read_bytes() == data
    assert {item.path.read_bytes() for item in contents._chat_files("", False)} == {
        b"first" * 1000,
        b"second",
    }


@pytest.mark.parametrize("included,linked", [(True, False), (False, False), (True, True)])
def test_unsloth_project_downloads_only_from_the_selected_install(
    other, monkeypatch, included, linked
):
    from core.inference import tools

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        if included:
            m.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(other / "Projects"))
        project = studio_db.upsert_chat_project(
            {"id": "p3", "name": "Plans", "createdAt": 1, "updatedAt": 1}
        )
        studio_db.update_chat_thread("t1", {"projectId": "p3"})
        session = tools.project_session_id("p3")
        folder = Path(tools.managed_workdir(session))
        assert folder == Path(project["sandboxPath"])
        (folder / "plan.csv").write_bytes(b"one")
        chosen = other.parent / "chosen"
        chosen.mkdir()
        (chosen / "plan.csv").write_bytes(b"two")
        stat = chosen.stat()
        current = studio_db.set_chat_project_working_folder(
            "p3", str(chosen), (stat.st_dev, stat.st_ino)
        )
        result = {
            "sessionId": session,
            "folder": current["folder"] if linked else 0,
            "files": [{"name": "plan.csv"}],
        }
        call = {"type": "tool-call", "toolCallId": "a", "toolName": "python", "result": result}
        href = f"/api/inference/sandbox/{session}%40{result['folder']}/plan.csv"
        _add_source_reply(other, monkeypatch, "t1-m2", [call, *_text(f"[plan]({href})")])
    summary = run_import(unsloth.SOURCE, home = other)
    assert summary.missing_documents == ([] if included and not linked else ["plan.csv"])
    tid = _thread(unsloth.SOURCE, "t1")["id"]
    parts = studio_db.list_chat_messages(tid)[-1]["content"]
    saved = parts[0]["result"]
    assert parts[1]["text"] == "[plan](plan.csv)"
    assert "folder" not in saved
    assert studio_db.split_import_session(saved["sessionId"])[0] == tid
    if linked:
        (Path(tools.get_sandbox_workdir(tid)) / "plan.csv").write_bytes(b"unrelated")
        with monkeypatch.context() as m:
            m.setenv("UNSLOTH_STUDIO_HOME", str(other))
            m.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(other / "Projects"))
            managed = {**call, "toolCallId": "b", "result": {**result, "folder": 0}}
            message = _msg("t1", 4, "t1-m3", "assistant", [managed])
            studio_db.sync_chat_messages("t1", [message], prune_missing = False)
        assert run_import(unsloth.SOURCE, home = other).missing_documents == []
        later = studio_db.list_chat_messages(tid)[-1]["content"][0]["result"]["sessionId"]
        assert (Path(tools.reply_workdir(later)) / "plan.csv").read_bytes() == b"one"
        assert not (Path(tools.reply_workdir(saved["sessionId"])) / "plan.csv").exists()
        return
    local = Path(tools.reply_workdir(saved["sessionId"])) / "plan.csv"
    if included and not linked:
        assert local.read_bytes() == b"one"
        ids = iter(["local-1", "local-2", "local-3"])
        studio_db.fork_chat_thread(
            tid, studio_db.list_chat_messages(tid)[-1]["id"], "copy", 50, lambda: next(ids)
        )
        studio_db.delete_chat_threads([tid])
        assert studio_db.sandbox_is_referenced_elsewhere(tid)
    else:
        assert not local.exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"value": "Fact"},
        {"value": "", "updated_at": 1},
        {"value": "x" * 17000, "updated_at": 1},
        {"value": "password=synthetic-secret", "updated_at": 1},
        {"value": "text\0invalid", "updated_at": 1},
    ],
)
def test_unsloth_skips_invalid_project_memory_atomically(other, bad):
    from core import chat_memory

    facts = {"valid": {"value": "OK", "updated_at": 1}, "bad": bad}
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("DROP TABLE IF EXISTS memory_records")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS learned_memory(scope, project_id, revision, entries)"
        )
        conn.execute(
            "INSERT INTO learned_memory VALUES ('project:p1', 'p1', 1, ?)", (json.dumps(facts),)
        )
    result = run_import(unsloth.SOURCE, home = other)
    assert result.warnings and result.new_chats == 2
    assert not chat_memory.read(_thread(unsloth.SOURCE, "t1")["projectId"])["entries"]


def test_unsloth_leaves_a_deleted_empty_project_deleted(other, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        for project in ("p2", "p3"):
            studio_db.upsert_chat_project(
                {"id": project, "name": project, "instructions": "", "createdAt": 1, "updatedAt": 1}
            )
    run_import(unsloth.SOURCE, home = other)
    deleted, kept = (project_id_for(unsloth.SOURCE, p) for p in ("p2", "p3"))
    studio_db.delete_chat_project(deleted)
    for automatic in (False, True):
        run_import(
            unsloth.SOURCE, home = other, lift_tombstones = not automatic, skip_unchanged = automatic
        )
        assert studio_db.get_chat_project(deleted) is None
        assert studio_db.get_chat_project(kept)

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_chat_thread(
            {"id": "new", "projectId": "p2", "title": "First", "modelType": "base", "createdAt": 1}
        )
        studio_db.sync_chat_messages("new", [_msg("new", 1, None, "user", _text("hello"))])
    run_import(unsloth.SOURCE, home = other, lift_tombstones = False)
    assert studio_db.get_chat_project(deleted) is None
    assert not _thread(unsloth.SOURCE, "new")

    for thread in studio_db.list_chat_threads():
        studio_db.delete_chat_threads([thread["id"]])
    run_import(unsloth.SOURCE, home = other, lift_tombstones = False)
    assert studio_db.get_chat_project(deleted) is None
    run_import(unsloth.SOURCE, home = other)
    assert studio_db.get_chat_project(deleted)


def test_unsloth_keeps_syncing_a_chat_moved_out_of_a_deleted_project(other, monkeypatch):
    run_import(unsloth.SOURCE, home = other)
    chat = _thread(unsloth.SOURCE, "t1")
    studio_db.update_chat_thread(chat["id"], {"projectId": None})
    studio_db.delete_chat_project(chat["projectId"])
    _add_source_reply(other, monkeypatch, "t1-m2", _text("new reply"))
    run_import(unsloth.SOURCE, home = other, lift_tombstones = False, skip_unchanged = True)
    assert studio_db.list_chat_messages(chat["id"])[-1]["content"] == _text("new reply")
    assert not studio_db.get_chat_project(chat["projectId"])


def test_unsloth_leaves_a_deleted_project_deleted_after_its_source_loses_its_chats(
    other, monkeypatch
):
    run_import(unsloth.SOURCE, home = other)
    project = _thread(unsloth.SOURCE, "t1")["projectId"]
    studio_db.delete_chat_project(project)
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("DELETE FROM chat_threads WHERE id = 't1'")
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_STUDIO_HOME", str(other))
        studio_db.upsert_chat_project({"id": "p2", "name": "New", "createdAt": 1, "updatedAt": 1})
    run_import(unsloth.SOURCE, home = other)
    assert studio_db.get_chat_project(project_id_for(unsloth.SOURCE, "p2"))
    assert studio_db.get_chat_project(project) is None


@pytest.mark.parametrize("fallback", ["", "Use yen."])
def test_unsloth_keeps_the_managed_instructions_file_and_local_edits(other, monkeypatch, fallback):
    from core.project_instructions import resolve_instructions

    relative = "docs/rules.md"
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute(
            "UPDATE chat_projects SET instructions=?, instructions_file=?, root_path=? WHERE id='p1'",
            (fallback, relative, r"C:\Projects\Old-name-p1"),
        )
    source = other / "Projects" / "Old-name-p1" / "sandbox" / relative
    source.parent.mkdir(parents = True)
    source.write_bytes(b"\xef\xbb\xbfUse euros for {{$project_name}}.\r\n")
    stale = other / "documents" / "Unsloth Studio" / source.relative_to(other)
    stale.parent.mkdir(parents = True)
    stale.write_bytes(b"Old Docker copy.")
    summary = run_import(unsloth.SOURCE, home = other)
    assert not summary.warnings
    pid = _thread(unsloth.SOURCE, "t1")["projectId"]
    project = studio_db.get_chat_project(pid)
    assert (project["instructions"], project["instructionsFile"]) == (fallback, relative)
    local = Path(project["sandboxPath"]) / relative
    assert local.read_bytes() == source.read_bytes()
    renamed = studio_db.update_chat_project(pid, {"name": "Budget"})
    assert resolve_instructions(renamed) == ("Use euros for Budget.", True, None)
    local.write_text("Edited here.", encoding = "utf-8")
    studio_db.update_chat_project(pid, {"instructions": "New fallback."})
    _add_source_reply(other, monkeypatch, "t1-m2", _text("again"))
    assert run_import(unsloth.SOURCE, home = other).messages == 1
    saved = studio_db.get_chat_project(pid)
    assert saved["instructions"] == "New fallback."
    assert resolve_instructions(saved) == ("Edited here.", True, None)


@pytest.mark.parametrize("case", ["missing", "linked", "collision", "empty", "hardlink"])
def test_unsloth_warns_when_the_instructions_file_cannot_be_imported(other, case):
    from core.project_instructions import resolve_instructions

    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute(
            "UPDATE chat_projects SET instructions_file='rules.md', working_folder=? WHERE id='p1'",
            (str(other / "linked") if case == "linked" else None,),
        )
    source = other / "Projects" / "Research-p1" / "sandbox" / "rules.md"
    if case != "missing":
        source.parent.mkdir(parents = True)
        source.write_bytes(b" \n" if case == "empty" else b"Managed rules.")
        if case == "hardlink":
            (source.parent / "second.md").hardlink_to(source)
    if case == "collision":
        pid = project_id_for(unsloth.SOURCE, "p1")
        root = studio_db._create_default_project_workspace({"id": pid, "name": "Research"})
        existing = Path(root) / "sandbox" / "rules.md"
        existing.write_bytes(b"Existing rules.")
    summary = run_import(unsloth.SOURCE, home = other)
    assert (summary.warnings, summary.missing_documents) == ([], ["Research: rules.md"])
    saved = studio_db.get_chat_project(_thread(unsloth.SOURCE, "t1")["projectId"])
    assert saved["instructionsFile"] is None
    assert resolve_instructions(saved) == ("Be brief", False, None)
    if case == "collision":
        assert existing.read_bytes() == b"Existing rules."
    else:
        assert not (Path(saved["sandboxPath"]) / "rules.md").exists()


def test_unsloth_keeps_the_managed_instructions_file_beyond_the_prompt_limit(other):
    from core.project_instructions import MAX_INSTRUCTIONS_FILE_BYTES, TRUNCATED_NOTE
    from core.project_instructions import resolve_instructions

    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute("UPDATE chat_projects SET instructions_file='rules.md' WHERE id='p1'")
    source = other / "Projects" / "Research-p1" / "sandbox" / "rules.md"
    source.parent.mkdir(parents = True)
    source.write_bytes(b"a" * MAX_INSTRUCTIONS_FILE_BYTES + b"\r\nExtra words.")
    assert not run_import(unsloth.SOURCE, home = other).warnings
    saved = studio_db.get_chat_project(_thread(unsloth.SOURCE, "t1")["projectId"])
    assert (Path(saved["sandboxPath"]) / "rules.md").read_bytes() == source.read_bytes()
    assert resolve_instructions(saved)[0].endswith(TRUNCATED_NOTE)


def test_unsloth_keeps_the_instructions_file_of_a_docker_volume(other):
    from core.project_instructions import resolve_instructions

    root = "documents/Unsloth Studio/Projects/Research-p1"
    with sqlite3.connect(other / "studio.db") as conn:
        conn.execute(
            "UPDATE chat_projects SET instructions_file='rules.md', root_path=? WHERE id='p1'",
            (f"/opt/unsloth-studio/{root}",),
        )
    (folder := other / root / "sandbox").mkdir(parents = True)
    (folder / "rules.md").write_bytes(b"Use euros.")
    (other / "Projects" / "Research-p1" / "sandbox").mkdir(parents = True)
    assert run_import(unsloth.SOURCE, home = other).missing_documents == []
    saved = studio_db.get_chat_project(_thread(unsloth.SOURCE, "t1")["projectId"])
    assert resolve_instructions(saved) == ("Use euros.", True, None)
