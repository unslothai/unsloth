# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Detection on every OS and across WSL, from fixtures."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

import core.external_import as external_import
import storage.studio_db as studio_db
from core.external_import import (
    claude,
    codex,
    homes,
    llamacpp,
    lmstudio,
    project_root,
    run_import,
    sources,
    strata,
    sync,
    t3code,
)
from core.external_import.homes import Machine

from .test_external_import import c_user, _rollout, _write
from .test_external_import import client  # noqa: F401
from .test_external_import_other_apps import _chat, _home, _json, _pick, _say, _texts
from .test_external_import_sources import isolated_project_workspaces  # noqa: F401


@pytest.fixture(autouse = True)
def one_computer(monkeypatch):
    monkeypatch.setattr(external_import, "elsewhere", lambda: [])


_FOLDERS = {
    "claude": [".claude"],
    "codex": [".codex"],
    "cursor": [".cursor"],
    "dsh": [".dsh"],
    "gemini": [".gemini"],
    "hermes": ["AppData/Local/hermes", ".hermes", ".hermes"],
    "lmstudio": [".lmstudio"],
    "ollama": ["AppData/Local/Ollama", "Library/Application Support/Ollama", ".ollama"],
    "opencode": [".local/share/opencode"],
    "pi": [".pi/agent"],
    "strata": [".strata"],
    "t3code": [".t3"],
    "unsloth": [".unsloth/studio"],
}


def test_every_app_is_looked_for_where_each_os_keeps_it(tmp_path):
    for index, system in enumerate(("windows", "macos", "linux")):
        machine = Machine(system, tmp_path)
        found = {key: source._home_on(machine) for key, source in sources().items()}
        assert found == {k: tmp_path / (v * 3)[index] for k, v in _FOLDERS.items()}


def test_lmstudio_follows_the_folder_the_user_moved_chats_to(tmp_path):
    (tmp_path / ".lmstudio-home-pointer").write_text(f"{tmp_path / 'LM'}\n", "utf-8-sig")
    assert lmstudio.SOURCE._home_on(Machine("linux", tmp_path)) == tmp_path / "LM"


@pytest.mark.skipif(sys.platform == "win32", reason = "WSL is Linux")
def test_studio_in_wsl_finds_the_apps_on_the_windows_side(monkeypatch, tmp_path):
    windows_home = tmp_path / "mnt/c/Users/Me Too"
    monkeypatch.setenv("PATH", f"/usr/bin:{windows_home}/AppData/Local/Microsoft/WindowsApps")
    [machine] = homes._windows_from_wsl()
    assert (machine.os, machine.home) == ("windows", windows_home)
    assert machine.path(r"D:\AI\chats") == tmp_path / "mnt/d/AI/chats"

    linux_home = tmp_path / "home/me"
    monkeypatch.setattr(external_import, "here", lambda: Machine("linux", linux_home))
    monkeypatch.setattr(external_import, "elsewhere", lambda: [machine])
    for name in claude.SOURCE.home_env:
        monkeypatch.delenv(name, raising = False)
    for home, sid in ((linux_home, "s1"), (windows_home, "s2")):
        _write(home / ".claude/projects/app" / f"{sid}.jsonl", [c_user("u1", sid, cwd = "/app")])
    run_import(claude.SOURCE)
    assert [_texts(_chat(claude.SOURCE, sid)[1]) for sid in ("s1", "s2")] == [["s1"], ["s2"]]


def test_studio_on_windows_finds_running_wsl_distros(monkeypatch, tmp_path):
    from core.inference import wsl_host

    for folder in ("Ubuntu/home/me", "Debian/home/other"):
        (tmp_path / folder).mkdir(parents = True)
    listed = "Ubuntu\r\ndocker-desktop\r\nUnsloth-Engines-0a1b\r\n"
    monkeypatch.setattr(wsl_host, "run", lambda args, **kwargs: (0, listed))
    monkeypatch.setattr(homes, "_has_distros", lambda: True)
    found = homes._wsl_from_windows(str(tmp_path))
    assert [m.home for m in found] == [tmp_path / "Ubuntu/home/me", tmp_path / "Ubuntu/root"]


def test_one_windows_folder_is_one_project_however_it_was_spelled(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "CODEX_HOME")
    spellings = (r"C:\Users\me\app", r"c:\Users\me\app", "c:/Users/me/app/", r"\\?\C:\Users\me\app")
    for index, cwd in enumerate(spellings):
        _rollout(home, cwd = cwd, sid = f"t{index}")
    assert [p.slug for p in codex.list_projects(home)] == [spellings[0]]
    studio_db.upsert_app_settings({sync.SOURCES_KEY: {"codex": {"excluded": [spellings[1]]}}})
    assert sync.import_source("codex").chats == 0


def test_a_chat_naming_a_server_never_contacts_it(monkeypatch):
    monkeypatch.setattr(external_import, "is_network_share", lambda path: True)
    monkeypatch.setattr(Path, "is_file", lambda self: pytest.fail("looked inside a network share"))
    assert project_root(r"\\files\team\app") == r"\\files\team\app"


def test_counts_leave_out_subagents_and_name_unreadable_chats(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_CLAUDE_HOME")
    for sid in ("s1", "agent-1a2b"):
        _write(home / "projects/app" / f"{sid}.jsonl", [c_user("u1", "Hi")])
    codex_home = _home(monkeypatch, tmp_path, "CODEX_HOME")
    _rollout(codex_home, sid = "t1")
    _rollout(codex_home, sid = "t2", source = {"subagent": {"thread_spawn": {}}})
    assert claude.SOURCE.session_count() == codex.SOURCE.session_count() == 1

    ollama_home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    ollama_home.mkdir()
    (ollama_home / "db.sqlite").write_bytes(b"not a database" * 100)
    assert client.get("/api/import/ollama/status").json()["unreadable"] is True


def test_lmstudio_folders_become_projects(monkeypatch, tmp_path):
    lm = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    _json(lm / "conversations/Work/2.conversation.json", {"messages": [_pick(_say("user", "Hi"))]})
    run_import(lmstudio.SOURCE)
    project = studio_db.get_chat_project(_chat(lmstudio.SOURCE, "2")[0]["projectId"])
    assert project["name"] == "LM Studio · Work"


def _strata_chat(home, sid, messages, **session):
    at = "2026-08-01T10:00:0{}.000Z"
    messages = [
        {"id": mid, "role": role, "content": text, "at": at.format(second), **extra}
        for mid, role, text, second, extra in messages
    ]
    session = {
        "id": sid,
        "title": "Trip",
        "createdAt": at.format(0),
        "messages": messages,
        **session,
    }
    _json(home / "data/chats" / f"{sid}.json", {"v": 1, "rev": 1, "session": session})


def test_strata_chats_keep_thinking_tools_pictures_and_folders(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "STRATA_HOME")
    ls = {"id": "c1", "name": "bash", "args": {"command": "ls"}, "state": "done", "result": "a.py"}
    messages = [
        ("m1", "user", "List files", 1, {"photos": [{"id": "x", "name": "desk.png"}]}),
        ("m2", "assistant", "One file.", 1, {"reasoning": "Run ls", "tools": [ls]}),
        ("m3", "assistant", "Loop stopped", 2, {"local": True}),
        ("m4", "assistant", "Half an ans", 3, {"streaming": True}),
    ]
    _strata_chat(home, "s_a.b", messages, archived = True)
    _strata_chat(home, "s_demo", messages, showcase = True)
    _json(home / "data/chat-folders.json", {"s_a.b": r"d:\code\site"})
    assert client.post("/api/import/strata").json()["new_chats"] == 1
    chat, rows = _chat(strata.SOURCE, "s_a.b")
    assert (chat["title"], chat["archived"]) == ("Trip", True)
    assert _texts(rows) == ["List files", "desk.png", "Run ls", "a.py", "One file."]
    assert rows[1]["createdAt"] > rows[0]["createdAt"]
    assert studio_db.get_chat_project(chat["projectId"])["name"] == r"Strata · D:\code\site"


def test_a_strata_chat_edited_there_brings_the_new_turns(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "STRATA_HOME")
    first = [("m1", "user", "Hi", 1, {}), ("m2", "assistant", "Hello", 2, {})]
    _strata_chat(
        home, "s1", [*first, ("m3", "user", "Old", 3, {}), ("m4", "assistant", "Yo", 4, {})]
    )
    run_import(strata.SOURCE)
    _strata_chat(home, "s1", [*first, ("m5", "user", "New", 5, {})])
    assert [run_import(strata.SOURCE).messages for _ in range(2)] == [1, 0]
    rows = {_texts([m])[0]: m for m in _chat(strata.SOURCE, "s1")[1]}
    assert rows["New"]["parentId"] == rows["Old"]["parentId"] == rows["Hello"]["id"]


@pytest.mark.parametrize(
    ("system", "trace"),
    [
        ("windows", "AppData/Roaming/llama"),
        ("windows", "AppData/Local/Microsoft/WinGet/Links/llama-server.exe"),
        ("macos", "Library/Caches/llama.cpp"),
        ("linux", ".cache/llama.cpp"),
    ],
)
def test_llama_cpp_is_offered_only_to_people_who_have_it(monkeypatch, tmp_path, system, trace):
    monkeypatch.setattr(homes, "here", lambda: Machine(system, tmp_path))
    monkeypatch.setattr(homes, "elsewhere", lambda: [])
    if system != "windows":
        monkeypatch.setattr(llamacpp, "_programs", lambda machine: [])
    ours = tmp_path / ".unsloth/llama.cpp/llama-server"
    _json(ours, {})
    monkeypatch.setattr(llamacpp.shutil, "which", lambda name: str(ours))
    assert not llamacpp.installed()
    if trace.endswith(".exe"):
        _json(tmp_path / trace, {})
    else:
        (tmp_path / trace).mkdir(parents = True)
    assert llamacpp.installed()


def _t3code(
    home,
    threads,
    items,
    runs = (),
    agents = (),
):
    db = home / "userdata/statev2.sqlite"
    db.parent.mkdir(parents = True, exist_ok = True)
    db.unlink(missing_ok = True)
    at = "2026-08-01T10:00:{:02}.000Z"
    conn = sqlite3.connect(db)
    v2 = "orchestration_v2_projection_"
    conn.executescript(f"""
        CREATE TABLE projection_projects (project_id, title, workspace_root);
        INSERT INTO projection_projects VALUES ('p', 'Site', '/code/site');
        CREATE TABLE {v2}threads (thread_id, project_id, title, created_at, updated_at, archived_at,
            deleted_at, payload_json);
        CREATE TABLE {v2}runs (run_id, thread_id, status);
        CREATE TABLE {v2}turn_items (turn_item_id, thread_id, run_id, ordinal, payload_json);
        CREATE TABLE {v2}provider_threads (thread_id, payload_json);
    """)
    for tid, payload in threads.items():
        row = (tid, "p", tid, at.format(0), at.format(9), None, None, json.dumps(payload))
        conn.execute(f"INSERT INTO {v2}threads VALUES (?,?,?,?,?,?,?,?)", row)
    conn.executemany(f"INSERT INTO {v2}runs VALUES (?,?,?)", runs)
    for ordinal, (tid, run, kind, fields) in enumerate(items):
        payload = {"type": kind, "startedAt": at.format(ordinal), **fields}
        row = (f"{tid}-{ordinal}", tid, run, ordinal, json.dumps(payload))
        conn.execute(f"INSERT INTO {v2}turn_items VALUES (?,?,?,?,?)", row)
    for tid, driver, native in agents:
        payload = {"driver": driver, "nativeThreadRef": {"nativeId": native}}
        conn.execute(f"INSERT INTO {v2}provider_threads VALUES (?,?)", (tid, json.dumps(payload)))
    conn.commit()
    conn.close()


def test_t3code_chats_keep_thinking_tools_and_forks(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_T3CODE_HOME")
    said = lambda text: {"text": text}
    items = [
        ("t1", "r1", "user_message", said("List files")),
        ("t1", "r1", "reasoning", said("Run ls")),
        ("t1", "r1", "command_execution", {"input": "ls", "output": "a.py"}),
        ("t1", "r1", "assistant_message", said("One file.")),
        ("t1", "r2", "user_message", said("Rewound")),
        ("t1", "r3", "user_message", said("Again")),
        ("t2", "r5", "user_message", said("Forked")),
        ("t1", "r4", "user_message", said("Still running")),
    ]
    runs = [("r1", "t1", "completed"), ("r2", "t1", "rolled_back"), ("r3", "t1", "failed")]
    runs += [("r4", "t1", "running"), ("r5", "t2", "completed")]
    fork = {"forkedFrom": {"type": "run", "threadId": "t1", "runId": "r1"}}
    side = {"lineage": {"relationshipToParent": "fork", "sideChat": True}}
    _t3code(home, {"t1": {}, "t2": fork, "t3": side}, items, runs)
    assert client.get("/api/import/t3code/status").json() == {"available": True, "chats": 2}
    assert client.post("/api/import/t3code").json()["new_chats"] == 2
    chat, rows = _chat(t3code.SOURCE, "t1")
    assert _texts(rows) == ["List files", "Run ls", "a.py", "One file.", "Again"]
    assert [m["role"] for m in rows] == ["user", "assistant", "user"]
    assert studio_db.get_chat_project(chat["projectId"])["name"] == "T3 Code · /code/site"
    assert _texts(_chat(t3code.SOURCE, "t2")[1])[-2:] == ["One file.", "Forked"]


@pytest.mark.parametrize("missing_kind", ["missing", "corrupt", "unreadable", "dangling"])
def test_t3code_import_keeps_the_chat_when_an_image_cannot_be_read(
    monkeypatch, tmp_path, missing_kind
):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_T3CODE_HOME")
    attachments = [
        {"type": "image", "id": "unavailable", "name": "unavailable.png"},
        {"type": "image", "id": "good", "name": "good.png"},
    ]
    _t3code(
        home,
        {"t1": {}},
        [
            (
                "t1",
                "r1",
                "user_message",
                {"text": "What is in these pictures?", "attachments": attachments},
            ),
            ("t1", "r1", "assistant_message", {"text": "Here is the answer."}),
        ],
        [("r1", "t1", "completed")],
    )
    folder = home / "userdata/attachments"
    folder.mkdir()
    (folder / "good.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    unavailable = folder / "unavailable.png"
    if missing_kind == "corrupt":
        unavailable.write_bytes(b"not an image")
    elif missing_kind == "unreadable":
        unavailable.write_bytes(b"\x89PNG\r\n\x1a\n")
        unavailable.chmod(0)
        try:
            unavailable.read_bytes()
        except PermissionError:
            pass
        else:
            unavailable.chmod(0o600)
            pytest.skip("this platform can read the file regardless of access permissions")
    elif missing_kind == "dangling":
        from ._symlinks import skip_without_symlinks

        skip_without_symlinks(folder)
        unavailable.symlink_to(folder / "not-present.png")
        assert unavailable.is_symlink() and not unavailable.exists()

    try:
        result = run_import(t3code.SOURCE, home = home)
        assert result.new_chats == 1, result.warnings
        _, rows = _chat(t3code.SOURCE, "t1")
        assert [row["role"] for row in rows] == ["user", "assistant"]
        assert rows[0]["content"] == [
            {"type": "image", "image": "data:image/png;base64,iVBORw0KGgo="},
            {"type": "text", "text": "unavailable.png"},
            {"type": "text", "text": "What is in these pictures?"},
        ]
        assert _texts(rows[1:]) == ["Here is the answer."]
    finally:
        if missing_kind == "unreadable":
            unavailable.chmod(0o600)


def test_a_t3code_chat_waiting_to_be_moved_to_v2_still_imports(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_T3CODE_HOME")
    _t3code(home, {"t1": {}}, [])
    conn = sqlite3.connect(home / "userdata/statev2.sqlite")
    conn.execute(
        "CREATE TABLE projection_thread_messages (message_id, thread_id, role, text, is_streaming, created_at)"
    )
    conn.execute(
        "INSERT INTO projection_thread_messages VALUES ('m', 't1', 'user', 'Hi', 0, '2026-08-01T10:00:00Z')"
    )
    conn.commit()
    conn.close()
    run_import(t3code.SOURCE)
    assert _texts(_chat(t3code.SOURCE, "t1")[1]) == ["Hi"]


@pytest.mark.parametrize("first", ["claude", "t3code"])
def test_a_chat_claude_code_saved_for_t3code_comes_in_once(monkeypatch, tmp_path, client, first):
    claude_home = _home(monkeypatch, tmp_path, "UNSLOTH_CLAUDE_HOME")
    _write(claude_home / "projects/app/s1.jsonl", [c_user("u1", "Hi")])
    home = _home(monkeypatch, tmp_path, "UNSLOTH_T3CODE_HOME")
    items = [("t1", None, "user_message", {"text": "Hi"})]
    _t3code(home, {"t1": {}}, items, agents = [("t1", "claudeAgent", "s1")])
    second = {"claude": "t3code", "t3code": "claude"}[first]
    assert sync.import_source(first).new_chats == 1
    assert sync.import_source(second).new_chats == 0
    assert len(studio_db.list_chat_threads()) == 1
    studio_db.delete_chat_threads([t["id"] for t in studio_db.list_chat_threads()])
    assert sync.import_source(second, automatic = True).new_chats == 0
