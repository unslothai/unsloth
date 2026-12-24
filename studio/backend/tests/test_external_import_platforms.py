# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Detection on Windows, macOS, Linux and across WSL, from fixtures, so any one OS checks all of them."""

import json
import sqlite3
from pathlib import Path

import pytest

import core.external_import as external_import
import storage.studio_db as studio_db
from core.external_import import (
    claude,
    codex,
    cursor,
    folder_projects,
    gemini,
    homes,
    jan,
    lmstudio,
    ollama,
    one_spelling,
    opencode,
    project_root,
    run_import,
    setup,
    sources,
    strata,
    sync,
)
from core.external_import.homes import Machine

from .test_external_import import c_asst, c_user, _rollout, _write
from .test_external_import import client  # noqa: F401
from .test_external_import_other_apps import _chat, _home, _json, _pick, _say, _texts
from .test_external_import_sources import isolated_project_workspaces  # noqa: F401

_AT = "2026-08-01T10:00:0{}.000Z"


@pytest.fixture(autouse = True)
def one_computer(monkeypatch):
    # The machine running the tests may itself be WSL.
    monkeypatch.setattr(external_import, "elsewhere", lambda: [])


# Checked against each app's own source or docs; Path.home() is the profile folder on every OS.
_FOLDERS = {
    "claude": (".claude",) * 3,
    "codex": (".codex",) * 3,
    "cursor": (".cursor",) * 3,
    "dsh": (".dsh",) * 3,
    "gemini": (".gemini",) * 3,
    "hermes": ("AppData/Local/hermes", ".hermes", ".hermes"),
    "jan": (
        "AppData/Roaming/Jan/data",
        "Library/Application Support/Jan/data",
        ".local/share/Jan/data",
    ),
    "lmstudio": (".lmstudio",) * 3,
    "ollama": ("AppData/Local/Ollama", "Library/Application Support/Ollama", ".ollama"),
    "opencode": (".local/share/opencode",) * 3,
    "pi": (".pi/agent",) * 3,
    "strata": (".strata",) * 3,
    "unsloth": (".unsloth/studio",) * 3,
}


@pytest.mark.parametrize("key", sorted(sources()))
def test_every_app_is_looked_for_where_each_os_keeps_it(key, tmp_path):
    found = [
        sources()[key]._home_on(Machine(system, tmp_path))
        for system in ("windows", "macos", "linux")
    ]
    assert found == [tmp_path / folder for folder in _FOLDERS[key]]


def test_a_moved_app_data_folder_is_followed(tmp_path):
    moved = {"LOCALAPPDATA": str(tmp_path / "L"), "APPDATA": str(tmp_path / "R")}
    windows = Machine("windows", tmp_path / "me", moved)
    assert ollama.SOURCE._home_on(windows) == tmp_path / "L" / "Ollama"
    assert jan.SOURCE._home_on(windows) == tmp_path / "R" / "Jan" / "data"
    linux = Machine("linux", tmp_path / "me", {"XDG_DATA_HOME": str(tmp_path / "X")})
    assert opencode.SOURCE._home_on(linux) == tmp_path / "X" / "opencode"
    assert jan.SOURCE._home_on(linux) == tmp_path / "X" / "Jan" / "data"


@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_jan_and_lmstudio_follow_the_folder_the_user_moved_chats_to(tmp_path, bom):
    machine = Machine("linux", tmp_path)
    app = tmp_path / ".local" / "share" / "Jan"
    app.mkdir(parents = True)
    for stored, found in (("./data", app / "data"), (str(tmp_path / "J"), tmp_path / "J")):
        (app / "settings.json").write_text(bom + json.dumps({"data_folder": stored}), "utf-8")
        assert jan.SOURCE._home_on(machine) == found
    (tmp_path / ".lmstudio-home-pointer").write_text(f"{bom}{tmp_path / 'LM'}\n", "utf-8")
    assert lmstudio.SOURCE._home_on(machine) == tmp_path / "LM"


def _claude_chat(home: Path, sid: str, cwd: str, text: str) -> Path:
    folder = home / "projects" / external_import.dashed(cwd)
    return _write(
        folder / f"{sid}.jsonl", [c_user("u1", text, cwd = cwd), c_asst("a1", "Done", "u1")]
    )


def test_studio_in_wsl_finds_the_apps_on_the_windows_side(monkeypatch, tmp_path):
    windows_home = tmp_path / "mnt" / "c" / "Users" / "Me Too"
    monkeypatch.setenv(
        "PATH",
        f"/usr/bin:{windows_home}/AppData/Local/Microsoft/WindowsApps:{tmp_path}/mnt/c/Windows",
    )
    [machine] = homes._windows_from_wsl()
    assert (machine.os, machine.home) == ("windows", windows_home)
    # A path an app on Windows wrote is opened through the mounted drive.
    assert machine.path(r"D:\AI\jan") == tmp_path / "mnt" / "d" / "AI" / "jan"
    assert machine.path(r"jan\data") is None

    linux_home = tmp_path / "home" / "me"
    monkeypatch.setattr(external_import, "here", lambda: Machine("linux", linux_home))
    monkeypatch.setattr(external_import, "elsewhere", lambda: [machine])
    for name in claude.SOURCE.home_env:
        monkeypatch.delenv(name, raising = False)
    _claude_chat(linux_home / ".claude", "s1", "/home/me/app", "From Linux")
    _claude_chat(windows_home / ".claude", "s2", r"C:\Users\me\site", "From Windows")
    assert claude.SOURCE.session_count() == 2
    run_import(claude.SOURCE)
    assert _texts(_chat(claude.SOURCE, "s1")[1]) == ["From Linux", "Done"]
    assert _texts(_chat(claude.SOURCE, "s2")[1]) == ["From Windows", "Done"]

    # Naming a folder means that folder alone.
    monkeypatch.setenv("UNSLOTH_CLAUDE_HOME", str(linux_home / ".claude"))
    assert claude.SOURCE.session_count() == 1


def test_studio_on_windows_finds_running_wsl_distros(monkeypatch, tmp_path):
    from core.inference import wsl_host

    for folder in ("Ubuntu/home/me", "Ubuntu/root", "Debian/home/other"):
        (tmp_path / folder).mkdir(parents = True)
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return 0, "Ubuntu\r\ndocker-desktop\r\nUnsloth-Engines-0a1b2c3d\r\n"

    monkeypatch.setattr(wsl_host, "run", run)
    monkeypatch.setattr(homes, "_has_distros", lambda: False)
    assert homes._wsl_from_windows(str(tmp_path)) == [] and calls == []

    monkeypatch.setattr(homes, "_has_distros", lambda: True)
    found = homes._wsl_from_windows(str(tmp_path))
    # Stopped distros are left asleep, and service distros hold no chats.
    assert calls == [["--list", "--running", "--quiet"]]
    assert [m.home for m in found] == [tmp_path / "Ubuntu/home/me", tmp_path / "Ubuntu/root"]
    assert found[0].path("/data/jan") == tmp_path / "Ubuntu" / "data" / "jan"


def test_the_other_side_is_looked_up_once_a_minute(monkeypatch):
    lookups = []
    monkeypatch.setattr(homes, "_elsewhere", (0.0, []))
    monkeypatch.setattr(homes.sys, "platform", "win32")
    monkeypatch.setattr(homes, "_wsl_from_windows", lambda: lookups.append(1) or [])
    assert homes.elsewhere() == homes.elsewhere() == [] and len(lookups) == 1


def test_one_windows_folder_is_one_project_however_an_editor_spelled_it(monkeypatch, tmp_path):
    spellings = (r"C:\Users\me\app", r"c:\Users\me\app", "c:/Users/me/app/", r"\\?\C:\Users\me\app")
    assert {one_spelling(s) for s in spellings} == {r"C:\Users\me\app"}
    assert one_spelling("/Users/me/c:/app") == "/Users/me/c:/app"
    [project] = folder_projects([(Path(str(i)), s) for i, s in enumerate(spellings)])
    # Chats an earlier build filed under another spelling move over.
    assert project.moved_from == {Path(str(i)): s for i, s in enumerate(spellings) if i}

    home = _home(monkeypatch, tmp_path, "CODEX_HOME")
    for index, cwd in enumerate(spellings):
        _rollout(home, cwd = cwd, sid = f"t{index}")
    assert [p.slug for p in codex.list_projects(home)] == [r"C:\Users\me\app"]

    claude_home = _home(monkeypatch, tmp_path, "UNSLOTH_CLAUDE_HOME")
    folder = claude_home / "projects" / "c--Users-me-app"
    for index, cwd in enumerate(spellings[:2]):
        _write(folder / f"s{index}.jsonl", [c_user("u1", "Hi", cwd = cwd)])
    assert [p.slug for p in claude.list_projects(claude_home)] == ["C--Users-me-app"]


def test_a_project_left_out_under_its_old_spelling_stays_out(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "CODEX_HOME")
    _rollout(home, cwd = r"c:\Users\me\secret", sid = "t1")
    studio_db.upsert_app_settings(
        {sync.SOURCES_KEY: {"codex": {"excluded": [r"c:\Users\me\secret"]}}}
    )
    assert sync.import_source("codex").chats == 0


def test_a_chat_naming_a_server_never_contacts_it(monkeypatch):
    monkeypatch.setattr(external_import, "is_network_share", lambda path: path.startswith("\\\\"))
    monkeypatch.setattr(Path, "is_file", lambda self: pytest.fail("looked inside a network share"))
    assert project_root(r"\\files\team\app") == r"\\files\team\app"


def test_counts_match_what_the_import_lists(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_CLAUDE_HOME")
    _claude_chat(home, "s1", "/Users/me/app", "Hi")
    _claude_chat(home, "agent-1a2b", "/Users/me/app", "Subagent work")
    codex_home = _home(monkeypatch, tmp_path, "CODEX_HOME")
    _rollout(codex_home, sid = "t1")
    _rollout(codex_home, sid = "t1_reverted")
    _rollout(codex_home, sid = "t2", source = {"subagent": {"thread_spawn": {}}})
    assert claude.SOURCE.session_count() == codex.SOURCE.session_count() == 1
    assert run_import(claude.SOURCE).skipped == 0


def test_unreadable_chats_are_not_reported_as_none(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    status = "/api/import/ollama/status"
    assert client.get(status).json() == {"available": False, "chats": 0}
    home.mkdir()
    (home / "db.sqlite").write_bytes(b"not a database" * 100)
    assert client.get(status).json() == {"available": False, "chats": 0, "unreadable": True}


def test_config_files_saved_by_windows_editors_are_read(monkeypatch, tmp_path):
    lm = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    lm.mkdir()
    servers = {"mcpServers": {"docs": {"url": "https://example.com/mcp"}}}
    (lm / "mcp.json").write_text(json.dumps(servers), "utf-8-sig")
    codex_home = _home(monkeypatch, tmp_path, "CODEX_HOME")
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        '[mcp_servers.docs]\nurl = "https://example.com/mcp"\n', "utf-8-sig"
    )
    (codex_home / "AGENTS.md").write_text("Be brief.", "utf-8-sig")
    assert [s.name for s in setup.MCP_READERS["lmstudio"]()] == ["docs"]
    assert [s.name for s in setup.MCP_READERS["codex"]()] == ["docs"]
    assert setup._instructions("codex")[1] == "Be brief."


def test_lmstudio_folders_become_projects_and_imported_chats_stay_put(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_LMSTUDIO_HOME")
    chat = {"name": "Trip", "messages": [_pick(_say("user", "Hi")), _pick(_say("assistant", "Yo"))]}
    _json(home / "conversations" / "1.conversation.json", chat)
    _json(home / "conversations" / "Work" / "2026" / "2.conversation.json", chat)
    run_import(lmstudio.SOURCE)
    assert _chat(lmstudio.SOURCE, "1")[0]["projectId"] is None
    project = studio_db.get_chat_project(_chat(lmstudio.SOURCE, "2")[0]["projectId"])
    assert project["name"] == "LM Studio · Work / 2026"

    # An earlier build put every chat in Recents.
    studio_db.update_chat_thread(_chat(lmstudio.SOURCE, "2")[0]["id"], {"projectId": None})
    studio_db.delete_chat_project(project["id"])
    made = []
    monkeypatch.setattr(studio_db, "upsert_chat_project", lambda row: made.append(row))
    run_import(lmstudio.SOURCE)
    assert _chat(lmstudio.SOURCE, "2")[0]["projectId"] is None and made == []


def test_jan_keeps_projects_and_thinking(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_JAN_HOME")

    def content(kind, text):
        return {"type": kind, "text": {"value": text}}

    for sid, metadata in (("t1", {"project": {"id": "p1", "name": "Novel"}}), ("t2", {})):
        folder = home / "threads" / sid
        _json(folder / "thread.json", {"id": sid, "title": sid, "metadata": metadata})
        _write(
            folder / "messages.jsonl",
            [
                {"id": "m1", "role": "user", "content": [content("text", "Hi")]},
                {
                    "id": "m2",
                    "role": "assistant",
                    "content": [content("reasoning", "only thinking")],
                },
                {
                    "id": "m3",
                    "role": "assistant",
                    "content": [content("reasoning", "hmm"), content("text", "Hello")],
                },
            ],
        )
    run_import(jan.SOURCE)
    chat, rows = _chat(jan.SOURCE, "t1")
    assert studio_db.get_chat_project(chat["projectId"])["name"] == "Jan · Novel"
    assert [[p["type"] for p in m["content"]] for m in rows] == [["text"], ["reasoning", "text"]]
    assert _chat(jan.SOURCE, "t2")[0]["projectId"] is None


def _strata_chat(
    home,
    sid,
    messages,
    rev = 1,
    **session,
):
    session = {
        "id": sid,
        "title": "Trip plan",
        "createdAt": _AT.format(0),
        "updatedAt": _AT.format(9),
        "workspace": r"C:\Users\me\Documents\Strata\Workspace",
        "messages": messages,
        **session,
    }
    _json(home / "data" / "chats" / f"{sid}.json", {"v": 1, "rev": rev, "session": session})


def _strata_said(mid, role, text, second, **extra):
    return {"id": mid, "role": role, "content": text, "at": _AT.format(second), **extra}


def test_strata_chats_keep_thinking_tools_pictures_and_folders(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "STRATA_HOME")
    ls = {"id": "c1", "name": "bash", "args": {"command": "ls"}, "state": "done", "result": "a.py"}
    messages = [
        _strata_said("m1", "user", "List files", 1, photos = [{"id": "x", "name": "desk.png"}]),
        # Same time as the question: it still follows it.
        _strata_said("m2", "assistant", "One file.", 1, reasoning = "Run ls", tools = [ls]),
        _strata_said("m3", "assistant", "Loop stopped", 2, local = True),
        _strata_said("m4", "assistant", "Half an ans", 3, streaming = True),
    ]
    _strata_chat(home, "s_a.b", messages, archived = True)
    _strata_chat(home, "s_demo", messages, showcase = True)
    _strata_chat(home, "s_work", messages)
    _json(home / "data" / "chat-folders.json", {"s_work": r"d:\code\site"})
    _json(home / "data" / "chats" / "index.json", {"v": 1, "chats": []})
    (home / "data" / "chats" / "s_a.b.json.tmp-1-1").write_text("{")
    (home / "data" / "chats" / "s_bad.json").write_text("{")

    summary = run_import(strata.SOURCE)
    assert summary.chats == 2 and [w.split(":")[0] for w in summary.warnings] == ["s_bad.json"]
    chat, rows = _chat(strata.SOURCE, "s_a.b")
    assert (chat["title"], chat["archived"], chat["projectId"]) == ("Trip plan", True, None)
    assert _texts(rows) == ["List files", "desk.png", "Run ls", "a.py", "One file."]
    assert rows[1]["parentId"] == rows[0]["id"] and rows[1]["createdAt"] > rows[0]["createdAt"]
    project = studio_db.get_chat_project(_chat(strata.SOURCE, "s_work")[0]["projectId"])
    assert project["name"] == r"Strata · D:\code\site"


def test_a_strata_chat_edited_there_brings_the_new_turns(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "STRATA_HOME")
    first = [_strata_said("m1", "user", "Hi", 1), _strata_said("m2", "assistant", "Hello", 2)]
    old = [_strata_said("m3", "user", "Old", 3), _strata_said("m4", "assistant", "Old answer", 4)]
    _strata_chat(home, "s1", first + old)
    run_import(strata.SOURCE)
    assert run_import(strata.SOURCE).messages == 0
    _strata_chat(home, "s1", [*first, _strata_said("m5", "user", "New", 5)])
    assert run_import(strata.SOURCE).messages == 1
    rows = {_texts([m])[0]: m for m in _chat(strata.SOURCE, "s1")[1]}
    assert rows["New"]["parentId"] == rows["Old"]["parentId"] == rows["Hello"]["id"]


def test_strata_is_offered_by_the_api_with_its_rules(monkeypatch, tmp_path, client):
    home = _home(monkeypatch, tmp_path, "STRATA_HOME")
    _strata_chat(home, "s1", [_strata_said("m1", "user", "Hi", 1)])
    rules = home / "data" / "agent" / "home" / "AGENTS.md"
    rules.parent.mkdir(parents = True)
    rules.write_text("Answer in French.")
    assert client.get("/api/import/strata/status").json() == {"available": True, "chats": 1}
    assert client.get("/api/import/strata/setup").json()["instructions"]["chars"] == 17
    assert client.post("/api/import/strata").json()["new_chats"] == 1


def test_older_ollama_databases_without_thinking_still_import(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path, "UNSLOTH_OLLAMA_HOME")
    home.mkdir()
    conn = sqlite3.connect(home / "db.sqlite")
    conn.executescript(
        """
        CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT, created_at TIMESTAMP);
        CREATE TABLE messages (id INTEGER PRIMARY KEY, chat_id TEXT, role TEXT, content TEXT,
            created_at TIMESTAMP, updated_at TIMESTAMP);
        INSERT INTO chats VALUES ('c1', 'Old', '2026-08-01 10:00:00');
        INSERT INTO messages VALUES (1, 'c1', 'user', 'Hi', '2026-08-01 10:00:01', '2026-08-01 10:00:01');
        """
    )
    conn.close()
    run_import(ollama.SOURCE)
    assert _texts(_chat(ollama.SOURCE, "c1")[1]) == ["Hi"]


def test_every_app_in_the_registry_is_reachable_by_the_api():
    from typing import get_args

    from routes.external_import import SourceKey

    # "unsloth" has its own route, which takes the folder to read.
    assert {*get_args(SourceKey), "unsloth"} == set(sources())
    assert gemini.SOURCE.key in sources() and cursor.SOURCE.key in sources()


@pytest.mark.parametrize(
    ("system", "folder"),
    [
        ("windows", "AppData/Roaming/llama"),
        ("windows", "AppData/Local/llama.cpp"),
        ("macos", ".config/llama"),
        ("macos", "Library/Caches/llama.cpp"),
        ("linux", ".config/llama"),
        ("linux", ".cache/llama.cpp"),
    ],
)
def test_llama_cpp_is_offered_only_to_people_who_have_it(
    monkeypatch, tmp_path, client, system, folder
):
    from core.external_import import llamacpp

    monkeypatch.setattr(homes, "here", lambda: Machine(system, tmp_path))
    monkeypatch.setattr(homes, "elsewhere", lambda: [])
    monkeypatch.setattr(llamacpp, "_programs", lambda machine: [])
    ours = tmp_path / ".unsloth" / "llama.cpp" / "llama-server"
    ours.parent.mkdir(parents = True)
    ours.write_text("")
    monkeypatch.setattr(llamacpp.shutil, "which", lambda name: str(ours))
    status = lambda: client.get("/api/import/llamacpp/status").json()["available"]
    assert status() is False
    (tmp_path / folder).mkdir(parents = True)
    assert status() is True


def test_a_llama_server_of_their_own_counts(monkeypatch, tmp_path):
    from core.external_import import llamacpp

    monkeypatch.setattr(homes, "here", lambda: Machine("windows", tmp_path))
    monkeypatch.setattr(homes, "elsewhere", lambda: [])
    monkeypatch.setattr(llamacpp.shutil, "which", lambda name: None)
    assert not llamacpp.installed()
    program = tmp_path / "AppData/Local/Microsoft/WinGet/Links/llama-server.exe"
    program.parent.mkdir(parents = True)
    program.write_text("")
    assert llamacpp.installed()
