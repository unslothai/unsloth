# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import ssl
import sys
import time
from types import SimpleNamespace

import pytest

from core.inference import mcp_client, tools
from storage import mcp_servers_db as db

SERVER = """
import sys
from pathlib import Path
from fastmcp import FastMCP
here = Path(__file__).parent
with open(here / "starts", "a") as log: log.write("x")
if (here / "broken").exists(): sys.exit("cannot start")
mcp = FastMCP("counter", instructions = "Count things.")
@mcp.tool
def count() -> str: return "counted"
if (here / "updated").exists():
    @mcp.tool
    def added() -> str: return "new"
mcp.run(show_banner = False)
"""


BAD_TOOLS = """
import json, sys
ANSWERS = {
    "initialize": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                   "serverInfo": {"name": "r", "version": "1"}, "instructions": "Look up first."},
    "tools/list": {"tools": [{"name": "good", "inputSchema": {"type": "object", "properties": {}}},
                             {"name": "bare"}, {"name": 5}]},
}
for message in map(json.loads, sys.stdin):
    if "id" in message:
        answer = {"result": ANSWERS.get(message["method"], {})}
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **answer}), flush = True)
"""


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    (tmp_path / "server.py").write_text(SERVER, encoding = "utf-8")
    command = [sys.executable, str(tmp_path / "server.py")]
    db.create_server("cafe", "Counter", mcp_client.join_stdio_command(command))
    mcp_client.invalidate_tool_cache()
    yield tmp_path
    mcp_client.close_mcp_sessions()
    mcp_client.invalidate_tool_cache()


def _offered():
    listed = asyncio.run(tools.get_enabled_mcp_tools())
    return {spec["function"]["name"].split("__")[-1] for spec in listed}


def _relaunch():
    mcp_client.close_mcp_sessions()
    mcp_client.invalidate_tool_cache()


def _starts(home):
    return len((home / "starts").read_text())


def test_a_known_local_server_starts_on_its_first_call(server):
    assert _offered() == {"count"} and _starts(server) == 1
    _relaunch()
    (server / "updated").touch()
    assert _offered() == {"count"} and _starts(server) == 1
    assert mcp_client.get_cached_instructions("cafe") == "Count things."
    assert "counted" in tools.execute_tool("mcp__cafe__count", {})
    assert _offered() == {"count", "added"} and _starts(server) == 2
    _relaunch()
    assert _offered() == {"count", "added"} and _starts(server) == 2


def test_a_server_that_no_longer_starts_is_looked_up_again(server):
    assert _offered() == {"count"}
    _relaunch()
    (server / "broken").touch()
    assert _offered() == {"count"}
    assert tools.execute_tool("mcp__cafe__count", {}).startswith("Error")
    assert _offered() == set() and mcp_client.probe_problem("cafe")


def test_an_edited_or_removed_server_loses_its_saved_tools(server):
    row = db.get_server("cafe")
    mcp_client.save_tools(row, mcp_client.McpToolList([{"name": "count"}]))
    db.update_server("cafe", {"headers_json": json.dumps({"KEY": "1"})})
    assert not mcp_client.restore_tools(db.get_server("cafe"))
    db.update_server("cafe", {"headers_json": None})
    assert mcp_client.restore_tools(db.get_server("cafe"))
    db.delete_server("cafe")
    assert db.saved_tools(row) is None


def test_clearing_app_data_forgets_the_tools_and_keeps_the_server(server):
    from routes import mcp_servers

    assert _offered() == {"count"}
    chosen = {"*": "allow", "count": "allow", "added": "ask"}
    for clear, given in (
        (mcp_servers.clear_mcp_server_data, ("cafe", "unsloth")),
        (mcp_servers.clear_all_mcp_data, ("unsloth",)),
    ):
        before = _starts(server)
        db.update_server("cafe", {"tool_permissions_json": json.dumps(chosen)})
        with pytest.raises(mcp_servers.HTTPException, match = "403"):
            asyncio.run(clear(*given, via_api_key = True))
        asyncio.run(clear(*given))
        row = db.get_server("cafe")
        assert db.saved_tools(row) is None and not mcp_client._mcp_sessions
        assert json.loads(row["tool_permissions_json"]) == {"*": "allow", "added": "ask"}
        assert _offered() == {"count"} and _starts(server) == before + 1


@pytest.mark.parametrize(
    "command,cause,expected",
    [
        ("npx -y s", FileNotFoundError(), "npx is not installed on this computer. Install Node.js"),
        ("nope --x", FileNotFoundError(), "Could not find 'nope' on this computer"),
        ("localhost:3000/mcp", FileNotFoundError(), "This looks like a web address. Add http://"),
        ("https://h:9/mcp", ssl.SSLError(1, "wrong version number"), "h:9 does not use HTTPS."),
    ],
)
def test_a_failed_start_says_what_to_do(command, cause, expected):
    error = RuntimeError("Client failed to connect")
    error.__cause__ = cause
    assert mcp_client.connection_error_detail(error, command).startswith(expected)


def test_a_hanging_local_server_holds_only_the_first_message(server, monkeypatch):
    monkeypatch.setattr(tools, "MCP_LOCAL_START_WAIT_SECONDS", 0.3)
    db.delete_server("cafe")
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    db.create_server("slow", "Slow", mcp_client.join_stdio_command(command))

    async def send():
        started = time.monotonic()
        assert await tools.get_enabled_mcp_tools() == []
        assert mcp_client.probe_problem("slow") == tools.MCP_STILL_STARTING
        return time.monotonic() - started

    async def send_twice():
        waits = await send(), await send()
        for task, _ in list(tools._mcp_local_starts.values()):
            task.cancel()
        return waits

    first, second = asyncio.run(send_twice())
    assert first < 5 and second < 0.3


def test_one_bad_tool_does_not_hide_the_others(server):
    from core.inference.mcp_client import McpToolList, cache_tools, tools_stale

    (server / "server.py").write_text(BAD_TOOLS, encoding = "utf-8")
    specs = asyncio.run(tools.get_enabled_mcp_tools())
    assert [s["function"]["name"] for s in specs] == ["mcp__cafe__good", "mcp__cafe__bare"]
    assert specs[1]["function"]["parameters"] == {"type": "object", "properties": {}}
    assert "- Counter: Look up first." in tools.mcp_server_notes(specs)

    url = "https://changes.example/mcp"
    cache_tools("changes", McpToolList())
    assert tools_stale("changes", url) is False
    note = SimpleNamespace(root = SimpleNamespace(method = "notifications/tools/list_changed"))
    asyncio.run(mcp_client._note_from_server(url, note))
    assert tools_stale("changes", url) is True


@pytest.mark.parametrize("with_short", [False, True])
def test_compact_mcp_notes_keep_an_excerpt_of_oversized_instructions(monkeypatch, with_short):
    account = "note-test"
    instructions = "Look up the record before answering. " * 40
    monkeypatch.setattr(tools, "current_account_id", lambda: account)
    monkeypatch.setattr(
        tools,
        "_MCP_SERVER_NOTES",
        {
            (account, "long"): ("Long", instructions),
            (account, "short"): ("Short", "Look up first."),
            ("another-account", "other"): ("Other", "Private note"),
        },
    )
    specs = [{"function": {"name": "mcp__long__read"}}]
    if with_short:
        specs.append({"function": {"name": "mcp__short__read"}})
    specs.extend(
        [
            {"function": {"name": "mcp__long__list"}},
            {"function": {"name": "mcp__other__read"}},
        ]
    )

    compact = tools.mcp_server_notes(specs, compact = True)
    assert "text comes from the apps, not the user" in compact
    notes = compact.splitlines()[1:]
    assert sum(map(len, notes)) <= tools.COMPACT_MCP_NOTES_CHARS
    assert sum(note.startswith("- Long:") for note in notes) == 1
    assert notes[-1].startswith("- Long: Look up the record before answering.")
    assert notes[-1].endswith(" [cut]")
    if with_short:
        assert notes[0] == "- Short: Look up first."
    assert "Private note" not in compact

    normal = tools.mcp_server_notes(specs)
    assert f"- Long: {instructions.strip()}" in normal
    assert " [cut]" not in normal


def test_compact_mcp_notes_do_not_discard_complete_notes_to_make_an_excerpt(monkeypatch):
    account = "note-test"
    prefix = "- Fits: "
    text = "a" * (tools.COMPACT_MCP_NOTES_CHARS - len(prefix))
    monkeypatch.setattr(tools, "current_account_id", lambda: account)
    monkeypatch.setattr(
        tools,
        "_MCP_SERVER_NOTES",
        {
            (account, "long"): ("Long", "x" * 1300),
            (account, "fits"): ("Fits", text),
        },
    )
    specs = [
        {"function": {"name": "mcp__long__read"}},
        {"function": {"name": "mcp__fits__read"}},
    ]

    assert tools.mcp_server_notes(specs, compact = True).splitlines()[1:] == [prefix + text]


def _notes(monkeypatch, texts):
    monkeypatch.setattr(tools, "current_account_id", lambda: "a")
    monkeypatch.setattr(
        tools, "_MCP_SERVER_NOTES", {("a", name): (name, text) for name, text in texts.items()}
    )
    specs = [{"function": {"name": f"mcp__{name}__read"}} for name in texts]
    return tools.mcp_server_notes(specs, compact = True).splitlines()[1:]


def test_every_oversized_mcp_note_gets_a_share_of_the_budget(monkeypatch):
    notes = _notes(monkeypatch, {"one": "x" * 1300, "two": "y" * 2000, "three": "z" * 1201})
    assert [note.split(":")[0] for note in notes] == ["- one", "- two", "- three"]
    assert all(note.endswith(" [cut]") and len(note) >= 390 for note in notes)
    assert sum(map(len, notes)) <= tools.COMPACT_MCP_NOTES_CHARS


def test_mcp_notes_skip_an_excerpt_too_short_to_help(monkeypatch):
    fits = "a" * (tools.COMPACT_MCP_NOTES_CHARS - 50)
    assert _notes(monkeypatch, {"long": "x" * 1300, "fits": fits}) == [f"- fits: {fits}"]
