# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import ssl
import sys
import time
from types import SimpleNamespace

import pytest

from core.inference import mcp_client, tools
from storage import mcp_servers_db as db

_SERVER = """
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


@pytest.fixture(autouse = True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(db, "_schema_ready", set())
    mcp_client.invalidate_tool_cache()
    yield
    mcp_client.invalidate_tool_cache()


@pytest.mark.parametrize(
    "command,cause,expected",
    [
        ("npx -y s", FileNotFoundError(), "npx is not installed on this computer. Install Node.js"),
        ("nope --x", FileNotFoundError(), "Could not find 'nope' on this computer"),
        ("localhost:3000/mcp", FileNotFoundError(), "This looks like a web address. Add http://"),
        (
            "https://h:9/mcp",
            ssl.SSLError(1, "wrong version number"),
            "h:9 does not use HTTPS.",
        ),
    ],
)
def test_a_failed_start_says_what_to_do(command, cause, expected):
    error = RuntimeError("Client failed to connect")
    error.__cause__ = cause
    assert mcp_client.connection_error_detail(error, command).startswith(expected)


def test_a_broken_local_server_is_reported_but_its_listed_tools_stay_callable():
    db.create_server("broken", "Broken", "no-such-program-xyz --flag")
    assert asyncio.run(tools.get_enabled_mcp_tools()) == []
    assert "Could not find 'no-such-program-xyz'" in mcp_client.probe_problem("broken")
    assert mcp_client.probe_refusal("broken") is None


def test_a_hanging_local_server_holds_only_the_first_message(monkeypatch):
    monkeypatch.setattr(tools, "MCP_LOCAL_START_WAIT_SECONDS", 0.3)
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    db.create_server("slow", "Slow", mcp_client.join_stdio_command(command))

    async def send_twice():
        waits = []
        for _ in range(2):
            started = time.monotonic()
            assert await tools.get_enabled_mcp_tools() == []
            waits.append(time.monotonic() - started)
            assert mcp_client.probe_problem("slow") == tools.MCP_STILL_STARTING
        for task, _ in list(tools._mcp_local_starts.values()):
            task.cancel()
        return waits

    first, second = asyncio.run(send_twice())
    assert first < 5 and second < 0.3


def test_a_tool_without_a_schema_keeps_the_others_and_notes_reach_the_prompt(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(_SERVER, encoding = "utf-8")
    db.create_server("mail", "Mail", mcp_client.join_stdio_command([sys.executable, str(script)]))
    specs = asyncio.run(tools.get_enabled_mcp_tools())
    assert [spec["function"]["name"] for spec in specs] == ["mcp__mail__good", "mcp__mail__bare"]
    assert specs[1]["function"]["parameters"] == {"type": "object", "properties": {}}
    assert "- Mail: Look up first." in tools.mcp_server_notes(specs)


def test_an_announced_tool_change_makes_the_list_stale(monkeypatch):
    monkeypatch.setattr(mcp_client, "_tools_changed_at", {})
    url = "https://changes.example/mcp"
    mcp_client.cache_tools("changes", mcp_client.McpToolList())
    assert mcp_client.tools_stale("changes", url) is False
    note = SimpleNamespace(root = SimpleNamespace(method = "notifications/tools/list_changed"))
    asyncio.run(mcp_client._note_from_server(url, note))
    assert mcp_client.tools_stale("changes", url) is True
