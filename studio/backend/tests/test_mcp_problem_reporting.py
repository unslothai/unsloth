# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A server that gives chat no tools says why, quickly, and in words a person can act on."""

import asyncio
import sys
import time

import pytest

from core.inference import mcp_client, tools
from storage import mcp_servers_db as db

_SERVER = """
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method, answer = message["method"], None
    if method == "initialize":
        answer = {"protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "r", "version": "1"}, "instructions": "Look up before sending."}
    elif method == "tools/list":
        answer = {"tools": [{"name": "good", "inputSchema": {"type": "object", "properties": {}}},
                            {"name": "bare"}, {"name": 5}]}
    reply = {"jsonrpc": "2.0", "id": message["id"]}
    reply.update({"result": answer} if answer else {"error": {"code": -32601, "message": "no"}})
    print(json.dumps(reply), flush = True)
"""


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(db, "_schema_ready", set())
    mcp_client.invalidate_tool_cache()
    yield tmp_path
    mcp_client.invalidate_tool_cache()


@pytest.mark.parametrize(
    "command,expected",
    [
        ("npx -y some-server", "npx is not installed on this computer. Install Node.js"),
        ("uvx some-server", "uvx is not installed on this computer. Install uv"),
        ("no-such-program --x", "Could not find 'no-such-program' on this computer"),
        ("localhost:3000/mcp", "This looks like a web address. Add http://"),
        ("mcp.example.com/mcp", "This looks like a web address. Add http://"),
    ],
)
def test_a_missing_program_says_what_to_install(command, expected):
    error = RuntimeError("Client failed to connect")
    error.__cause__ = FileNotFoundError(2, "No such file or directory", command)
    assert mcp_client.connection_error_detail(error, command).startswith(expected)


def test_https_to_a_plain_http_server_says_so():
    import ssl

    error = ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1032)")
    detail = mcp_client.connection_error_detail(error, "https://127.0.0.1:9/mcp")
    assert detail == "127.0.0.1:9 does not use HTTPS. Start its address with http:// instead."


def test_a_broken_local_server_is_reported_in_the_server_list(store):
    db.create_server("broken", "Broken", "no-such-program-xyz --flag")

    assert asyncio.run(tools.get_enabled_mcp_tools()) == []

    assert "Could not find 'no-such-program-xyz'" in mcp_client.probe_problem("broken")
    # Not a refusal: tools already listed stay callable.
    assert mcp_client.probe_refusal("broken") is None


def test_a_hanging_local_server_does_not_hold_the_message(store, monkeypatch):
    monkeypatch.setattr(tools, "MCP_LOCAL_START_WAIT_SECONDS", 0.3)
    code = "import time; time.sleep(30)"
    db.create_server("slow", "Slow", mcp_client.join_stdio_command([sys.executable, "-c", code]))

    async def send_twice():
        started = time.monotonic()
        assert await tools.get_enabled_mcp_tools() == []
        first = time.monotonic() - started
        assert mcp_client.probe_problem("slow") == tools.MCP_STILL_STARTING
        started = time.monotonic()
        await tools.get_enabled_mcp_tools()
        second = time.monotonic() - started
        for task, _ in list(tools._mcp_local_starts.values()):
            task.cancel()
        return first, second

    first, second = asyncio.run(send_twice())
    assert first < 5 and second < 0.3, "a start already waited for is not waited for again"


def test_a_tool_without_a_schema_keeps_the_others_and_notes_reach_the_prompt(store):
    script = store / "server.py"
    script.write_text(_SERVER, encoding = "utf-8")
    db.create_server("mail", "Mail", mcp_client.join_stdio_command([sys.executable, str(script)]))

    specs = asyncio.run(tools.get_enabled_mcp_tools())

    assert [spec["function"]["name"] for spec in specs] == ["mcp__mail__good", "mcp__mail__bare"]
    assert specs[1]["function"]["parameters"] == {"type": "object", "properties": {}}
    assert "- Mail: Look up before sending." in tools.mcp_server_notes(specs)
    assert tools.mcp_server_notes([]) == ""


def test_an_announced_tool_change_makes_the_list_stale():
    from types import SimpleNamespace

    url = "https://changes.example/mcp"
    mcp_client.cache_tools("changes", mcp_client.McpToolList())
    try:
        assert mcp_client.tools_stale("changes", url) is False
        note = SimpleNamespace(root = SimpleNamespace(method = "notifications/tools/list_changed"))
        asyncio.run(mcp_client._note_from_server(url, note))
        assert mcp_client.tools_stale("changes", url) is True
        assert mcp_client.tools_stale("changes", "https://other.example/mcp") is False
    finally:
        mcp_client.invalidate_tool_cache("changes")
        mcp_client._tools_changed_at.clear()
