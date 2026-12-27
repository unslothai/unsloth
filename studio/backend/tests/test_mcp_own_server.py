# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sys

import pytest
from fastapi import HTTPException

from core.inference import mcp_client, mcp_own_server, skills
from models.mcp_servers import McpOwnServerRequest, McpPasteRequest
from routes import mcp_servers as routes_mcp


@pytest.fixture(autouse = True)
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_SKILLS_HOME", raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(skills, "_owner_home", lambda: tmp_path)
    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setattr(routes_mcp, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setattr(routes_mcp.mcp_servers_db, "list_servers", lambda: [])
    monkeypatch.setattr(mcp_own_server, "_has_uv", lambda: False)
    return tmp_path


def parse(text):
    return routes_mcp.parse_pasted_text(McpPasteRequest(text = str(text)), current_subject = "u")


def test_a_new_server_starts_and_has_a_tool_and_never_replaces_another(home):
    made = routes_mcp.create_own_server(McpOwnServerRequest(name = 'It\'s "mine"'), "u")
    [server] = parse(made.text).servers
    assert server.name == 'It\'s "mine"' and str(home / ".agents/mcp/it-s-mine") in server.url
    result = asyncio.run(routes_mcp._test_server(server.url, None, False, {}))
    assert result.ok and result.tool_count == 1
    assert "it-s-mine-2" in mcp_own_server.create('It\'s "mine"')


def test_a_file_or_its_folder_is_enough(home, monkeypatch):
    folder = home / "my tools"
    folder.mkdir()
    assert "no server.py" in parse(folder).errors[0]
    assert "no file at" in parse(folder / "server.py").errors[0]
    assert mcp_own_server.config_for("/usr/bin/python3 /a/server.py") == (None, None)
    file = folder / "server.py"
    file.write_text("x = 1")
    for text in (folder, file, f'"{file}"'):
        [server] = parse(text).servers
        assert server.name == "my tools"
        assert mcp_client.parse_stdio_command(server.url) == [sys.executable, str(file)]
    monkeypatch.setattr(mcp_own_server, "_has_uv", lambda: True)
    start = lambda: json.loads(mcp_own_server.config_for(str(file))[0])["mcpServers"]["my tools"]
    assert start()["args"] == ["run", "--with", "fastmcp", str(file)]
    file.write_text("# /// script")
    assert start()["args"] == ["run", "--script", str(file)]


def test_only_the_app_can_create_one_or_look_at_files(home, monkeypatch):
    (home / "server.py").write_text("x = 1")
    payload = McpPasteRequest(text = str(home / "server.py"))
    result = routes_mcp.parse_pasted_text(payload, current_subject = "u", via_api_key = True)
    assert result.text is None
    with pytest.raises(HTTPException):
        routes_mcp.create_own_server(McpOwnServerRequest(), "u", via_api_key = True)
    monkeypatch.setattr(routes_mcp, "stdio_mcp_enabled", lambda: False)
    with pytest.raises(HTTPException):
        routes_mcp.create_own_server(McpOwnServerRequest(), "u")
    assert not (home / ".agents").exists()
