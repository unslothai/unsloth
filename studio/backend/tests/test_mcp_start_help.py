# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import sys

import pytest

from core.inference import mcp_client, mcp_start_help
from core.inference.mcp_start_help import cannot_start, start_failure
from models.mcp_servers import McpPasteRequest

STOPPED = "npx stopped right after it started"


@pytest.mark.parametrize(
    "url,log,says",
    [
        (
            "npx -y @a/b",
            "npm error code E404 npm error 404 Not Found",
            "npm has nothing called @a/b",
        ),
        ("uvx no-such", "no-such was not found in the package registry", "PyPI has nothing called"),
        ("npx -y @a/b", "npm error code ENOTFOUND", "Check your internet connection"),
        ("docker run -i a/b", "Cannot connect to the Docker daemon at unix://", "Start Docker"),
        ("npx -y @a/b", "something else broke", STOPPED),
        ("npx -y @a/b", "npm error 404 '@a/b@*' could not be found", "npm has nothing called @a/b"),
        (
            "uvx mcp-server-git",
            "ERROR:mcp_server_git.server:/tmp is not a valid Git repository",
            "not a Git",
        ),
        (
            "npx -y fs /x",
            "Warning: Cannot access directory /x, skipping",
            "could not open that folder",
        ),
        (
            "python -m weather",
            "/usr/bin/python: No module named weather",
            "It needs weather, which is not",
        ),
        (
            "npx -y @a/b",
            "loading\nTypeError: port must be a number\n    at main (a.js:3)\nnpm notice New version",
            "It said: TypeError: port must be a number",
        ),
    ],
)
def test_a_log_becomes_one_plain_reason(url, log, says):
    reason, keys = start_failure(url, STOPPED, log)
    assert says in reason and keys == []


def test_the_keys_a_server_asks_for_are_named_once_and_only_when_absent():
    log = "Error: BRAVE_API_KEY environment variable is required. Set BRAVE_API_KEY and rerun"
    assert start_failure("npx -y b", STOPPED, log)[1] == ["BRAVE_API_KEY"]
    reason, keys = start_failure("npx -y b", STOPPED, log, {"BRAVE_API_KEY": "wrong"})
    assert reason.startswith(f"{STOPPED}. It said: Error: BRAVE_API_KEY") and keys == []
    assert start_failure("uvx b", STOPPED, "KeyError: 'GH_TOKEN'")[1] == ["GH_TOKEN"]
    assert start_failure("npx b", STOPPED, "loaded MY_API_KEY then crashed")[1] == []


def test_a_missing_program_is_named_before_anything_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    assert cannot_start(f'"{sys.executable}" server.py') == (None, None)
    monkeypatch.setattr(mcp_start_help.shutil, "which", lambda *a, **k: None)
    reason, link = cannot_start("uvx mcp-server-git")
    assert "This needs uv" in reason and link.startswith("https://docs.astral.sh/")
    reason, link = cannot_start("my-own-tool --stdio")
    assert "no program called my-own-tool" in reason and link is None
    assert cannot_start("/opt/tools/my-own-tool") == (None, None)
    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: False)
    monkeypatch.setattr(mcp_client, "stdio_mcp_disabled_reason", lambda: "Off here.")
    assert cannot_start("npx x") == ("Off here.", None)


def test_the_review_card_learns_it_but_an_api_key_does_not(monkeypatch):
    from routes import mcp_servers as routes_mcp

    monkeypatch.setattr(routes_mcp.mcp_servers_db, "list_servers", lambda: [])
    monkeypatch.setattr(mcp_start_help, "cannot_start", lambda url, env: ("Needs uv.", "https://u"))

    def parse(text, **kwargs):
        payload = McpPasteRequest(text = text)
        return routes_mcp.parse_pasted_text(payload, current_subject = "u", **kwargs).servers[0]

    assert (parse("uvx a").cannot_start, parse("uvx a").install_url) == ("Needs uv.", "https://u")
    assert parse("uvx a", via_api_key = True).cannot_start is None
    assert parse("https://a.example/mcp").cannot_start is None


def test_a_failed_start_carries_the_reason_and_the_log(monkeypatch, tmp_path):
    from routes import mcp_servers as routes_mcp

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    server = tmp_path / "server.py"
    server.write_text("import sys; sys.exit('DEMO_API_KEY is required')")
    url = mcp_client.join_stdio_command([sys.executable, str(server)])
    result = asyncio.run(routes_mcp._test_server(url, None, False, {}))
    assert not result.ok and result.missing_keys == ["DEMO_API_KEY"]
    assert "DEMO_API_KEY is required" in result.log and "needs a key" in result.reason


def test_an_update_notice_cannot_push_the_cause_out_of_the_log(monkeypatch, tmp_path):
    from routes import mcp_servers as routes_mcp

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    server = tmp_path / "server.py"
    server.write_text("import sys; sys.exit('npm error 404 gone\\n' + 'npm notice update\\n' * 60)")
    url = mcp_client.join_stdio_command([sys.executable, str(server)])
    result = asyncio.run(routes_mcp._test_server(url, None, False, {}))
    assert "has nothing called" in result.reason
    assert result.log.splitlines()[0] == "npm error 404 gone"
