# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import pytest

from core.inference.mcp_paste import _name_from_url, parse_paste, program

_POSIX = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX shell quoting")


def _one(text):
    entries, errors = parse_paste(text)
    assert errors == [] and len(entries) == 1, (entries, errors)
    return entries[0]


@pytest.mark.parametrize(
    "text,name,url",
    [
        (
            '{"mcpServers": {"filesystem": {"command": "npx", "args": ["-y", "fs", "/tmp"]}}}',
            "filesystem",
            "npx -y fs /tmp",
        ),
        (
            '"mcpServers": {"wiki": {"url": "https://wiki.example/mcp"}}',
            "wiki",
            "https://wiki.example/mcp",
        ),
        ('"wiki": {"url": "https://wiki.example/mcp"},', "wiki", "https://wiki.example/mcp"),
        (
            '```json\n{"command": "uvx", "args": ["mcp-server-git"]}\n```',
            "git",
            "uvx mcp-server-git",
        ),
        (
            '{\n  // pick one\n  "servers": {"a": {"url": "https://a.example/mcp",},},\n}',
            "a",
            "https://a.example/mcp",
        ),
        (
            '[mcp_servers.docs]\nurl = "https://docs.example/mcp"',
            "docs",
            "https://docs.example/mcp",
        ),
        ("https://mcp.linear.app/mcp", "Linear", "https://mcp.linear.app/mcp"),
        ("https://mcp.context7.com/mcp", "Context7", "https://mcp.context7.com/mcp"),
        ("npx -y @modelcontextprotocol/server-filesystem /tmp", "filesystem", None),
        (
            "$ uvx mcp-server-sqlite --db-path a.db",
            "sqlite",
            "uvx mcp-server-sqlite --db-path a.db",
        ),
        ("npx @playwright/mcp@latest", "playwright", None),
        ("claude mcp add notes -- npx -y notes-mcp", "notes", "npx -y notes-mcp"),
        (
            "claude mcp add --transport http linear https://mcp.linear.app/mcp",
            "linear",
            "https://mcp.linear.app/mcp",
        ),
    ],
)
@_POSIX
def test_what_guides_offer_becomes_a_server(text, name, url):
    entry = _one(text)
    assert entry.display_name == name
    if url:
        assert entry.url == url


@_POSIX
def test_variables_in_front_of_a_command_are_kept():
    entry = _one("API_KEY=abc DEBUG=1 npx -y thing")
    assert entry.headers == {"API_KEY": "abc", "DEBUG": "1"} and entry.url == "npx -y thing"
    assert program(entry.url, True).startswith("npx ")


@pytest.mark.parametrize("value", ["<your-token>", "YOUR_API_KEY", "${API_KEY}", "xxxx", "", "..."])
def test_a_placeholder_key_is_asked_for_instead_of_saved(value):
    text = '{"mcpServers": {"s": {"command": "npx", "args": ["s"], "env": {"API_KEY": "%s"}}}}'
    entries, errors = parse_paste(
        text % value, {"HOME": "/x"} if "$" not in value else {"API_KEY": "<x>"}
    )
    assert errors == []
    assert entries[0].headers == {"API_KEY": ""} and entries[0].missing == ["API_KEY"]


def test_a_bearer_placeholder_keeps_its_prefix():
    entry = _one(
        '{"s": {"url": "https://s.example", "headers": {"Authorization": "Bearer <token>"}}}'
    )
    assert entry.headers == {"Authorization": "Bearer "} and entry.missing == ["Authorization"]


@pytest.mark.parametrize(
    "text,error",
    [
        ('{"mcpServers": {"a": ', "cut off or has a typo"),
        ('{"theme": "dark"}', "no MCP servers"),
        ('<div class="x">', "could not read"),
    ],
)
def test_unreadable_text_is_never_taken_for_a_command(text, error):
    entries, errors = parse_paste(text)
    assert entries == [] and error in errors[0]
    assert parse_paste("  ") == ([], [])


def test_an_address_without_a_name_keeps_its_host():
    assert _name_from_url("http://127.0.0.1:59442/mcp") == "127.0.0.1"
    assert _name_from_url("https://mcp.notion.com/mcp") == "Notion"
