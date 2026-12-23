# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import pytest

from core.inference.mcp_paste import parse_paste, program

LINEAR = "https://mcp.linear.app/mcp"


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX shell quoting")
@pytest.mark.parametrize(
    "text,name,url",
    [
        ('{"mcpServers": {"fs": {"command": "npx", "args": ["fs", "/a"]}}}', "fs", "npx fs /a"),
        ('"wiki": {"url": "https://w.example/mcp"},', "wiki", "https://w.example/mcp"),
        (
            '```json\n{"command": "uvx", "args": ["mcp-server-git"]}\n```',
            "git",
            "uvx mcp-server-git",
        ),
        ('{ // one\n"servers": {"a": {"url": "https://a.example",},},}', "a", "https://a.example"),
        ('[mcp_servers.docs]\nurl = "https://d.example/mcp"', "docs", "https://d.example/mcp"),
        (LINEAR, "Linear", LINEAR),
        ("http://127.0.0.1:59442/mcp", "127.0.0.1", "http://127.0.0.1:59442/mcp"),
        ("$ uvx mcp-server-sqlite --db a.db", "sqlite", "uvx mcp-server-sqlite --db a.db"),
        ("npx @playwright/mcp@latest", "playwright", "npx @playwright/mcp@latest"),
        ("claude mcp add notes -- npx -y notes-mcp", "notes", "npx -y notes-mcp"),
        (f"claude mcp add --transport http linear {LINEAR}", "linear", LINEAR),
    ],
)
def test_what_guides_offer_becomes_a_server(text, name, url):
    entries, errors = parse_paste(text)
    assert errors == [] and [(e.display_name, e.url) for e in entries] == [(name, url)]


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX shell quoting")
def test_variables_in_front_of_a_command_are_kept():
    entry = parse_paste("API_KEY=abc DEBUG=1 npx -y thing")[0][0]
    assert entry.headers == {"API_KEY": "abc", "DEBUG": "1"}
    assert program(entry.url, True).startswith("npx ")


@pytest.mark.parametrize("value", ["<your-token>", "YOUR_API_KEY", "${API_KEY}", "xxxx", "", "..."])
def test_a_placeholder_key_is_asked_for_instead_of_saved(value):
    text = '{"s": {"url": "https://s.example", "headers": {"KEY": "%s", "Auth": "Bearer <token>"}}}'
    entry = parse_paste(text % value, {"API_KEY": "<x>"})[0][0]
    assert entry.headers == {"KEY": "", "Auth": "Bearer "} and entry.missing == ["KEY", "Auth"]


def test_unreadable_text_is_never_taken_for_a_command():
    cut_off, unrelated, page = '{"mcpServers": {"a": ', '{"theme": "dark"}', '<div class="x">'
    for text, error in ((cut_off, "cut off"), (unrelated, "no MCP servers"), (page, "not read")):
        entries, errors = parse_paste(text)
        assert entries == [] and error in errors[0]
