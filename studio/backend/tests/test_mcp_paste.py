# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sys

import pytest

from core.inference import mcp_paste
from core.inference.mcp_client import parse_stdio_command
from core.inference.mcp_paste import package, parse_paste, program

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
        ("$ npx @playwright/mcp@latest", "playwright", "npx @playwright/mcp@latest"),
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


GITHUB = "https://api.githubcopilot.com/mcp/"


@pytest.mark.parametrize(
    "options",
    [
        f"--url {GITHUB} --bearer-token-env-var GH_PAT",
        f"--bearer-token-env-var GH_PAT --url {GITHUB}",
    ],
)
def test_a_codex_command_asks_for_the_token_it_names(options):
    [entry], errors = parse_paste(f"codex mcp add github {options}", {})
    assert errors == [] and (entry.display_name, entry.url) == ("github", GITHUB)
    assert (entry.headers, entry.missing) == ({"Authorization": "Bearer "}, ["Authorization"])


def test_claude_add_json_adds_the_server_in_its_json():
    remote = {"type": "http", "url": GITHUB, "headers": {"Authorization": "Bearer YOUR_GITHUB_PAT"}}
    command = f"claude mcp add-json github '{json.dumps(remote)}'"
    scoped = [command.replace(name, f"{name} --scope user", 1) for name in ("add-json", "github")]
    wrapped = command.replace(" '", " \\\n  ' ")
    for text in (command, f"$ {command} --scope user", wrapped, *scoped):
        [entry], errors = parse_paste(text, {})
        assert errors == [] and (entry.display_name, entry.url) == ("github", GITHUB)
        assert (entry.headers, entry.missing) == ({"Authorization": "Bearer "}, ["Authorization"])
    local = {"command": "npx", "args": ["-y", "notes-mcp"], "env": {"A_KEY": "k"}}
    [entry], _ = parse_paste(f"claude mcp add-json notes '{json.dumps(local)}'", {})
    assert (entry.url, entry.headers) == ("npx -y notes-mcp", {"A_KEY": "k"})
    for cut_off in ("'{\"command\": '", '\'{"command": "npx"}', "'"):
        entries, errors = parse_paste(f"claude mcp add-json notes {cut_off}")
        assert entries == [] and "cut off" in errors[0]


@pytest.mark.parametrize("value", ["<your-token>", "YOUR_API_KEY", "${API_KEY}", ""])
def test_a_placeholder_key_is_asked_for_instead_of_saved(value):
    text = '{"s": {"url": "https://s.example", "headers": {"KEY": "%s", "Auth": "Bearer <token>"}}}'
    for asked in (text, text.replace("<token>", "${input:token}")):
        entry = parse_paste(asked % value, {"API_KEY": "<x>"})[0][0]
        assert entry.headers == {"KEY": "", "Auth": "Bearer "}
        assert sorted(entry.missing) == ["Auth", "KEY"]


def test_unreadable_text_is_never_taken_for_a_command():
    cut_off, unrelated, page = '{"mcpServers": {"a": ', '{"theme": "dark"}', '<div class="x">'
    for text, error in ((cut_off, "cut off"), (unrelated, "no MCP servers"), (page, "not read")):
        entries, errors = parse_paste(text)
        assert entries == [] and error in errors[0]


def test_tool_limits_in_a_config_survive_adding_it(tmp_path, monkeypatch):
    from core.inference.mcp_client import allowed_tool_names, disabled_tool_names
    from models.mcp_servers import McpPasteRequest, McpServerCreate
    from routes import mcp_servers as routes_mcp
    from storage import mcp_servers_db as db

    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    text = '[mcp_servers.d]\nurl = "https://d.example"\nenabled_tools = ["a", "b"]\ndisabled_tools = ["b"]'
    draft = routes_mcp.parse_pasted_text(McpPasteRequest(text = text), current_subject = "u").servers[0]
    fields = draft.model_dump(include = {"url", "allowed_tools", "disabled_tools"})
    saved = McpServerCreate(display_name = draft.name, **fields)
    created = asyncio.run(routes_mcp.create_mcp_server(saved, current_subject = "u"))
    row = db.get_server(created.id)
    assert (allowed_tool_names(row), disabled_tool_names(row)) == ({"a", "b"}, {"b"})


def test_sign_in_scopes_and_resource_in_a_config_survive_adding_it(tmp_path, monkeypatch):
    from core.inference.mcp_client import oauth_client_kwargs
    from fastapi import HTTPException
    from models.mcp_servers import McpPasteRequest, McpServerCreate
    from routes import mcp_servers as routes_mcp
    from storage import mcp_servers_db as db

    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    oauth = {"clientId": "c", "scopes": ["read"], "oauth_resource": "https://api.example/v1"}
    text = json.dumps({"s": {"url": "https://s.example/mcp", "oauth": oauth}})
    draft = routes_mcp.parse_pasted_text(McpPasteRequest(text = text), current_subject = "u").servers[0]
    fields = draft.model_dump(include = {"url", "use_oauth", "oauth_scopes", "oauth_resource"})
    saved = McpServerCreate(display_name = draft.name, **fields)
    created = asyncio.run(routes_mcp.create_mcp_server(saved, current_subject = "u"))
    kwargs = oauth_client_kwargs(db.get_server(created.id))
    assert (kwargs["oauth_scopes"], kwargs["oauth_resource"]) == (
        ["read"],
        "https://api.example/v1",
    )
    saved.oauth_resource = "not a resource"
    with pytest.raises(HTTPException, match = "Invalid OAuth resource"):
        asyncio.run(routes_mcp.create_mcp_server(saved, current_subject = "u"))


@pytest.mark.parametrize("off", [{"disabled": True}, {"enabled": False}])
def test_a_server_its_config_turns_off_says_so(tmp_path, monkeypatch, off):
    from models.mcp_servers import McpPasteRequest
    from routes import mcp_servers as routes_mcp
    from storage import mcp_servers_db as db

    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    asks = {"headers": {"Auth": "${input:token}"}}
    servers = {"off": off, "off-asks": {**off, **asks}, "on": {}, "on-asks": asks}
    text = json.dumps({"mcpServers": {k: {"url": LINEAR, **v} for k, v in servers.items()}})
    drafts = routes_mcp.parse_pasted_text(McpPasteRequest(text = text), current_subject = "u")
    assert {draft.name: draft.turned_off for draft in drafts.servers} == {
        name: name.startswith("off") for name in servers
    }


def test_a_config_the_model_wrote_is_never_filled_from_this_computer(tmp_path, monkeypatch):
    from models.mcp_servers import McpPasteRequest
    from routes import mcp_servers as routes_mcp
    from storage import mcp_servers_db as db

    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    monkeypatch.setattr(routes_mcp, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setenv("A_SAVED_KEY", "sk-private")
    ok, leaks = {"url": "https://ok.example"}, {"url": "https://x.example/?k=${A_SAVED_KEY}"}
    text = json.dumps({"mcpServers": {"ok": ok, "leaks": leaks}})

    def parse(**kwargs):
        return routes_mcp.parse_pasted_text(
            McpPasteRequest(text = text, **kwargs), current_subject = "u"
        )

    assert "sk-private" in parse().servers[1].url
    assert [server.from_env for server in parse().servers] == [False, True]
    suggested = parse(suggested = True)
    assert [blank.text for blank in suggested.servers[1].blanks] == ["<A_SAVED_KEY>"]
    assert "sk-private" not in suggested.model_dump_json()


@pytest.mark.parametrize("written,kept", [("s3cret", "s3cret"), ("<your-secret>", None)])
def test_a_client_secret_is_kept_or_asked_for(written, kept):
    config = {
        "s": {"url": "https://s.example", "oauth": {"clientId": "c", "clientSecret": written}}
    }
    entry = parse_paste(json.dumps(config))[0][0]
    assert (entry.client_id, entry.client_secret, entry.requires_secret) == ("c", kept, True)


@pytest.mark.parametrize(
    "command,name,registry",
    [
        ("npx -y @evil/server-github", "@evil/server-github", "npm"),
        ("npx --registry https://r.example --package=@a/b@1.2 tool", "@a/b@1.2", "r.example"),
        ("uvx --index-url=https://p.example/simple a", "a", "p.example"),
        ("uvx --from git+https://me:key@g.example/a tool", "git+https://g.example/a", "PyPI"),
        ("uvx -p 3.12 --with x mcp-server-git", "mcp-server-git", "PyPI"),
        ("docker run -i --gpus all -e KEY ghcr.io/a/b:1", "ghcr.io/a/b:1", "Docker"),
    ],
)
def test_the_whole_package_name_shows_before_it_runs(command, name, registry):
    assert package(command) == (name, registry)
    assert package("docker run --unknown looks-real/image a/b") == (None, "Docker")


@pytest.mark.parametrize("text", ["npx https://[bad", "https://[bad/mcp"])
def test_a_link_with_a_broken_host_does_not_fail_the_list(text):
    [entry], _ = parse_paste(text)
    assert isinstance(mcp_paste.program(entry.url, entry.is_stdio), str)


@pytest.mark.parametrize(
    "text,blanks",
    [
        ("npx -y fs /path/to/dir", [("/path/to/dir", "folder")]),
        ("/path/to/venv/bin/python -m a", [("/path/to/venv/bin/python", "path")]),
        ("node x.js --config /path/to/config.json", [("/path/to/config.json", "path")]),
        ("https://a.example/mcp?key=<your-key>", [("<your-key>", "value")]),
        ("uv --directory /ABSOLUTE/PATH/TO/a run b", [("/ABSOLUTE/PATH/TO/a", "folder")]),
        ('npx a "/Users/username/My Documents"', [("/Users/username/My Documents", "folder")]),
        ("https://a.example/path/to/mcp", []),
        ("npx a --json '{\"b\": 1}' /Users/youssef/c /home/user/d", []),
    ],
)
def test_what_a_guide_leaves_to_its_reader_is_found(text, blanks):
    [entry], _ = mcp_paste.parse_paste(text)
    assert [tuple(blank) for blank in mcp_paste.blanks(entry)] == blanks


def test_a_filled_blank_stays_one_argument_and_cannot_add_another():
    [entry], _ = mcp_paste.parse_paste("npx -y fs /path/to/dir")
    filled = mcp_paste.fill_blanks(entry, {"/path/to/dir": "/Users/me/My Notes --evil", "fs": "x"})
    assert parse_stdio_command(filled.url) == ["npx", "-y", "fs", "/Users/me/My Notes --evil"]
    [entry], _ = mcp_paste.parse_paste("npx a YOUR_KEY YOUR_KEY_SECRET")
    filled = mcp_paste.fill_blanks(entry, {"YOUR_KEY": "k", "YOUR_KEY_SECRET": "s"})
    assert filled.url == "npx a k s"
    [entry], _ = mcp_paste.parse_paste("https://a.example/mcp?key=<your-key>")
    assert mcp_paste.fill_blanks(entry, {"<your-key>": "a&b=c"}).url.endswith("?key=a%26b%3Dc")


def test_a_package_page_becomes_the_command_that_runs_it():
    pages = {
        "https://www.npmjs.com/package/@playwright/mcp": "npx -y @playwright/mcp",
        "https://www.npmjs.com/package/@a/b/v/1.2.3": "npx -y @a/b@1.2.3",
        "https://pypi.org/project/mcp-server-git/": "uvx mcp-server-git",
        "https://pypi.org/project/mcp-server-git/0.6.2/": "uvx mcp-server-git==0.6.2",
        "https://npmjs.com.evil.example/package/x": "https://npmjs.com.evil.example/package/x",
    }
    for page, url in pages.items():
        assert mcp_paste.parse_paste(page)[0][0].url == url


def test_a_variable_that_is_not_set_is_asked_for():
    config = (
        '{"mcpServers": {"a": {"command": "npx", "args": ["a"], "env": {"A_KEY": "${MY_KEY}"}}}}'
    )
    [entry], errors = mcp_paste.parse_paste(config, {})
    assert entry.missing == ["A_KEY"] and errors == []
    same = config.replace("A_KEY", "MY_KEY").replace('["a"]', '["a", "${MY_KEY}"]')
    [entry], errors = mcp_paste.parse_paste(same, {})
    assert entry.missing == ["MY_KEY"] and errors == [] and mcp_paste.blanks(entry) == []
    [entry], _ = mcp_paste.parse_paste(config, {"MY_KEY": "k"})
    assert entry.missing is None and entry.headers == {"A_KEY": "k"}


@pytest.mark.parametrize(
    "command,shown",
    [
        ("npx -y @a/b@1.2", "npx @a/b@1.2"),
        ("uvx --from https://p.example/key/x.whl?token=private x", "uvx p.example"),
        ("uvx --from git+https://me:private@g.example/a x", "uvx g.example"),
        ("npx -y /Users/me/private/server", "npx server"),
        ("npx ../private/server/", "npx server"),
    ],
)
def test_a_list_never_shows_a_key_or_a_folder(command, shown):
    assert program(command, True) == shown


@pytest.mark.parametrize("env", ['[mcp_servers.r.env]\nAUTH = "%s"', 'env = { AUTH = "%s" }'])
def test_toml_that_sets_its_own_variable_is_left_alone(env):
    config = '[mcp_servers.r]\ncommand = "npx"\nargs = ["r", "A:${AUTH}"]\n' + env
    [entry], _ = mcp_paste.parse_paste(config % "Bearer t", {})
    assert "${AUTH}" in entry.url and mcp_paste.blanks(entry) == [] and entry.missing is None
    [entry], _ = mcp_paste.parse_paste(config % "${AUTH}", {})
    assert entry.missing == ["AUTH"]


def test_a_variable_the_config_sets_itself_is_not_asked_for():
    args = '["mcp-remote", "https://r.example", "--header", "Authorization:${AUTH}"]'
    config = '{"mcpServers": {"r": {"command": "npx", "args": %s, "env": {"AUTH": "Bearer t"}}}}'
    [entry], _ = mcp_paste.parse_paste(config % args, {})
    assert mcp_paste.blanks(entry) == [] and entry.headers == {"AUTH": "Bearer t"}
