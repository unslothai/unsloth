# SPDX-License-Identifier: AGPL-3.0-only
"""join_stdio_command and parse_stdio_command must round-trip on posix and win32 fixtures."""

import os
import sys

import pytest

from core.inference import mcp_client
from core.inference.mcp_config_import import parse_mcp_config
from storage import mcp_servers_db


def _reset_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", set())


def _enable(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")


def _disable(monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", raising = False)


@pytest.mark.parametrize(
    "parts",
    [
        ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        ["python", "-m", "mod", "--name", "a b"],
        ["uvx", "some-server", "--flag"],
        ["/usr/local/bin/my-server"],
        ["mcp-server-sqlite"],
        [
            "python",
            "--url",
            "https://example.com/value",
            "a b",
            "O'Reilly",
            'say "hello"',
            "trailing\\",
            "",
        ],
    ],
)
def test_join_parse_roundtrip_posix(monkeypatch, parts):
    monkeypatch.setattr(sys, "platform", "linux")
    joined = mcp_client.join_stdio_command(parts)
    assert mcp_client.parse_stdio_command(joined) == parts


@pytest.mark.parametrize(
    "parts",
    [
        [
            "C:\\Users\\user\\Documents\\Office-Word-MCP-Server\\.venv\\Scripts\\python.exe",
            "C:\\Users\\user\\Documents\\Office-Word-MCP-Server\\word_mcp_server.py",
        ],
        [
            "node",
            "C:\\Users\\user\\Documents\\DesktopCommanderMCP\\dist\\index.js",
            "--no-onboarding",
        ],
        [
            "node",
            "C:\\Users\\user\\AppData\\Roaming\\npm\\node_modules\\@modelcontextprotocol\\server-filesystem\\dist\\index.js",
            "D:\\",
            "O:\\",
        ],
        ["C:\\Program Files\\node\\node.exe", "server.js"],
        ["C:\\Program Files\\Foo\\", "server.js"],
        ["C:\\Program Files\\Foo\\", '{"foo":"bar"}'],
        ["'C:\\Program Files\\node\\node.exe'", "server.js"],
        ["node", "O'Reilly"],
        ["node", "C:\\Users\\O'Reilly\\server.js"],
        ["node", "'draft'"],
        ["node", "'open", "close'"],
        ["node", ""],
        [
            "python",
            "--url",
            "https://example.com/value",
            "a b",
            'say "hello"',
            "C:\\path with spaces\\trailing\\",
            "",
        ],
    ],
)
def test_join_parse_roundtrip_win32(monkeypatch, parts):
    monkeypatch.setattr(sys, "platform", "win32")
    joined = mcp_client.join_stdio_command(parts)
    assert mcp_client.parse_stdio_command(joined) == parts


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("a\u00a0b", id = "nbsp"),
        pytest.param("a\nb", id = "newline"),
        pytest.param("a\rb", id = "carriage-return"),
        pytest.param("a\vb", id = "vertical-tab"),
        pytest.param("a\fb", id = "form-feed"),
        pytest.param("a\u2003b", id = "em-space"),
    ],
)
def test_join_parse_roundtrip_win32_preserves_non_delimiter_whitespace(monkeypatch, value):
    monkeypatch.setattr(sys, "platform", "win32")
    parts = ["python", "--value", value, 'say "hello"', "a b", ""]
    joined = mcp_client.join_stdio_command(parts)
    assert mcp_client.parse_stdio_command(joined) == parts


def test_parse_rejects_manual_single_quoted_windows_executable(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    command = "'C:\\Program Files\\node\\node.exe' server.js"
    with pytest.raises(ValueError):
        mcp_client.parse_stdio_command(command)


def test_parse_windows_apostrophes_as_literals(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert mcp_client.parse_stdio_command("node O'Reilly") == ["node", "O'Reilly"]
    assert mcp_client.parse_stdio_command("node C:\\Users\\O'Reilly\\server.js") == [
        "node",
        "C:\\Users\\O'Reilly\\server.js",
    ]
    assert mcp_client.parse_stdio_command("node 'draft'") == ["node", "'draft'"]
    assert mcp_client.parse_stdio_command("node 'open close'") == ["node", "'open", "close'"]


def test_parse_rejects_unterminated_windows_double_quote(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError):
        mcp_client.parse_stdio_command('node "C:\\path with spaces')


def test_parse_stdio_entry():
    cfg = {
        "mcpServers": {
            "fs": {
                "command": "npx",
                "args": ["-y", "server", "/tmp"],
                "env": {"K": "v"},
            }
        }
    }
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert len(entries) == 1
    entry = entries[0]
    assert entry.display_name == "fs"
    assert entry.is_stdio is True
    assert entry.headers == {"K": "v"}
    assert mcp_client.parse_stdio_command(entry.url) == ["npx", "-y", "server", "/tmp"]


@pytest.mark.parametrize("args", [None, "", 0, False, {}])
def test_parse_rejects_explicit_non_list_args(args):
    entries, errors = parse_mcp_config({"mcpServers": {"bad": {"command": "python", "args": args}}})

    assert entries == []
    assert errors == ["bad: 'args' must be a list of strings."]


def test_parse_remote_entry():
    cfg = {
        "mcpServers": {
            "remote": {
                "url": "https://example.com/mcp",
                "headers": {"Authorization": "Bearer x"},
            }
        }
    }
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert entries[0].url == "https://example.com/mcp"
    assert entries[0].is_stdio is False
    assert entries[0].headers == {"Authorization": "Bearer x"}


def test_parse_preserves_disabled_and_oauth():
    cfg = {
        "servers": {
            "remote": {
                "type": "http",
                "url": "https://example.com/mcp",
                "oauth": {"clientId": "client"},
                "disabled": True,
            }
        }
    }
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert entries[0].is_enabled is False
    assert entries[0].use_oauth is True


def test_parse_accepts_cline_streamable_http_alias():
    cfg = {
        "mcpServers": {
            "remote": {
                "type": "streamableHttp",
                "url": "https://example.com/mcp",
            }
        }
    }
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert entries[0].url == "https://example.com/mcp"
    assert entries[0].is_stdio is False


@pytest.mark.parametrize(
    "server",
    [
        {"command": "node", "args": ["server.js"], "cwd": "relative/folder"},
        {"command": "node", "args": ["server.js"], "envFile": ".env"},
        {"command": "node", "args": ["${workspaceFolder}/server.js"]},
        {"command": "node", "args": ["server.js"], "env": {"HTTP_PROXY": None}},
        {"command": "node", "args": ["server.js"], "sandboxEnabled": True},
        {"url": "https://example.com/mcp", "headers": {"Authorization": None}},
        {"type": "http", "url": "https://example.com/sse"},
        {"type": "http", "url": "https://example.com/sse "},
        {"type": "streamableHttp", "url": "https://example.com/sse"},
    ],
)
def test_parse_rejects_unrepresentable_imports(server):
    entries, errors = parse_mcp_config({"servers": {"bad": server}})
    assert entries == []
    assert len(errors) == 1


@pytest.mark.parametrize(
    "args, env, want_args, want_env",
    [
        (["${KEY}", "${KEY:-x}"], {"KEY": "own"}, ["${KEY}", "x"], {"KEY": "own"}),
        (["${SHARED}"], {"SHARED": "own"}, ["${SHARED}"], {"SHARED": "own"}),
        (["${env:SHARED}"], {"SHARED": "own"}, ["studio"], {"SHARED": "own"}),
        (["${SHARED}"], {"SHARED": "${SHARED}"}, ["studio"], {"SHARED": "studio"}),
        (["${SHARED}"], {"SHARED": "${env:SHARED}"}, ["studio"], {"SHARED": "studio"}),
        (["${SHARED}"], {"SHARED": "studio"}, ["studio"], {"SHARED": "studio"}),
        (["${KEY}"], {"KEY": "${SHARED}"}, ["${KEY}"], {"KEY": "studio"}),
        (["${SHARED}"], {"OTHER": "1"}, ["studio"], {"OTHER": "1"}),
        ([], {"KEY": "own", "RUN": "echo ${KEY}"}, [], {"KEY": "own", "RUN": "echo ${KEY}"}),
        ([], {"SHARED": "/own:${SHARED}"}, [], {"SHARED": "/own:studio"}),
        ([], {"SHARED": "own", "DIR": "${SHARED}/x"}, [], {"SHARED": "own", "DIR": "studio/x"}),
    ],
)
def test_a_local_server_reads_its_own_env_itself(args, env, want_args, want_env):
    server = {"command": "run", "args": args, "env": env}
    entries, errors = parse_mcp_config({"mcpServers": {"s": server}}, {"SHARED": "studio"})
    assert errors == []
    assert mcp_client.parse_stdio_command(entries[0].url) == ["run", *want_args]
    assert entries[0].headers == want_env


@pytest.mark.parametrize(
    "server",
    [
        {"command": "run", "args": ["${MISSING}"], "env": {"KEY": "own"}},
        {"command": "${KEY}", "env": {"KEY": "own"}},
        {"command": "run", "args": ["${KEY}${NO:-${KEY}}"], "env": {"KEY": "own"}},
        {"url": "https://a.example/mcp", "headers": {"X": "${NO:-${SHARED}}"}},
        {"command": "run", "disabled_tools": ["${KEY}"], "env": {"KEY": "own"}},
        {"command": "run", "args": ["${KEY}"], "env": {"KEY": "${MISSING}"}},
        {"command": "run", "args": ["${KEY}"], "env": {"KEY": "${KEY}"}},
        {"command": "run", "args": ["${env:KEY}"], "env": {"KEY": "own"}},
        {"command": "run", "args": ["${KEY}", "${input:ask}"], "env": {"KEY": "own"}},
        {"command": "run", "args": ["${userHome}"], "env": {"userHome": "own"}},
        {"url": "https://a.example/mcp", "headers": {"X": "${KEY}"}, "env": {"KEY": "own"}},
    ],
)
def test_a_reference_nobody_can_fill_is_still_refused(server):
    entries, errors = parse_mcp_config({"mcpServers": {"s": server}}, {"SHARED": "studio"})
    assert entries == [] and len(errors) == 1


def test_an_sse_server_without_an_sse_address_is_imported():
    server = {"type": "sse", "url": "https://example.com/custom"}
    entries, errors = parse_mcp_config({"servers": {"legacy": server}})
    assert [entry.url for entry in entries] == ["https://example.com/custom"] and not errors


def test_servers_alias_key():
    cfg = {"servers": {"fs": {"command": "node", "args": ["x.js"]}}}
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert len(entries) == 1


def test_env_and_args_values_coerced_to_str():
    cfg = {"mcpServers": {"fs": {"command": "node", "args": [8080], "env": {"PORT": 8080}}}}
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert entries[0].headers == {"PORT": "8080"}
    assert mcp_client.parse_stdio_command(entries[0].url) == ["node", "8080"]


def test_args_optional():
    cfg = {"mcpServers": {"sqlite": {"command": "mcp-server-sqlite"}}}
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert entries[0].url == "mcp-server-sqlite"
    assert entries[0].headers is None


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_one_string_command_is_split_like_cursor(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    cfg = {"mcpServers": {"playwright": {"command": "npx @playwright/mcp@latest"}}}
    entries, errors = parse_mcp_config(cfg)
    assert errors == []
    assert mcp_client.parse_stdio_command(entries[0].url) == ["npx", "@playwright/mcp@latest"]


def test_one_string_command_keeps_an_existing_path_with_spaces(tmp_path):
    server = tmp_path / "my tools" / "server"
    server.parent.mkdir()
    server.write_text("")
    entries, errors = parse_mcp_config({"mcpServers": {"s": {"command": str(server)}}})
    assert errors == []
    assert mcp_client.parse_stdio_command(entries[0].url) == [str(server)]


def test_one_string_command_keeps_a_spaced_program_on_the_servers_path(tmp_path, monkeypatch):
    name = "my mcp.exe" if sys.platform == "win32" else "my mcp"
    (tmp_path / name).write_text("")
    (tmp_path / name).chmod(0o755)
    server = {"command": name, "env": {"PATH": str(tmp_path)}}
    entries, errors = parse_mcp_config({"mcpServers": {"s": server}})
    assert errors == []
    assert mcp_client.parse_stdio_command(entries[0].url) == [name]
    monkeypatch.setenv("PATH", str(tmp_path))
    entries, _ = parse_mcp_config({"mcpServers": {"s": {"command": name}}})
    assert mcp_client.parse_stdio_command(entries[0].url) == [name]


def test_bad_entry_does_not_sink_batch():
    cfg = {
        "mcpServers": {
            "good": {"command": "node", "args": ["x.js"]},
            "both": {"command": "node", "url": "https://x/mcp"},
            "neither": {"name": "oops"},
            "bad_args": {"command": "node", "args": "x.js"},
            "bad_env": {"command": "node", "env": ["NOT", "A", "DICT"]},
        }
    }
    entries, errors = parse_mcp_config(cfg)
    assert {e.display_name for e in entries} == {"good"}
    assert len(errors) == 4


def test_not_a_dict():
    entries, errors = parse_mcp_config([])
    assert entries == []
    assert len(errors) == 1


def test_missing_servers_key():
    entries, errors = parse_mcp_config({"foo": {}})
    assert entries == []
    assert len(errors) == 1


def test_servers_alias_error_names_actual_key():
    entries, errors = parse_mcp_config({"servers": []})
    assert entries == []
    assert errors == ["'servers' must be an object mapping name -> server."]


def test_import_route_creates_and_dedups(tmp_path, monkeypatch):
    import asyncio

    from models.mcp_servers import McpServerImportRequest
    import routes.mcp_servers as routes_mcp

    _reset_db(tmp_path, monkeypatch)
    _enable(monkeypatch)
    cfg = {
        "mcpServers": {
            "fs": {
                "command": "npx",
                "args": ["-y", "server", "/tmp"],
                "env": {"API_KEY": "sk"},
            },
            "remote": {"url": "https://example.com/mcp"},
            "oauth": {
                "type": "http",
                "url": "https://auth.example.com/mcp",
                "oauth": {"clientId": "client"},
            },
            "disabled": {
                "url": "https://disabled.example.com/mcp",
                "disabled": True,
            },
        }
    }
    res = asyncio.run(
        routes_mcp.import_mcp_servers(McpServerImportRequest(config = cfg), current_subject = "u")
    )
    assert res.errors == []
    assert res.skipped == []
    assert {c.display_name for c in res.created} == {"fs", "remote", "oauth", "disabled"}
    fs = next(c for c in res.created if c.display_name == "fs")
    assert fs.headers == {"API_KEY": "sk"}
    assert fs.use_oauth is False
    assert fs.is_enabled is True
    oauth = next(c for c in res.created if c.display_name == "oauth")
    assert oauth.use_oauth is True
    disabled = next(c for c in res.created if c.display_name == "disabled")
    assert disabled.is_enabled is False

    res2 = asyncio.run(
        routes_mcp.import_mcp_servers(McpServerImportRequest(config = cfg), current_subject = "u")
    )
    assert res2.created == []
    assert set(res2.skipped) == {"fs", "remote", "oauth", "disabled"}


def _import(
    config,
    no_credential = False,
    via_api_key = False,
):
    import asyncio

    from models.mcp_servers import McpServerImportRequest
    import routes.mcp_servers as routes_mcp

    return asyncio.run(
        routes_mcp.import_mcp_servers(
            McpServerImportRequest(config = config),
            current_subject = "u",
            no_credential = no_credential,
            via_api_key = via_api_key,
        )
    )


def _names(servers):
    return sorted(s.display_name for s in servers)


GITHUB_URL = "https://api.githubcopilot.com/mcp/"


def _bearer(token):
    return {"url": GITHUB_URL, "headers": {"Authorization": f"Bearer {token}"}}


def test_import_keeps_named_connections_sharing_a_url(tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    _enable(monkeypatch)
    cfg = {
        "mcpServers": {
            "github-work": _bearer("WORK"),
            "github-personal": _bearer("PERSONAL"),
            "github-copy": _bearer("WORK"),
            "fs-a": {"command": "npx", "args": ["server"], "env": {"ROOT": "/a"}},
            "fs-b": {"command": "npx", "args": ["server"], "env": {"ROOT": "/b"}},
        }
    }
    res = _import(cfg)
    assert _names(res.created) == ["fs-a", "fs-b", "github-personal", "github-work"]
    assert res.skipped == ["github-copy"]
    work = next(c for c in res.created if c.display_name == "github-work")
    assert work.headers == {"Authorization": ""}
    stored = mcp_servers_db.get_server(work.id)
    assert mcp_client.parse_server_headers(stored) == {"Authorization": "Bearer WORK"}

    assert _import({"mcpServers": {"github-work": _bearer("NEW")}}).skipped == ["github-work"]
    assert set(_import(cfg).skipped) == set(cfg["mcpServers"])
    assert len(mcp_servers_db.list_servers()) == 4

    respelled = {
        "mcpServers": {
            "gh-a": {"url": GITHUB_URL, "headers": {"authorization": "Bearer PERSONAL"}},
            "gh-b": {"url": GITHUB_URL, "headers": {"AUTHORIZATION": "Bearer WORK"}},
            "gh-c": _bearer("WORK "),
            "fs-c": {"command": "npx", "args": ["server"], "env": {"root": "/a"}},
        }
    }
    res = _import(respelled)
    assert _names(res.created) == ["fs-c", "gh-c"]
    assert sorted(res.skipped) == ["gh-a", "gh-b"]

    rotated_pair = {"mcpServers": {"github-work": _bearer("NEXT"), "github-next": _bearer("NEXT")}}
    assert _names(_import(rotated_pair).created) == ["github-next"]

    oauth_url = "https://mcp.example.com/mcp"
    oauth = {
        "mcpServers": {
            "oauth-a": {"url": oauth_url, "oauth": {}, "headers": {"X-Org": "a"}},
            "oauth-b": {"url": oauth_url, "oauth": {}, "headers": {"X-Org": "b"}},
            "token-c": {"url": oauth_url, "headers": {"Authorization": "Bearer C"}},
            "plain-d": {"url": oauth_url, "headers": {"X-Org": "a"}},
            "plain-e": {"url": oauth_url},
        }
    }
    res = _import(oauth)
    assert _names(res.created) == ["oauth-a", "plain-d", "plain-e", "token-c"]
    assert res.skipped == ["oauth-b"]
    later = {"mcpServers": {"oauth-d": {"url": oauth_url, "oauth": {}, "headers": {"X-Org": "d"}}}}
    assert _import(later).skipped == ["oauth-d"]

    fs_a = next(r for r in mcp_servers_db.list_servers() if r["display_name"] == "fs-a")
    mcp_servers_db.update_server(fs_a["id"], {"use_oauth": 1})
    fs_copy = {"command": "npx", "args": ["server"], "env": {"ROOT": "/a"}}
    assert _import({"mcpServers": {"fs-copy": fs_copy}}).skipped == ["fs-copy"]


def test_import_matches_hidden_headers_on_url_alone(tmp_path, monkeypatch):
    import json

    from integrations import editors

    _reset_db(tmp_path, monkeypatch)
    _import({"mcpServers": {"github-work": _bearer("WORK")}})
    guesses = {"mcpServers": {"right": _bearer("WORK"), "wrong": _bearer("NOPE")}}
    assert sorted(_import(guesses, no_credential = True).skipped) == ["right", "wrong"]
    assert sorted(_import(guesses, via_api_key = True).skipped) == ["right", "wrong"]

    fresh = {
        "mcpServers": {
            "a": {"url": "https://fresh.example/mcp", "headers": {"Authorization": "Bearer A"}},
            "b": {"url": "https://fresh.example/mcp", "headers": {"Authorization": "Bearer B"}},
        }
    }
    res = _import(fresh, no_credential = True)
    assert _names(res.created) == ["a"] and res.skipped == ["b"]

    monkeypatch.setattr(editors, "_unreal_token", lambda _path: "EDITOR")
    config = json.dumps({"port": 8000, "project_path": str(tmp_path / "Demo.uproject")})
    mcp_servers_db.create_server(
        "u" * 16, "Unreal Engine", "", builtin_id = "unreal", builtin_config_json = config
    )
    editor_url = next(row["url"] for row in mcp_servers_db.list_servers() if row.get("builtin_id"))
    editor_guesses = {
        "mcpServers": {
            "ue-right": {"url": editor_url, "headers": {"X-MCP-Capability-Token": "EDITOR"}},
            "ue-wrong": {"url": editor_url, "headers": {"X-MCP-Capability-Token": "NOPE"}},
        }
    }
    assert sorted(_import(editor_guesses).skipped) == ["ue-right", "ue-wrong"]


def test_import_route_gates_stdio_when_disabled(tmp_path, monkeypatch):
    import asyncio

    from models.mcp_servers import McpServerImportRequest
    import routes.mcp_servers as routes_mcp

    _reset_db(tmp_path, monkeypatch)
    _disable(monkeypatch)
    cfg = {
        "mcpServers": {
            "fs": {"command": "npx", "args": ["server"]},
            "remote": {"url": "https://example.com/mcp"},
        }
    }
    res = asyncio.run(
        routes_mcp.import_mcp_servers(McpServerImportRequest(config = cfg), current_subject = "u")
    )
    assert {c.display_name for c in res.created} == {"remote"}
    assert any("fs" in err for err in res.errors)
    assert len(mcp_servers_db.list_servers()) == 1


@pytest.mark.parametrize(
    "resource", ["relative", "#empty", "https://host/#frag", "https://u@host", 1]
)
def test_invalid_oauth_resource_is_reported_per_entry(resource):
    entries, errors = parse_mcp_config(
        {
            "mcpServers": {
                "bad": {"url": "https://service.test", "oauth": {"oauth_resource": resource}},
                "good": {"url": "https://other.test"},
            }
        }
    )
    assert [entry.display_name for entry in entries] == ["good"]
    assert errors == ["bad: invalid OAuth resource."]


def test_codex_token_headers_take_precedence_over_oauth_settings():
    from core.inference import mcp_local_configs

    config = """
    [mcp_servers.first]
    url = "https://first.example/mcp"
    scopes = ["ledger.read"]
    http_headers = { " Authorization " = "Bearer example" }

    [mcp_servers.second]
    url = "https://second.example/mcp"
    oauth_resource = "https://ledger.example"
    env_http_headers = { "X-API-Key " = "LEDGER_TOKEN" }

    [mcp_servers.good]
    url = "https://good.example/mcp"
    scopes = ["ledger.read"]
    http_headers = { "X-Team" = "north" }
    """
    warnings = []
    entries = {
        info["name"]: entry
        for info, entry in mcp_local_configs.discover(
            {"LEDGER_TOKEN": "example"}, warnings, {"codex": config}
        )
    }
    assert warnings == [] and set(entries) == {"first", "second", "good"}
    for name in ("first", "second"):
        assert not entries[name].use_oauth
        assert entries[name].scopes is None and entries[name].oauth_resource is None
    assert entries["good"].use_oauth and entries["good"].scopes == ["ledger.read"]
    assert entries["good"].headers == {"X-Team": "north"}


def test_codex_env_vars_are_resolved_for_each_import_scan():
    from core.inference import mcp_local_configs

    config = """
    [mcp_servers.inherited]
    command = "node"
    env_vars = ["IMPORT_MARKER", { name = "IMPORT_OTHER", source = "local" }, "IMPORT_EMPTY", "IMPORT_ABSENT", "IMPORT_OVERRIDE", "OPENAI_IDENTITY_TOKEN_FILE"]
    env = { IMPORT_OVERRIDE = "configured" }

    [mcp_servers.remote_source]
    command = "node"
    env_vars = [{ name = "IMPORT_MARKER", source = "remote" }]
    """
    env = {
        "IMPORT_MARKER": "first",
        "IMPORT_OTHER": "literal ${value}",
        "IMPORT_EMPTY": "",
        "IMPORT_OVERRIDE": "inherited",
        "IMPORT_UNLISTED": "private",
        "OPENAI_IDENTITY_TOKEN_FILE": "synthetic internal credential path",
    }

    def scan():
        warnings = []
        rows = list(mcp_local_configs.discover(env, warnings, {"codex": config}))
        assert len(rows) == 1 and rows[0][0]["name"] == "inherited"
        assert len(warnings) == 1 and "remote_source" in warnings[0]
        return rows[0]

    info, entry = scan()
    assert entry.headers == {
        "IMPORT_MARKER": "first",
        "IMPORT_OTHER": "literal ${value}",
        "IMPORT_EMPTY": "",
        "IMPORT_OVERRIDE": "configured",
    }
    assert "first" not in str(info) and "private" not in str(info)
    env["IMPORT_MARKER"] = "second"
    changed, entry = scan()
    assert entry.headers["IMPORT_MARKER"] == "second"
    assert changed["revision"] != info["revision"]


@pytest.mark.parametrize("name,filled", [("IMPORT_MARKER", True), ("IMPORT_ABSENT", False)])
def test_env_vars_mark_a_server_filled_from_this_computer(name, filled):
    spec = {"command": "node", "env_vars": [name]}
    entries, errors = parse_mcp_config({"mcpServers": {"server": spec}}, {"IMPORT_MARKER": "set"})
    assert errors == [] and entries[0].from_env is filled


def test_env_vars_need_a_local_environment():
    spec = {"command": "node", "env_vars": ["IMPORT_MARKER"]}
    entries, errors = parse_mcp_config({"mcpServers": {"server": spec}})
    assert entries == [] and errors == ["server: 'env_vars' requires a local stdio import."]


@pytest.mark.parametrize("names", ["IMPORT_MARKER", [None], [""], ["X=Y"], [" X"], ["\x00"]])
def test_env_vars_reject_invalid_names(names):
    spec = {"command": "node", "env_vars": names}
    entries, errors = parse_mcp_config({"mcpServers": {"server": spec}}, {})
    assert entries == [] and errors == [
        "server: 'env_vars' must be a list of environment variable names."
    ]


@pytest.mark.skipif(os.name != "nt", reason = "Windows environment names are case-insensitive")
def test_env_vars_preserve_windows_case_insensitive_overrides():
    spec = {"command": "node", "env_vars": ["marker", "other"], "env": {"Marker": "explicit"}}
    entries, errors = parse_mcp_config(
        {"mcpServers": {"server": spec}}, {"MARKER": "inherited", "OTHER": "present"}
    )
    assert errors == [] and entries[0].headers == {"Marker": "explicit", "OTHER": "present"}


@pytest.mark.parametrize(
    "config,expected",
    [
        ({"mcpServers": {"w": {"serverUrl": "https://w.example/mcp"}}}, "https://w.example/mcp"),
        ({"mcpServers": {"g": {"httpUrl": "https://g.example/mcp"}}}, "https://g.example/mcp"),
        ({"context_servers": {"z": {"command": "zed-mcp", "args": []}}}, "zed-mcp"),
        ({"mcp": {"o": {"type": "local", "command": ["op", "--x"]}}}, "op --x"),
        ({"mcp": {"servers": {"v": {"url": "https://v.example/mcp"}}}}, "https://v.example/mcp"),
        ({"bare": {"url": "https://b.example/mcp", "timeout": 60}}, "https://b.example/mcp"),
    ],
)
def test_other_apps_spellings_are_read(config, expected):
    entries, errors = parse_mcp_config(config)
    assert errors == [] and [entry.url for entry in entries] == [expected]


def test_a_value_vs_code_would_ask_for_waits_switched_off():
    spec = {"command": "node", "env": {"KEY": "${input:key}", "DEBUG": True}}
    entry = parse_mcp_config({"servers": {"v": spec}})[0][0]
    assert entry.headers == {"KEY": "", "DEBUG": "true"}
    assert (entry.missing, entry.is_enabled) == (["KEY"], False)


def test_the_folder_a_server_runs_in_is_kept(tmp_path):
    from core.inference import mcp_client

    spec = {"command": "node", "cwd": str(tmp_path)}
    entry = parse_mcp_config({"mcpServers": {"here": spec}})[0][0]
    assert mcp_client._stdio_folder(entry.headers) == str(tmp_path)
    with pytest.raises(ValueError, match = "does not exist"):
        mcp_client._stdio_folder({mcp_client.STDIO_FOLDER_VARIABLE: str(tmp_path / "gone")})


def test_reimporting_a_rotated_key_says_so_and_can_replace_it(tmp_path, monkeypatch):
    import asyncio

    from models.mcp_servers import McpServerImportRequest
    from routes.mcp_servers import import_mcp_servers
    from storage import mcp_servers_db as db

    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    for token, replace, changed in (("old", False, []), ("new", False, ["gh"]), ("new", True, [])):
        config = {"mcpServers": {"gh": _bearer(token)}}
        request = McpServerImportRequest(config = config, replace = replace)
        result = asyncio.run(import_mcp_servers(request, current_subject = "u"))
        assert result.changed == changed
    assert result.updated == ["gh"] and "new" in db.list_servers()[0]["headers_json"]
