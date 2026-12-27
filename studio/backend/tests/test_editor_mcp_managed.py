# SPDX-License-Identifier: AGPL-3.0-only

import json
import socket
import subprocess
import sys
import textwrap
import threading
import time
import types
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from integrations import editors
from integrations.blender import service as blender
from models.mcp_servers import (
    EditorSettings,
    EditorSetup,
    EditorTest,
    McpServerProbeResult,
    McpUiToolCallRequest,
)
from routes import mcp_servers as routes
from storage import mcp_servers_db as db

TOKEN = "ab" * 32

_SERVER = """
import sys, uvicorn
from fastmcp import FastMCP
from starlette.responses import JSONResponse

port, token, instances = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
mcp = FastMCP("editor")


@mcp.tool()
def create_node(name: str) -> str:
    return "created " + name


@mcp.custom_route("/api/instances", methods = ["GET"])
async def listed(_):
    return JSONResponse({"success": True, "instances": [{"project": "Demo"}] * instances})


app = mcp.http_app(path = "/mcp")


class RequireToken:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        sent = dict(scope.get("headers") or []).get(b"x-mcp-capability-token", b"").decode()
        if scope["type"] == "http" and token != "-" and sent != token:
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b"Invalid capability token"})
            return
        await self.inner(scope, receive, send)


uvicorn.run(RequireToken(app), host = "127.0.0.1", port = port, log_level = "warning")
"""


@pytest.fixture(autouse = True)
def managed_policy(monkeypatch):
    for module in (routes, editors, blender):
        monkeypatch.setattr(module, "stdio_mcp_enabled", lambda: True)
    from core.inference import tools
    from core.inference.mcp_client import invalidate_tool_cache

    monkeypatch.setattr(tools, "stdio_mcp_enabled", lambda: True)
    invalidate_tool_cache()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def editor_server(tmp_path):
    pytest.importorskip("uvicorn")
    started = []

    def start(token = "-", instances = 1) -> int:
        port = _free_port()
        script = tmp_path / "editor_server.py"
        script.write_text(textwrap.dedent(_SERVER), encoding = "utf-8")
        proc = subprocess.Popen([sys.executable, str(script), str(port), token, str(instances)])
        started.append(proc)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    return port
            time.sleep(0.1)
        raise RuntimeError("editor server did not start")

    yield start
    for proc in started:
        proc.terminate()
        proc.wait(timeout = 10)


def test_catalog_keeps_blender_first_and_writes_nothing():
    items = routes.list_builtins()
    assert [item.builtin_id for item in items] == [
        "blender",
        "unity",
        "unreal",
        "godot",
        "figma",
        "roblox",
    ]
    assert items[0].port == 9876 and items[0].min_blender_version
    assert [item.port for item in items[1:]] == [8080, 8000, 9080, 3845, 0]
    assert all(item.server_id is None and not item.is_enabled for item in items)
    assert db.list_servers() == []
    for auth in ({"via_api_key": True}, {"no_credential": True}):
        assert not any(item.available for item in routes.list_builtins(**auth))
    for fields in ({"port": "8080"}, {"port": 0}, {"project_path": "a\0b"}, {"command": "sh"}):
        with pytest.raises(ValidationError):
            EditorSettings(**fields)


@pytest.mark.asyncio
async def test_unknown_editor_and_missing_consent_have_no_side_effects(monkeypatch):
    probe = AsyncMock()
    monkeypatch.setattr(editors, "probe", probe)
    with pytest.raises(HTTPException) as unknown:
        await routes.setup_editor("photoshop", EditorSetup(is_enabled = True, consent = True))
    assert unknown.value.status_code == 404
    with pytest.raises(HTTPException, match = "consent"):
        await routes.setup_editor("unity", EditorSetup(is_enabled = True))
    with pytest.raises(HTTPException, match = "consent"):
        await routes.test_editor("godot", EditorTest())
    for auth in ({"via_api_key": True}, {"no_credential": True}):
        with pytest.raises(HTTPException):
            await routes.setup_editor("unity", EditorSetup(is_enabled = False), **auth)
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    with pytest.raises(HTTPException):
        await routes.test_editor("unity", EditorTest(consent = True))
    assert db.list_servers() == []
    probe.assert_not_called()


@pytest.mark.asyncio
async def test_enable_is_idempotent_and_failures_leave_it_disabled(monkeypatch):
    probe = AsyncMock(return_value = McpServerProbeResult(ok = False, error = "Godot is not answering."))
    monkeypatch.setattr(editors, "probe", probe)
    with pytest.raises(HTTPException, match = "not answering"):
        await routes.setup_editor("godot", EditorSetup(is_enabled = True, consent = True, port = 9090))
    row = db.list_servers()[0]
    assert row["builtin_id"] == "godot" and not row["is_enabled"]
    assert row["url"] == "http://127.0.0.1:9090/mcp" and row["headers_json"] is None
    probe.return_value = McpServerProbeResult(ok = True, tool_count = 2)
    first = await routes.setup_editor("godot", EditorSetup(is_enabled = True, port = 9090))
    again = await routes.setup_editor("godot", EditorSetup(is_enabled = True, port = 9090))
    assert first.server_id == again.server_id == row["id"] and again.is_enabled
    assert len(db.list_servers()) == 1
    with db.get_connection() as conn:
        raw = dict(conn.execute("SELECT * FROM mcp_servers").fetchone())
    assert raw["url"] == "" and json.loads(raw["builtin_config_json"])["consent"] is True
    with pytest.raises(HTTPException):
        await routes.delete_mcp_server(row["id"])
    await routes.update_mcp_server(row["id"], routes.McpServerUpdate(is_enabled = False))
    assert not db.get_server(row["id"])["is_enabled"]


def test_unreal_token_is_read_from_the_project_on_every_resolve(tmp_path):
    project = tmp_path / "Demo"
    (project / "Saved" / "MCP").mkdir(parents = True)
    config = json.dumps({"port": 3000, "project_path": str(project / "Demo.uproject")})
    db.create_server("a" * 16, "Unreal Engine", "", builtin_id = "unreal", builtin_config_json = config)
    assert db.get_server("a" * 16)["headers_json"] is None
    (project / "Saved" / "MCP" / "capability-token").write_text(TOKEN + "\n", encoding = "utf-8")
    row = db.get_server_for_tool("unreal")
    assert row["url"] == "http://127.0.0.1:3000/mcp"
    assert json.loads(row["headers_json"]) == {"X-MCP-Capability-Token": TOKEN}
    assert routes._row_to_response(row).headers == {}
    (project / "Saved" / "MCP" / "capability-token").write_text("cd" * 32, encoding = "utf-8")
    assert (
        json.loads(db.get_server("a" * 16)["headers_json"])["X-MCP-Capability-Token"] == "cd" * 32
    )


def test_editor_tools_use_their_builtin_prefix_and_follow_the_stdio_gate(monkeypatch):
    from core.inference import tools

    db.create_server(
        "b" * 16, "Unity", "", is_enabled = True, builtin_id = "unity", builtin_config_json = "{}"
    )
    server = db.list_servers()[0]
    assert tools._mcp_tool_prefix(server) == "mcp__unity__"
    assert db.get_server_for_tool("unity")["id"] == "b" * 16
    monkeypatch.setattr(tools, "stdio_mcp_enabled", lambda: False)
    assert "disabled on this host" in tools.execute_tool("mcp__unity__create_node", {"name": "x"})


@pytest.mark.asyncio
async def test_real_probe_reports_mcp_and_editor_readiness(editor_server):
    port = editor_server(instances = 0)
    result = await editors.probe("unity", EditorSettings(port = port))
    assert result.ok and result.tool_count == 1 and result.editor_ready is False
    assert "Unity" in result.editor_error
    port = editor_server(instances = 1)
    assert (await editors.probe("unity", EditorSettings(port = port))).editor_ready is True
    godot = await editors.probe("godot", EditorSettings(port = port))
    assert godot.ok and godot.editor_ready is True
    closed = await editors.probe("godot", EditorSettings(port = _free_port()))
    assert not closed.ok and "Godot" in closed.error


@pytest.mark.asyncio
async def test_real_unreal_probe_uses_epic_plugin_or_the_enginewire_token(editor_server, tmp_path):
    official = editor_server()
    epic = await editors.probe("unreal", EditorSettings(port = official))
    assert epic.ok and epic.tool_count == 1 and epic.editor_ready is True
    port = editor_server(token = TOKEN)
    assert not (await editors.probe("unreal", EditorSettings(port = port))).ok
    absent = await editors.probe("unreal", EditorSettings(port = port, project_path = str(tmp_path)))
    assert not absent.ok and "capability token" in absent.error
    (tmp_path / "Saved" / "MCP").mkdir(parents = True)
    (tmp_path / "Saved" / "MCP" / "capability-token").write_text("cd" * 32, encoding = "utf-8")
    wrong = await editors.probe("unreal", EditorSettings(port = port, project_path = str(tmp_path)))
    assert not wrong.ok
    (tmp_path / "Saved" / "MCP" / "capability-token").write_text(TOKEN, encoding = "utf-8")
    ok = await editors.probe("unreal", EditorSettings(port = port, project_path = str(tmp_path)))
    assert ok.ok and ok.tool_count == 1 and ok.editor_ready is True


@pytest.mark.asyncio
@pytest.mark.parametrize("via_api_key, stdio_on", [(True, True), (False, False)])
async def test_mcp_app_tool_calls_on_editor_rows_follow_the_stdio_gate(
    monkeypatch, via_api_key, stdio_on
):
    db.create_server(
        "d" * 16, "Unity", "", is_enabled = True, builtin_id = "unity", builtin_config_json = "{}"
    )
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: stdio_on)
    monkeypatch.setattr(routes, "_warm_tool_cache", AsyncMock())
    from core.inference import tools

    monkeypatch.setattr(tools, "mcp_tool_definition", lambda sid, name: {"name": name})
    call = Mock(
        return_value = {"content": [], "structured_content": None, "is_error": False, "meta": None}
    )
    monkeypatch.setattr(routes, "call_tool_structured_sync", call)
    payload = McpUiToolCallRequest(
        tool_name = "execute_code", arguments = {"code": "x"}, permission_mode = "full"
    )
    with pytest.raises(HTTPException):
        await routes.call_mcp_ui_tool("d" * 16, payload, via_api_key = via_api_key)
    call.assert_not_called()


@pytest.mark.asyncio
async def test_loopback_editors_ignore_proxy_environment(editor_server, monkeypatch):
    port = editor_server()
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.setenv(name, f"http://127.0.0.1:{_free_port()}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising = False)
    result = await editors.probe("godot", EditorSettings(port = port))
    assert result.ok and result.tool_count == 1


def test_unreadable_unreal_token_does_not_break_the_server_list(tmp_path):
    (tmp_path / "Saved" / "MCP").mkdir(parents = True)
    (tmp_path / "Saved" / "MCP" / "capability-token").write_bytes(b"\xff\xfe\x00bad")
    config = json.dumps({"project_path": str(tmp_path)})
    db.create_server("c" * 16, "Unreal Engine", "", builtin_id = "unreal", builtin_config_json = config)
    assert db.list_servers()[0]["headers_json"] is None


@pytest.fixture
def fresh_install_cache(monkeypatch, tmp_path):
    from integrations import installed

    installed._cache.clear()
    monkeypatch.setattr(installed, "_connected", set())
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # expanduser("~") reads this on Windows
    monkeypatch.setattr(installed.shutil, "which", lambda name: None)
    monkeypatch.setattr(installed.sys, "platform", "linux")
    yield installed
    installed._cache.clear()


def test_install_hint_finds_editors_and_fails_open(fresh_install_cache, tmp_path, monkeypatch):
    installed = fresh_install_cache
    monkeypatch.setattr(installed, "_any", lambda patterns: False)
    assert installed.is_installed("unity") is False
    (tmp_path / "Unity" / "Hub" / "Editor" / "6000.2.1f1").mkdir(parents = True)
    installed._cache.clear()
    assert installed.is_installed("unity") is True
    blender = tmp_path / "blender"
    blender.write_text("", encoding = "utf-8")
    assert installed.is_installed("blender") is False
    assert installed.is_installed("blender", str(blender)) is True
    monkeypatch.setattr(installed, "_detect", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    installed._cache.clear()
    assert installed.is_installed("godot") is None


def test_install_hint_finds_unpacked_linux_downloads(fresh_install_cache, tmp_path):
    installed = fresh_install_cache
    assert installed.is_installed("blender") is False and installed.is_installed("godot") is False
    (tmp_path / "blender-5.3.0-linux-x64").mkdir()
    (tmp_path / "blender-5.3.0-linux-x64" / "blender").write_text("", encoding = "utf-8")
    (tmp_path / "Godot_v4.7.2-stable_linux.x86_64").write_text("", encoding = "utf-8")
    installed._cache.clear()
    assert installed.is_installed("blender") is True and installed.is_installed("godot") is True


def test_a_connected_editor_counts_as_installed(fresh_install_cache):
    installed = fresh_install_cache
    assert installed.is_installed("godot") is False
    installed.note_connected("godot")
    assert installed.is_installed("godot") is True
    assert installed.is_installed("unity") is False


@pytest.mark.asyncio
async def test_editor_that_refuses_the_connection_says_so(fresh_install_cache, monkeypatch):
    from types import SimpleNamespace

    class Refused(Exception):
        response = SimpleNamespace(status_code = 401)

    async def refuse(*args, **kwargs):
        try:
            raise Refused("401 Unauthorized")
        except Refused as exc:
            raise RuntimeError("Client failed to connect") from exc

    monkeypatch.setattr(editors, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setattr(editors, "list_tools_async", refuse)
    result = await editors.probe("godot", EditorSettings(port = 9080))
    assert (
        not result.ok
        and "refused the connection (HTTP 401)" in result.error
        and "token" in result.error
    )

    async def answer(*args, **kwargs):
        return [{"name": "get_scene_tree"}]

    monkeypatch.setattr(editors, "list_tools_async", answer)
    assert (await editors.probe("godot", EditorSettings(port = 9080))).ok
    assert fresh_install_cache.is_installed("godot") is True


@pytest.mark.parametrize(
    "platform, settings_dir",
    [("linux", ".config/Epic"), ("darwin", "Library/Application Support/Epic")],
)
def test_unreal_hint_reads_the_engine_registry(
    fresh_install_cache, tmp_path, monkeypatch, platform, settings_dir
):
    installed = fresh_install_cache
    monkeypatch.setattr(installed.sys, "platform", platform)
    monkeypatch.setattr(installed, "_any", lambda patterns: False)
    ini = tmp_path / settings_dir / "UnrealEngine" / "Install.ini"
    ini.parent.mkdir(parents = True)
    engine = tmp_path / "src" / "UnrealEngine"

    def unreal_found(content: bytes) -> bool:
        ini.write_bytes(content)
        installed._cache.clear()
        return installed.is_installed("unreal")

    entry = f"[Installations]\n{{673FCAE7-FBB2-458F-9D7C-ED83D92881D3}}={engine}\n"
    assert unreal_found(entry.encode()) is False  # stale entry: the engine was deleted
    (engine / "Engine").mkdir(parents = True)
    assert unreal_found(entry.encode()) is True
    assert (
        unreal_found(entry.replace("\n", "\r\n").encode("utf-16")) is True
    )  # non-ASCII installs are saved as UTF-16
    assert unreal_found(f"[Other]\nX={engine}\n[Installations]\n".encode()) is False


def test_an_unreadable_registry_entry_does_not_hide_an_engine_found_elsewhere(
    fresh_install_cache, tmp_path, monkeypatch
):
    installed = fresh_install_cache
    monkeypatch.setattr(installed.sys, "platform", "linux")
    monkeypatch.setattr(installed, "_epic_launcher_has_unreal", lambda: False)
    monkeypatch.setattr(installed, "_any", lambda patterns: True)
    ini = tmp_path / ".config/Epic/UnrealEngine/Install.ini"
    ini.parent.mkdir(parents = True)
    ini.write_text("[Installations]\nX=/mnt/locked/UnrealEngine\n")
    monkeypatch.setattr(
        installed.Path, "expanduser", lambda self: tmp_path / str(self).replace("~/", "")
    )
    real_is_dir = installed.Path.is_dir

    def is_dir(self):
        if "locked" in str(self):
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(installed.Path, "is_dir", is_dir)
    assert installed.is_installed("unreal") is True


def test_unreal_hint_reads_the_windows_engine_registry(fresh_install_cache, tmp_path, monkeypatch):
    installed = fresh_install_cache
    monkeypatch.setattr(installed.sys, "platform", "win32")
    monkeypatch.setattr(installed, "_any", lambda patterns: False)
    monkeypatch.setattr(installed, "_epic_launcher_has_unreal", lambda: False)
    engine = tmp_path / "src" / "UnrealEngine"
    builds: dict = {}

    class _Key:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def open_key(hive, path):
        assert (hive, path) == ("HKCU", r"Software\Epic Games\Unreal Engine\Builds")
        if builds is None:
            raise FileNotFoundError(path)
        return _Key()

    def enum_value(_key, index):
        items = list(builds.items())
        if index >= len(items):
            raise OSError("no more data")
        return items[index][0], items[index][1], 1

    monkeypatch.setitem(
        sys.modules,
        "winreg",
        types.SimpleNamespace(HKEY_CURRENT_USER = "HKCU", OpenKey = open_key, EnumValue = enum_value),
    )

    def unreal_found() -> bool:
        installed._cache.clear()
        return installed.is_installed("unreal")

    assert unreal_found() is False
    builds["{673FCAE7-FBB2-458F-9D7C-ED83D92881D3}"] = str(engine)
    assert unreal_found() is False
    (engine / "Engine").mkdir(parents = True)
    assert unreal_found() is True
    builds = None
    assert unreal_found() is False


def test_catalog_reports_install_state(fresh_install_cache, monkeypatch):
    installed = fresh_install_cache
    monkeypatch.setattr(installed, "_detect", lambda builtin_id, path: builtin_id == "godot")
    items = {item.builtin_id: item.installed for item in routes.list_builtins()}
    assert items == {
        "blender": False,
        "unity": False,
        "unreal": False,
        "godot": True,
        "figma": False,
        "roblox": False,
    }


def test_catalog_looks_up_only_the_app_being_set_up(fresh_install_cache, monkeypatch):
    installed = fresh_install_cache
    looked_up = []
    monkeypatch.setattr(
        installed, "_detect", lambda builtin_id, path: looked_up.append(builtin_id) or False
    )
    items = {item.builtin_id: item.installed for item in routes.list_builtins(detect = "unreal")}
    assert looked_up == ["unreal"]
    assert items["unreal"] is False and items["blender"] is None and items["godot"] is None
    looked_up.clear()
    assert all(item.installed is None for item in routes.list_builtins(detect = ""))
    assert looked_up == []


@pytest.mark.asyncio
async def test_roblox_studio_runs_its_stdio_launcher_on_windows_and_macos(monkeypatch):
    from pathlib import Path

    from core.inference import mcp_client

    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    fixture = Path(__file__).resolve().parent / "fixtures" / "mcp_argument_echo_server.py"
    monkeypatch.setattr(editors, "roblox_command", lambda: [sys.executable, str(fixture)])
    monkeypatch.setattr(editors.sys, "platform", "linux")
    item = editors.catalog_item("roblox")
    assert not item.available and "Windows and macOS" in item.unavailable_reason
    assert not (await editors.probe("roblox", EditorSettings())).ok
    monkeypatch.setattr(editors.sys, "platform", "darwin")
    assert editors.catalog_item("roblox").available
    row = editors.resolve_server({"builtin_id": "roblox", "builtin_config_json": "{}"})
    assert mcp_client.parse_stdio_command(row["url"]) == [sys.executable, str(fixture)]
    assert row["headers_json"] is None
    result = await editors.probe("roblox", EditorSettings())
    assert result.ok and result.tool_count >= 1


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.platform != "win32",
    reason = "runs Roblox's real cmd.exe /c %LOCALAPPDATA%\\Roblox\\mcp.bat launch",
)
async def test_roblox_studio_launches_its_batch_file_on_windows(monkeypatch, tmp_path):
    from pathlib import Path

    from core.inference import mcp_client

    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    fixture = Path(__file__).resolve().parent / "fixtures" / "mcp_argument_echo_server.py"
    local = tmp_path / "App Data"
    (local / "Roblox").mkdir(parents = True)
    (local / "Roblox" / "mcp.bat").write_text(
        f'@echo off\r\n"{sys.executable}" "{fixture}"\r\n', encoding = "utf-8"
    )
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    assert editors.catalog_item("roblox").available
    row = editors.resolve_server({"builtin_id": "roblox", "builtin_config_json": "{}"})
    assert mcp_client.parse_stdio_command(row["url"]) == [
        "cmd.exe",
        "/c",
        str(local / "Roblox" / "mcp.bat"),
    ]
    result = await editors.probe("roblox", EditorSettings())
    assert result.ok and result.tool_count >= 1


def test_figma_row_points_at_the_desktop_server():
    row = editors.resolve_server({"builtin_id": "figma", "builtin_config_json": "{}"})
    assert row["url"] == "http://127.0.0.1:3845/mcp"


@pytest.mark.asyncio
async def test_hosted_unreal_requires_owner_consent_and_uses_only_its_native_scene_tools(
    monkeypatch,
):
    from dataclasses import replace

    from core.inference import tools
    from integrations.unreal import hosted
    from utils.account_context import OWNER, arun_as

    monkeypatch.setenv("UNSLOTH_STUDIO_HOSTED_UNREAL_MCP", "1")
    private_route = "/mcp-" + ("a" * 48)
    monkeypatch.setenv(hosted.ROUTE_ENV, private_route)
    monkeypatch.setattr(hosted, "loopback_bind_active", lambda: True)
    monkeypatch.setattr(hosted, "tunnel_connector_active", lambda: True)
    monkeypatch.setattr(hosted, "get_tool_policy", lambda: True)
    for module in (routes, editors, tools):
        monkeypatch.setattr(module, "stdio_mcp_enabled", lambda: False)
    native = Mock(return_value = '{"returnValue":"unsloth-hosted-unreal"}')
    monkeypatch.setattr(hosted, "call_tool_sync", native)
    owner = replace(OWNER, credential_gen = "signed-in")
    setup = EditorSetup(is_enabled = True, consent = True, port = 9070, project_path = "/other/project")

    with pytest.raises(HTTPException, match = "owner session"):
        await routes.setup_editor("unreal", setup)
    with pytest.raises(HTTPException, match = "only be configured"):
        await arun_as(owner, routes.setup_editor("unreal", setup, via_api_key = True))
    with pytest.raises(HTTPException, match = "consent"):
        await arun_as(owner, routes.setup_editor("unreal", EditorSetup(is_enabled = True)))
    native.assert_not_called()

    item = await arun_as(owner, routes.setup_editor("unreal", setup))
    assert item.hosted and item.available and item.is_enabled
    assert item.port == 8000 and not item.project_path
    row = db.get_server_for_tool("unreal")
    assert row["url"] == hosted.ADDRESS and row["headers_json"] is None
    native.assert_called_once()
    assert native.call_args.args == (
        hosted.ORIGIN + private_route,
        None,
        "call_tool",
        {"toolset_name": hosted.TOOLSET, "tool_name": "connection", "arguments": {}},
    )
    assert [tool["name"] for tool in tools._catalog_tools(row)] == [
        "get_scene",
        "add_actors",
        "update_actors",
    ]
    assert not tools._mcp_server_allowed(row)


@pytest.mark.asyncio
async def test_hosted_godot_tests_only_the_operator_configured_loopback_server(monkeypatch):
    from dataclasses import replace

    from integrations.godot import hosted
    from utils.account_context import OWNER, arun_as

    monkeypatch.setenv(hosted.TOKEN_ENV, TOKEN)
    monkeypatch.setattr(hosted, "loopback_bind_active", lambda: True)
    monkeypatch.setattr(hosted, "tunnel_connector_active", lambda: True)
    monkeypatch.setattr(hosted, "get_tool_policy", lambda: True)
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    native = Mock(return_value = '{"connection":"unsloth-hosted-godot"}')
    monkeypatch.setattr(hosted, "call_tool_sync", native)
    owner = replace(OWNER, credential_gen = "signed-in")

    with pytest.raises(HTTPException, match = "owner session"):
        await routes.test_editor("godot", EditorTest(consent = True))
    native.assert_not_called()
    item = await arun_as(
        owner, routes.setup_editor("godot", EditorSetup(is_enabled = True, consent = True, port = 3000))
    )
    assert item.hosted and item.is_enabled and item.port == 9080
    native.assert_called_once()
    assert native.call_args.args == (
        hosted.ENDPOINT,
        {"Authorization": f"Bearer {TOKEN}"},
        "unsloth_chat_scene",
        {"action": "connection"},
    )
    row = db.get_server_for_tool("godot")
    assert row["url"] == hosted.ADDRESS and row["headers_json"] is None


@pytest.mark.asyncio
async def test_hosted_unity_can_use_the_operator_pinned_cli_while_stdio_is_disabled(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    from integrations.unity import hosted
    from utils.account_context import OWNER, arun_as

    cli = tmp_path / "unity"
    cli.touch(mode = 0o700)
    project = tmp_path / "project"
    (project / "Packages").mkdir(parents = True)
    (project / "Packages" / "manifest.json").write_text('{"dependencies": {}}')
    monkeypatch.setenv(hosted.CLI_ENV, str(cli))
    monkeypatch.setenv(hosted.PROJECT_ENV, str(project))
    monkeypatch.setattr(hosted, "loopback_bind_active", lambda: True)
    monkeypatch.setattr(hosted, "tunnel_connector_active", lambda: True)
    monkeypatch.setattr(hosted, "get_tool_policy", lambda: True)
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    backend = AsyncMock(return_value = '{"connection":"unsloth-hosted-unity"}')
    monkeypatch.setattr(hosted, "_invoke", backend)
    owner = replace(OWNER, credential_gen = "signed-in")

    with pytest.raises(HTTPException, match = "owner session"):
        await routes.test_editor("unity", EditorTest(consent = True))
    backend.assert_not_awaited()
    result = await arun_as(
        owner, routes.setup_editor("unity", EditorSetup(is_enabled = True, consent = True))
    )
    assert result.hosted and result.is_enabled
    backend.assert_awaited_once_with("connection", "probe", {})
    assert db.get_server_for_tool("unity")["url"] == hosted.ADDRESS


@pytest.mark.parametrize("builtin_id", ["blender", "godot", "unity", "unreal"])
def test_a_row_saved_before_hosted_mode_keeps_its_state(builtin_id, monkeypatch):
    # Rows written by older builds carry no "hosted" key; they must stay enabled and consented.
    monkeypatch.delenv("UNSLOTH_STUDIO_HOSTED_BLENDER_MCP", raising = False)
    for env in ("GODOT", "UNITY", "UNREAL"):
        monkeypatch.delenv(f"UNSLOTH_STUDIO_HOSTED_{env}_MCP_TOKEN", raising = False)
    row = {
        "id": "legacy",
        "builtin_id": builtin_id,
        "is_enabled": 1,
        "builtin_config_json": json.dumps({"port": 9876, "consent": True}),
    }
    if builtin_id == "blender":
        assert blender.enabled_for_mode(row)
        assert blender.catalog_item(row, detect = False).is_enabled
        assert not blender.catalog_item(row, detect = False).hosted
    else:
        item = editors.catalog_item(builtin_id, row, detect = False)
        assert item.is_enabled and not item.hosted
        assert routes._consented(row, hosted = False)
        assert not routes._consented(row, hosted = True)


@pytest.mark.parametrize("cancel_event", [None, threading.Event()])
def test_hosted_unity_reports_a_timed_out_tool(monkeypatch, cancel_event):
    import asyncio

    from integrations.unity import hosted

    async def stalled(*_):
        await asyncio.sleep(1)

    monkeypatch.setattr(hosted, "authorized", lambda: True)
    monkeypatch.setattr(hosted, "_invoke", stalled)
    # Python 3.10 raises asyncio.TimeoutError, which is not the builtin until 3.11.
    reply = hosted.call(
        "get_scene", {}, timeout = 0.05, cancel_event = cancel_event, thread_id = "chat-a"
    )
    assert reply == "Error: Unity tool timed out."
