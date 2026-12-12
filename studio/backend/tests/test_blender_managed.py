# SPDX-License-Identifier: AGPL-3.0-only

import json
import os
import shutil
import sqlite3
import types
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from integrations.blender import service
from models.mcp_servers import BlenderTest
from models.mcp_servers import BlenderSettings, BlenderSetup, McpServerProbeResult, McpServerUpdate
from routes import mcp_servers as routes
from storage import mcp_servers_db as db


@pytest.fixture(autouse = True)
def managed_policy(monkeypatch):
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setattr(service, "stdio_mcp_enabled", lambda: True)
    from core.inference.mcp_client import invalidate_tool_cache

    invalidate_tool_cache()


def test_catalog_is_opt_in_and_settings_are_typed(monkeypatch):
    probe = AsyncMock()
    monkeypatch.setattr(service, "probe", probe)
    item = routes.list_builtins()[0]
    assert item.server_id is None and not item.is_enabled and item.port == 9876
    assert db.list_servers() == []
    probe.assert_not_called()
    for fields in (
        {"port": True},
        {"port": "9876"},
        {"port": 0},
        {"port": 65536},
        {"blender_path": "x\0y"},
        {"command": "sh"},
    ):
        with pytest.raises(ValidationError):
            BlenderSettings(**fields)


@pytest.mark.asyncio
async def test_managed_enable_failure_retry_disable_and_portability(monkeypatch):
    probe = AsyncMock(return_value = McpServerProbeResult(ok = False, error = "Blender unavailable"))
    monkeypatch.setattr(service, "probe", probe)
    with pytest.raises(HTTPException):
        await routes.setup_blender(BlenderSetup(is_enabled = True))
    assert db.list_servers() == []
    with pytest.raises(HTTPException):
        await routes.setup_blender(BlenderSetup(is_enabled = True, consent = True, port = 9877))
    row = db.list_servers()[0]
    assert not row["is_enabled"]
    assert json.loads(row["headers_json"])["BLENDER_MCP_HOST"] == "127.0.0.1"
    with db.get_connection() as conn:
        raw = dict(conn.execute("SELECT * FROM mcp_servers").fetchone())
    assert raw["url"] == "" and raw["headers_json"] is None
    assert json.loads(raw["builtin_config_json"])["port"] == 9877
    with pytest.raises(sqlite3.IntegrityError):
        db.create_server("other", "Blender", "", builtin_id = "blender")
    probe.return_value = McpServerProbeResult(ok = True, tool_count = 3)
    enabled = await routes.setup_blender(BlenderSetup(is_enabled = True, port = 9877))
    assert enabled.server_id == row["id"] and enabled.is_enabled
    for update in (
        McpServerUpdate(is_enabled = True),
        McpServerUpdate(url = "python"),
        McpServerUpdate(headers = {"X": "y"}),
    ):
        with pytest.raises(HTTPException):
            await routes.update_mcp_server(row["id"], update)
    with pytest.raises(HTTPException):
        await routes.delete_mcp_server(row["id"])
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    await routes.update_mcp_server(row["id"], McpServerUpdate(is_enabled = False))
    assert not db.get_server(row["id"])["is_enabled"]


@pytest.mark.asyncio
async def test_managed_authorization_precedes_side_effects(monkeypatch):
    probe = AsyncMock()
    monkeypatch.setattr(service, "probe", probe)
    for auth in ({"via_api_key": True}, {"no_credential": True}):
        with pytest.raises(HTTPException):
            await routes.setup_blender(BlenderSetup(is_enabled = False), **auth)
        with pytest.raises(HTTPException):
            await routes.test_blender(BlenderSettings(), **auth)
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    with pytest.raises(HTTPException):
        await routes.test_blender(BlenderSettings())
    assert db.list_servers() == []
    probe.assert_not_called()
    saved = await routes.setup_blender(BlenderSetup(is_enabled = False, port = 9878))
    assert not saved.is_enabled and saved.port == 9878
    for auth in ({"via_api_key": True}, {"no_credential": True}):
        item = routes.list_builtins(**auth)[0]
        assert not item.available and item.server_id is None and item.port == 9876
    probe.assert_not_called()


@pytest.mark.asyncio
async def test_first_probe_requires_consent_before_setup(monkeypatch):
    probe = AsyncMock(return_value = McpServerProbeResult(ok = True))
    monkeypatch.setattr(service, "probe", probe)
    with pytest.raises(HTTPException, match = "consent"):
        await routes.test_blender(BlenderTest())
    probe.assert_not_called()
    await routes.test_blender(BlenderTest(consent = True))
    probe.assert_awaited_once()


@pytest.mark.asyncio
async def test_probe_separates_mcp_and_blender_readiness(monkeypatch):
    monkeypatch.setattr(service, "ensure_runtime", lambda: None)
    bridge = AsyncMock(side_effect = ConnectionError())
    tools = AsyncMock(return_value = [{"name": "execute_blender_code"}])
    monkeypatch.setattr(service, "_bridge_version", bridge)
    monkeypatch.setattr(service, "list_tools_async", tools)
    from core.inference import mcp_client

    result = await service.probe(BlenderSettings())
    assert result.ok and result.tool_count == 1 and result.blender_ready is False
    assert result.blender_error
    bridge.assert_awaited_with(9876)
    bridge.reset_mock()
    assert (await service.probe(BlenderSettings(), check_bridge = False)).ok
    bridge.assert_not_called()
    bridge.side_effect = None
    assert (await service.probe(BlenderSettings())).blender_ready is True
    enabled = await routes.setup_blender(BlenderSetup(is_enabled = True, consent = True))
    assert mcp_client.get_cached_tools(enabled.server_id) == tools.return_value
    mcp_client.invalidate_tool_cache(enabled.server_id)
    await routes.test_blender(BlenderSettings(port = 9877))
    assert mcp_client.get_cached_tools(enabled.server_id) is None
    await routes.test_blender(BlenderSettings())
    assert mcp_client.get_cached_tools(enabled.server_id) == tools.return_value


def test_long_blender_names_dispatch_with_approval(monkeypatch):
    from core.inference import tools
    from unittest.mock import Mock

    db.create_server("0123456789abcdef", "Blender", "", builtin_id = "blender")
    monkeypatch.setattr(tools, "stdio_mcp_enabled", lambda: True)
    call = Mock(return_value = "ok")
    monkeypatch.setattr(tools, "call_tool_sync", call)
    names = sorted(tools._BLENDER_CLI_SUMMARY_TOOLS)
    specs = tools._mcp_specs_for_server(db.list_servers()[0], [{"name": n} for n in names])
    assert len(specs) == len(names)
    for raw, spec in zip(names, specs):
        name = spec["function"]["name"]
        assert len(name) <= 64
        assert tools.is_potentially_unsafe_tool_call(name, {})
        assert tools.is_high_risk_tool_call(name, {})
        tools.execute_tool(name, {})
        assert call.call_args.kwargs["name"] == raw
        assert call.call_args.kwargs["config_check"]()
    db.update_server("0123456789abcdef", {"is_enabled": False})
    call.reset_mock()
    assert "disabled" in tools.execute_tool(specs[0]["function"]["name"], {})
    call.assert_not_called()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason = "path discovery needs POSIX ownership")
@pytest.mark.asyncio
async def test_a_connected_blender_off_path_has_its_executable_kept(monkeypatch, tmp_path):
    """An unpacked Linux tarball is not on PATH: CLI tools failed with "Blender executable not found"."""
    monkeypatch.setattr(service, "ensure_runtime", lambda: None)
    monkeypatch.setattr(
        service, "list_tools_async", AsyncMock(return_value = [{"name": "execute_blender_code"}])
    )
    executable = tmp_path / "blender-5.3.0-linux-x64" / "blender"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    executable = str(executable)
    monkeypatch.setattr(service, "_bridge_version", AsyncMock(return_value = executable))
    monkeypatch.setattr(service.shutil, "which", lambda name: None)
    from integrations import installed

    monkeypatch.setattr(installed, "_connected", set())
    await routes.setup_blender(BlenderSetup(is_enabled = False, consent = True))
    result = await routes.test_blender(BlenderTest())
    assert result.blender_ready and result.blender_path == executable
    row = db.list_servers()[0]
    assert service.settings_for(row).blender_path == executable
    assert json.loads(service.resolve_server(row)["headers_json"])["BLENDER_PATH"] == executable
    assert installed.is_installed("blender") is True
    again = await routes.test_blender(BlenderTest(blender_path = executable))
    assert again.blender_path is None  # configured now: nothing to report
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/blender")
    assert (
        await service.probe(service.BlenderSettings())
    ).blender_path is None  # on PATH: "blender" works


@pytest.mark.skipif(not hasattr(os, "getuid"), reason = "POSIX file ownership")
@pytest.mark.parametrize(
    "case",
    ["world_writable", "not_blender", "missing", "relative", "link_to_other", "writable_parent"],
)
def test_a_reported_executable_that_could_be_planted_is_not_kept(tmp_path, case):
    folder = tmp_path / "dir"
    folder.mkdir()
    path = folder / ("tool" if case == "not_blender" else "blender")
    if case == "link_to_other":
        path.symlink_to(shutil.which("true") or "/bin/true")  # root-owned target, swappable link
    elif case != "missing":
        path.write_text("#!/bin/sh\n")
        path.chmod(0o777 if case == "world_writable" else 0o755)
    if case == "writable_parent":
        folder.chmod(0o777)
    reported = "blender" if case == "relative" else str(path)
    assert service._own_blender(reported) is None


@pytest.mark.skipif(not hasattr(os, "getuid"), reason = "POSIX file ownership")
def test_a_kept_executable_is_its_canonical_path(tmp_path):
    real = tmp_path / "blender-5.3.0-linux-x64" / "blender"
    real.parent.mkdir()
    real.write_text("#!/bin/sh\n")
    real.chmod(0o755)
    link = tmp_path / "blender"
    link.symlink_to(real)
    assert service._own_blender(str(real)) == os.path.realpath(real)
    assert service._own_blender(str(link)) == os.path.realpath(real)


@pytest.mark.skipif(not hasattr(os, "getuid"), reason = "POSIX file ownership")
@pytest.mark.parametrize("private", [True, False])
def test_group_write_is_trusted_only_for_a_private_group(monkeypatch, tmp_path, private):
    real = tmp_path / "blender"
    real.write_text("#!/bin/sh\n")
    real.chmod(0o775)  # umask 002
    monkeypatch.setattr(service, "_private_group", lambda gid: private)
    assert (service._own_blender(str(real)) is not None) is private


@pytest.mark.skipif(not hasattr(os, "getuid"), reason = "POSIX groups")
def test_a_shared_primary_group_is_not_private(monkeypatch):
    import grp, pwd  # noqa: E401

    me = pwd.getpwuid(os.getuid())
    service._private_group.cache_clear()
    monkeypatch.setattr(grp, "getgrgid", lambda gid: types.SimpleNamespace(gr_mem = []))
    monkeypatch.setattr(
        pwd, "getpwall", lambda: [me, types.SimpleNamespace(pw_gid = 20, pw_uid = me.pw_uid + 1)]
    )
    try:
        assert service._private_group(20) is False  # another user's primary group too (macOS staff)
        assert service._private_group(999999) is True
    finally:
        service._private_group.cache_clear()


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "getuid"), reason = "POSIX file ownership")
async def test_probe_does_not_report_a_planted_executable(monkeypatch, tmp_path):
    planted = tmp_path / "blender"
    planted.write_text("#!/bin/sh\n")
    planted.chmod(0o777)
    monkeypatch.setattr(service, "ensure_runtime", lambda: None)
    monkeypatch.setattr(
        service, "list_tools_async", AsyncMock(return_value = [{"name": "execute_blender_code"}])
    )
    monkeypatch.setattr(service, "_bridge_version", AsyncMock(return_value = str(planted)))
    monkeypatch.setattr(service.shutil, "which", lambda name: None)
    result = await service.probe(service.BlenderSettings())
    assert result.blender_ready and result.blender_path is None


def test_no_reported_path_is_adopted_without_posix_ownership(monkeypatch, tmp_path):
    real = tmp_path / "blender.exe"
    real.write_text("")
    real.chmod(0o755)
    monkeypatch.delattr(service.os, "getuid", raising = False)
    assert service._own_blender(str(real)) is None


@pytest.mark.asyncio
async def test_hosted_blender_uses_the_builtin_row_and_requires_its_own_consent(monkeypatch):
    from dataclasses import replace

    from integrations.blender import hosted
    from utils.account_context import OWNER, arun_as

    monkeypatch.setattr(hosted, "configured", lambda: True)
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    monkeypatch.setattr(service, "ensure_runtime", lambda: None)
    bridge = AsyncMock(return_value = "/usr/bin/blender")
    monkeypatch.setattr(service, "_bridge_version", bridge)
    stdio_probe = AsyncMock()
    monkeypatch.setattr(service, "list_tools_async", stdio_probe)
    db.create_server(
        "existing-blender",
        "Blender",
        "",
        is_enabled = True,
        builtin_id = "blender",
        builtin_config_json = json.dumps(
            {"consent": True, "port": 9888, "blender_path": "/usr/bin/blender"}
        ),
    )
    assert not db.get_server("existing-blender")["is_enabled"]
    assert not hosted.authorized()

    owner = replace(OWNER, credential_gen = "signed-in")
    with pytest.raises(HTTPException, match = "consent"):
        await arun_as(owner, routes.setup_blender(BlenderSetup(is_enabled = True)))
    enabled = await arun_as(
        owner,
        routes.setup_blender(
            BlenderSetup(is_enabled = True, consent = True, port = 1234, blender_path = "/tmp/ignored")
        ),
    )
    assert enabled.hosted and enabled.is_enabled and enabled.available
    assert enabled.server_id == "existing-blender" and enabled.port == 9876
    row = db.get_server("existing-blender")
    assert row["url"] == hosted.ADDRESS and row["headers_json"] is None
    assert service.settings_for(row) == BlenderSettings(port = 9888, blender_path = "/usr/bin/blender")
    bridge.assert_awaited_once_with(9876)
    stdio_probe.assert_not_awaited()

    monkeypatch.setattr(hosted, "configured", lambda: False)
    assert not db.get_server("existing-blender")["is_enabled"]


def test_colab_loopback_enables_only_the_hosted_blender_bridge(monkeypatch):
    from integrations.blender import hosted
    from utils import host_policy

    monkeypatch.setenv("UNSLOTH_STUDIO_HOSTED_BLENDER_MCP", "1")
    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", raising = False)
    host_policy._reset_loopback_default_state()
    try:
        host_policy.set_remote_connector_active(True)
        host_policy.apply_stdio_mcp_loopback_default("127.0.0.1", is_colab = True)
        assert hosted.configured()
        assert not host_policy.loopback_default_active()
        host_policy.apply_stdio_mcp_loopback_default("0.0.0.0", is_colab = True)
        assert not hosted.configured()
    finally:
        host_policy._reset_loopback_default_state()


def test_hosted_blender_catalog_is_listed_directly_at_16k(monkeypatch):
    from core.inference import tools
    from integrations.blender import hosted

    monkeypatch.setattr(tools, "_loaded_token_counter", lambda _ctx: None)
    server = {"id": "blender-demo", "builtin_id": "blender", "url": hosted.ADDRESS}
    payload = hosted.tools()
    specs = tools._mcp_specs_for_server(server, payload)
    token = tools._MCP_LISTING_CONTEXT_TOKENS.set(16_384)
    try:
        assert tools._mcp_listing([(server, payload, specs)]) == specs
    finally:
        tools._MCP_LISTING_CONTEXT_TOKENS.reset(token)


def test_hosted_blender_only_dispatches_typed_scene_tools(monkeypatch):
    from dataclasses import replace

    from core.inference import tools
    from integrations.blender import hosted
    from integrations.editor_preview.thread_scope import thread_scope
    from utils.account_context import OWNER, run_as

    monkeypatch.setattr(hosted, "configured", lambda: True)
    seen = []

    def execute(source, timeout, cancel_event):
        seen.append(source)
        return {"status": "ok", "result": {"created": ["Orbit Mesh"]}}

    monkeypatch.setattr(hosted, "_execute", execute)
    owner = replace(OWNER, credential_gen = "signed-in")
    api_owner = replace(owner, via_api_key = True)
    server = {"id": "blender-demo", "builtin_id": "blender", "url": hosted.ADDRESS}
    assert run_as(owner, tools._mcp_server_allowed, server)
    assert not run_as(owner, tools._mcp_server_allowed, server, False)
    assert not run_as(api_owner, tools._mcp_server_allowed, server)
    assert "signed-in Studio owner" in run_as(api_owner, hosted.call, "add_meshes", {}, timeout = 1)
    assert "Open a Studio chat" in run_as(owner, hosted.call, "get_objects_summary", {}, timeout = 1)
    assert "unavailable" in run_as(
        owner,
        hosted.call,
        "execute_blender_code",
        {"code": "raise RuntimeError()"},
        timeout = 1,
        thread_id = "blender-chat",
    )
    assert run_as(
        owner,
        hosted.call,
        "add_meshes",
        {"meshes": [{"kind": "cube", "name": "Orbit Mesh", "location": [0, 0, "NaN"]}]},
        timeout = 1,
        thread_id = "blender-chat",
    ).startswith("Error:")
    assert not seen
    result = run_as(
        owner,
        hosted.call,
        "add_meshes",
        {"meshes": [{"kind": "cube", "name": "Orbit Mesh", "location": [0, 0, 1]}]},
        timeout = 1,
        thread_id = "blender-chat",
    )
    assert json.loads(result) == {"created": ["Orbit Mesh"]}
    assert f"with bind_preview('{thread_scope('blender-chat')}', save=True)" in seen[0]
    assert "meshes = [" in seen[0]
    compile(seen[0], "<hosted Blender tool>", "exec")

    monkeypatch.setattr(hosted, "_summary_source", lambda: "result = {}")
    monkeypatch.setattr(
        hosted,
        "_execute",
        lambda *_: {
            "status": "ok",
            "result": {"unsloth_preview_unpaired": True},
        },
    )
    result = run_as(
        owner, hosted.call, "get_objects_summary", {}, timeout = 1, thread_id = "blender-chat"
    )
    assert result.startswith("Error: Pair")
