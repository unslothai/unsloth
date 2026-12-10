# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A public tunnel runs no tool calls or local-command MCP servers until the owner allows them."""

from __future__ import annotations

import asyncio

import pytest
from core.inference import mcp_client
from state import tool_policy
from utils import host_policy
from utils import remote_access_settings as ras


class _Store:
    def __init__(self):
        self.data = {}
        self.reads = 0

    def get(
        self,
        key,
        default = None,
    ):
        self.reads += 1
        return self.data.get(key, default)

    def upsert(self, values):
        self.data.update(values)


@pytest.fixture()
def store(monkeypatch):
    s = _Store()
    import storage.studio_db as db

    monkeypatch.setattr(db, "get_app_setting", s.get)
    monkeypatch.setattr(db, "upsert_app_settings", s.upsert)
    ras._allow_cache.update(tools = None, mcp = None)
    host_policy._reset_loopback_default_state()
    monkeypatch.setattr(tool_policy, "_tool_policy", None)
    yield s
    ras._allow_cache.update(tools = None, mcp = None)
    host_policy._reset_loopback_default_state()


def test_both_are_off_by_default(store):
    assert ras.remote_access_allows_tools() is False
    assert ras.remote_access_allows_mcp() is False


def test_a_choice_is_saved_and_read_once(store):
    ras.set_remote_access_allowed(tools = True)
    assert store.data == {ras.REMOTE_ACCESS_ALLOW_TOOLS_KEY: True}
    assert ras.remote_access_allows_tools() is True
    assert ras.remote_access_allows_tools() is True
    assert store.reads == 0
    assert ras.remote_access_allows_mcp() is False


def test_permission_storage_and_cache_share_one_lock(store, monkeypatch):
    import storage.studio_db as db

    def locked_get(*args):
        assert ras._allow_lock.locked()
        return store.get(*args)

    def locked_upsert(values):
        assert ras._allow_lock.locked()
        store.upsert(values)

    monkeypatch.setattr(db, "get_app_setting", locked_get)
    monkeypatch.setattr(db, "upsert_app_settings", locked_upsert)
    store.data[ras.REMOTE_ACCESS_ALLOW_TOOLS_KEY] = True
    assert ras.remote_access_allows_tools() is True
    ras.set_remote_access_allowed(tools = False)
    assert ras.remote_access_allows_tools() is False
    assert store.data[ras.REMOTE_ACCESS_ALLOW_TOOLS_KEY] is False


def test_an_unreadable_setting_stays_closed_and_is_read_again(store, monkeypatch):
    import storage.studio_db as db

    def broken(*_a, **_k):
        raise OSError("locked")

    monkeypatch.setattr(db, "get_app_setting", broken)
    assert ras.remote_access_allows_tools() is False
    monkeypatch.setattr(db, "get_app_setting", store.get)
    store.data[ras.REMOTE_ACCESS_ALLOW_TOOLS_KEY] = True
    assert ras.remote_access_allows_tools() is True


def test_only_booleans_are_accepted(store):
    with pytest.raises(ValueError):
        ras.set_remote_access_allowed(tools = "yes")  # type: ignore[arg-type]
    assert store.data == {}


def test_an_empty_update_changes_nothing(store):
    ras.set_remote_access_allowed()
    assert store.data == {}


def test_tool_calls_are_paused_while_the_tunnel_is_on_until_allowed(store, monkeypatch):
    monkeypatch.setattr(tool_policy, "_tool_policy", True)
    assert tool_policy.get_tool_policy() is True
    host_policy.set_remote_connector_active(True)
    assert tool_policy.get_tool_policy() is False
    ras.set_remote_access_allowed(tools = True)
    assert tool_policy.get_tool_policy() is True
    host_policy.set_remote_connector_active(False)
    ras.set_remote_access_allowed(tools = False)
    assert tool_policy.get_tool_policy() is True


def test_a_lan_listener_alone_does_not_pause_tool_calls(store, monkeypatch):
    monkeypatch.setattr(tool_policy, "_tool_policy", True)
    host_policy.set_lan_connector_active(True)
    assert tool_policy.get_tool_policy() is True


def test_the_operators_flag_is_still_readable_on_its_own(store, monkeypatch):
    monkeypatch.setattr(tool_policy, "_tool_policy", None)
    host_policy.set_remote_connector_active(True)
    assert tool_policy.get_tool_policy() is False
    assert tool_policy.get_cli_tool_policy() is None


def _policy_seen_by(client, headers):
    seen = []

    async def app(scope, receive, send):
        seen.append(tool_policy.get_tool_policy())

    scope = {
        "type": "http",
        "client": client,
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
    }
    asyncio.run(tool_policy.DirectLocalToolsMiddleware(app)(scope, None, None))
    return seen[0]


_LOCAL = {"host": "127.0.0.1:8888"}
_TUNNEL = {"host": "abc.trycloudflare.com", "cf-connecting-ip": "203.0.113.7"}


def test_this_machines_own_requests_keep_tools_while_the_tunnel_is_on(store, monkeypatch):
    monkeypatch.setattr(tool_policy, "_tool_policy", True)
    host_policy.set_remote_connector_active(True)
    assert _policy_seen_by(("127.0.0.1", 50000), _LOCAL) is True
    assert _policy_seen_by(("::1", 50000), {"host": "localhost:8888"}) is True
    assert tool_policy.get_tool_policy() is False


@pytest.mark.parametrize(
    "client, headers",
    [
        (("127.0.0.1", 50000), _TUNNEL),
        (("127.0.0.1", 50000), {"host": "127.0.0.1:8888", "x-forwarded-for": "198.51.100.2"}),
        (("127.0.0.1", 50000), {"host": "rebound.example:8888"}),
        (("192.168.1.30", 50000), {"host": "192.168.1.20:8888"}),
    ],
)
def test_requests_from_off_this_machine_stay_paused_until_allowed(
    store, monkeypatch, client, headers
):
    monkeypatch.setattr(tool_policy, "_tool_policy", True)
    host_policy.set_remote_connector_active(True)
    assert _policy_seen_by(client, headers) is False
    ras.set_remote_access_allowed(tools = True)
    assert _policy_seen_by(client, headers) is True


def test_a_local_request_does_not_lift_a_disable_tools_flag(store, monkeypatch):
    monkeypatch.setattr(tool_policy, "_tool_policy", False)
    host_policy.set_remote_connector_active(True)
    assert _policy_seen_by(("127.0.0.1", 50000), _LOCAL) is False


def _refusal(route, *args, **kwargs) -> tuple[int, str]:
    import inspect

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        result = route(*args, **kwargs)
        if inspect.iscoroutine(result):
            asyncio.run(result)
    return exc.value.status_code, exc.value.detail


def _tool_routes():
    from routes import mcp_servers, research_runs
    return [
        lambda: _refusal(research_runs.create_research_run, None, None, current_subject = "alice"),
        lambda: _refusal(mcp_servers.call_mcp_ui_tool, "server", None, current_subject = "alice"),
    ]


def test_a_paused_tool_call_says_why_and_names_its_switch(store):
    host_policy.set_remote_connector_active(True)
    assert tool_policy.tool_calls_paused() is True
    for refuse in _tool_routes():
        status, detail = refuse()
        assert status == 403
        assert "Cloudflare HTTPS" in detail and "Allow tool calls" in detail
    from core.scheduled_tasks import scheduler

    with pytest.raises(scheduler.RunFailed) as exc:
        scheduler._tool_fields(web_search = False, mcp_enabled = True)
    assert "Allow tool calls" in exc.value.message


def test_the_operators_flag_keeps_its_own_message_while_the_tunnel_is_on(store, monkeypatch):
    monkeypatch.setattr(tool_policy, "_tool_policy", False)
    host_policy.set_remote_connector_active(True)
    assert tool_policy.tool_calls_paused() is False
    for refuse in _tool_routes():
        assert refuse() == (403, "Tools are disabled on this server")


def test_remote_access_status_reports_the_pause_until_allowed(store, monkeypatch):
    from types import SimpleNamespace

    import cloudflare_tunnel

    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {
            "state": "online",
            "url": "https://x.trycloudflare.com",
            "error": None,
            "managed_by": "settings",
        },
    )
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))
    monkeypatch.setattr(ras, "get_remote_access_auto_start", lambda: False)
    monkeypatch.setattr(ras, "_admin_password_ready", lambda: True)
    app_state = SimpleNamespace(remote_access_ready = True)
    host_policy.set_remote_connector_active(True)
    assert ras.remote_access_status(app_state)["tool_calls_paused"] is True
    ras.set_remote_access_allowed(tools = True)
    assert ras.remote_access_status(app_state)["tool_calls_paused"] is False


def test_only_a_request_through_the_tunnel_is_told_tool_calls_are_paused(store):
    host_policy.set_remote_connector_active(True)

    def paused_for(client, headers):
        seen = []

        async def app(scope, receive, send):
            seen.append(tool_policy.tool_calls_paused())

        scope = {
            "type": "http",
            "client": client,
            "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        }
        asyncio.run(tool_policy.DirectLocalToolsMiddleware(app)(scope, None, None))
        return seen[0]

    assert paused_for(("127.0.0.1", 50000), _LOCAL) is False
    assert paused_for(("127.0.0.1", 50000), _TUNNEL) is True


def test_computer_use_names_the_tunnel_not_the_operators_flag(store, monkeypatch):
    from core.inference.computer_use import policy as computer_policy
    from utils import account_context

    monkeypatch.setattr(account_context, "is_owner_context", lambda: True)
    monkeypatch.setattr(account_context, "via_api_key_context", lambda: False)
    host_policy.set_remote_connector_active(True)
    problem = computer_policy.host_problem()
    assert "Remote Access" in problem and "Tools are disabled" not in problem
    monkeypatch.setattr(tool_policy, "_tool_policy", False)
    assert (
        computer_policy.host_problem()
        == "Tools are disabled on this server, so computer use is off."
    )


@pytest.fixture()
def stdio(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(mcp_client, "_managed_mcp_restricted", lambda: False)
    monkeypatch.setattr(host_policy, "loopback_default_active", lambda: True)


def test_local_command_mcp_follows_its_own_permission(store, stdio):
    assert mcp_client.stdio_mcp_enabled() is True
    host_policy.set_remote_connector_active(True)
    assert mcp_client.stdio_mcp_enabled() is False
    assert "Allow MCP" in mcp_client.stdio_mcp_disabled_reason()
    ras.set_remote_access_allowed(mcp = True)
    assert mcp_client.stdio_mcp_enabled() is True


def test_a_lan_listener_keeps_local_command_mcp_paused(store, stdio):
    ras.set_remote_access_allowed(mcp = True)
    host_policy.set_lan_connector_active(True)
    assert mcp_client.stdio_mcp_enabled() is False


def test_local_command_mcp_does_not_depend_on_the_tool_call_permission(store, stdio):
    host_policy.set_remote_connector_active(True)
    ras.set_remote_access_allowed(mcp = True, tools = False)
    assert mcp_client.stdio_mcp_enabled() is True


def test_health_reads_the_pause_off_the_event_loop(store, monkeypatch):
    import threading

    import main

    host_policy.set_remote_connector_active(True)
    loop_thread = threading.get_ident()
    seen = []
    real = tool_policy.tool_calls_paused

    def spy():
        seen.append(threading.get_ident())
        return real()

    monkeypatch.setattr(tool_policy, "tool_calls_paused", spy)
    request = main.Request({"type": "http", "app": main.app, "headers": [], "query_string": b""})


    async def subject(_request):
        return "alice"

    monkeypatch.setattr(main, "_health_subject", subject)
    body = asyncio.run(main.health_check(request))
    assert body["tool_calls_paused"] is True
    assert seen and loop_thread not in seen
