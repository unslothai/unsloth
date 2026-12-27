# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import concurrent.futures
import types

import pytest

from core.inference import tools
from storage import mcp_servers_db


def _server(
    sid,
    name,
    *,
    enabled = True,
    builtin_id = None,
    url = None,
):
    return {
        "id": sid,
        "display_name": name,
        "is_enabled": enabled,
        "pending_setup": None,
        "builtin_id": builtin_id,
        "url": url if url is not None else "http://127.0.0.1:9999/" + sid,
    }


@pytest.fixture
def mcp(monkeypatch):
    state = {
        "servers": [],
        "cached": set(),
        "checked": {},
        "cooloff": set(),
        "refused": set(),
        "allowed": lambda s: True,
        "stdio_class": None,
        "keyless": False,
        "decisions_enabled": True,
    }
    monkeypatch.setattr(mcp_servers_db, "list_servers", lambda: list(state["servers"]))
    monkeypatch.setattr(tools, "_mcp_project_server_ids", lambda session_id: None)
    monkeypatch.setattr(
        tools, "_mcp_server_allowed", lambda server, include_stdio = True: state["allowed"](server)
    )
    monkeypatch.setattr(
        tools, "get_cached_tools", lambda sid: [] if sid in state["cached"] else None
    )
    monkeypatch.setattr(tools, "in_failure_cooloff", lambda sid: sid in state["cooloff"])
    monkeypatch.setattr(
        tools, "probe_refusal", lambda sid: "refused" if sid in state["refused"] else None
    )
    monkeypatch.setattr(tools, "tools_checked_at", lambda sid: state["checked"].get(sid))
    monkeypatch.setattr(tools, "stdio_mcp_disabled_class", lambda: state["stdio_class"])
    monkeypatch.setattr(tools, "hosted_blender", types.SimpleNamespace(is_server = lambda s: False))
    monkeypatch.setattr(tools, "hosted_runtime", lambda s: None)
    monkeypatch.setattr(tools, "is_studio_decisions", lambda url: False)
    monkeypatch.setattr(tools, "is_studio_tools", lambda url: False)
    monkeypatch.setattr(
        "core.inference.studio_tools_mcp.keyless_caller", lambda account: state["keyless"]
    )
    monkeypatch.setattr("utils.systemone_settings.get_enabled", lambda: state["decisions_enabled"])
    token = tools._MCP_SERVER_IDS.set(None)
    try:
        yield state
    finally:
        tools._MCP_SERVER_IDS.reset(token)


def test_availability_is_empty_without_configured_or_pending_servers(mcp):
    assert tools.mcp_availability_summary() == ""


def test_availability_reports_pending_setup_outside_the_configured_inventory(mcp):
    pending = _server("p1", "pending-one")
    pending["pending_setup"] = "oauth"
    mcp["servers"] = [pending]

    block = tools.mcp_availability_summary()

    assert (
        "- State counts: configured 0; enabled 0; project-allowed 0; chat-selected 0; visible 0"
        in block
    )
    assert "- Pending setup (not in the configured inventory): 1" in block
    assert "pending-one" not in block


def test_availability_distinguishes_each_layer_and_visible_state(mcp, monkeypatch):
    mcp["servers"] = [
        _server("srv_aa11", "alpha"),
        _server("srv_bb22", "beta"),
        _server("srv_cc33", "gamma"),
        _server("srv_dd44", "delta"),
        _server("srv_ee55", "epsilon"),
    ]
    mcp["cached"] = {"srv_aa11"}
    mcp["checked"] = {"srv_aa11": tools.time.monotonic() - 120}
    mcp["cooloff"] = {"srv_cc33", "srv_dd44"}
    mcp["refused"] = {"srv_dd44"}

    block = tools.mcp_availability_summary()

    assert (
        "- State counts: configured 5; enabled 5; project-allowed 5; chat-selected 5; visible 5"
        in block
    )
    assert "alpha — discoverable; reachable at last check (tools cached, 2m ago)" in block
    assert "beta — discoverability and reachability unknown (not verified)" in block
    assert (
        "gamma — connection failed at last check (cached failure state; not verified now)" in block
    )
    assert "delta — access refused at last check (cached refusal; not verified now)" in block
    assert "visibility ≠ health" in block
    assert "Execution-verified: not tracked" in block
    # no ids, URLs or credentials
    assert "127.0.0.1" not in block
    for sid in ("srv_aa11", "srv_bb22", "srv_cc33", "srv_dd44", "srv_ee55"):
        assert sid not in block


def test_availability_reports_global_settings_and_caller_boundaries(mcp, monkeypatch):
    mcp["servers"] = [
        _server("srv_off1", "off-one", enabled = False),
        _server("srv_dec1", "decision-one"),
        _server("srv_key1", "studio-one"),
        _server("srv_vis1", "visible-one"),
    ]
    mcp["decisions_enabled"] = False
    monkeypatch.setattr(tools, "is_studio_decisions", lambda url: "srv_dec1" in url)
    mcp["keyless"] = True
    monkeypatch.setattr(tools, "is_studio_tools", lambda url: "srv_key1" in url)

    block = tools.mcp_availability_summary()

    assert (
        "- Not visible in this chat: 3 — turned off in Settings → MCP servers: 1; "
        "turned off in Settings → Decision API: 1; not offered to this chat caller: 1"
    ) in block
    # hidden server names are never emitted
    for name in ("off-one", "decision-one", "studio-one"):
        assert name not in block
    assert "visible-one — discoverability and reachability unknown (not verified)" in block


def test_availability_reports_project_exclusion_and_chat_selection(mcp, monkeypatch):
    mcp["servers"] = [
        _server("srv_vis1", "visible-one"),
        _server("srv_prj1", "project-excluded"),
        _server("srv_cht1", "chat-excluded"),
    ]
    monkeypatch.setattr(
        tools, "_mcp_project_server_ids", lambda session_id: frozenset({"srv_vis1", "srv_cht1"})
    )
    token = tools._MCP_SERVER_IDS.set(frozenset({"srv_vis1", "srv_prj1"}))
    try:
        block = tools.mcp_availability_summary(session_id = "project-demo")
    finally:
        tools._MCP_SERVER_IDS.reset(token)

    assert (
        "- Not visible in this chat: 2 — excluded by this project's MCP allowlist: 1; "
        "not selected in this chat: 1"
    ) in block
    # excluded integrations are not exposed by name
    assert "project-excluded" not in block
    assert "chat-excluded" not in block
    assert "visible-one — discoverability and reachability unknown (not verified)" in block
    assert (
        "- Project allowlist: 2 entries; 2 in the configured inventory; 1 visible in this chat"
        in block
    )


def test_availability_allowlist_denominator_counts_configured_inventory_only(mcp, monkeypatch):
    mcp["servers"] = [_server("srv_a1", "alpha"), _server("srv_b2", "beta")]
    monkeypatch.setattr(
        tools,
        "_mcp_project_server_ids",
        lambda session_id: frozenset({"srv_a1", "srv_b2", "srv_gone"}),
    )
    token = tools._MCP_SERVER_IDS.set(frozenset({"srv_a1", "srv_b2"}))
    try:
        block = tools.mcp_availability_summary(session_id = "project-demo")
    finally:
        tools._MCP_SERVER_IDS.reset(token)

    assert (
        "- Project allowlist: 3 entries; 2 in the configured inventory; 2 visible in this chat; "
        "1 not in the configured inventory"
    ) in block
    assert "srv_gone" not in block


def test_availability_reports_policy_pauses_and_host_limits(mcp):
    mcp["servers"] = [
        _server("srv_std1", "local-one", url = "stdio: demo"),
        _server("srv_hst1", "hosted-one", builtin_id = "blender", url = "builtin:hosted-blender"),
    ]
    mcp["allowed"] = lambda s: False
    mcp["stdio_class"] = "paused while Remote Access is on (local-command MCP)"
    tools.hosted_blender.is_server = lambda s: s.get("builtin_id") == "blender"

    block = tools.mcp_availability_summary()

    assert (
        "- Not visible in this chat: 2 — not authorized on this host: 1; "
        "paused while Remote Access is on (local-command MCP): 1"
    ) in block
    assert "local-one" not in block and "hosted-one" not in block


@pytest.mark.parametrize(
    "stdio_class,expected",
    [
        (
            "paused by host policy (local-command MCP)",
            "paused by host policy (local-command MCP): 1",
        ),
        ("local-command MCP disabled on this host", "local-command MCP disabled on this host: 1"),
        (
            "not permitted for this account (local-command MCP)",
            "not permitted for this account (local-command MCP): 1",
        ),
        ("not available on this host", "not available on this host: 1"),
    ],
)
def test_availability_policy_pause_classes_are_preserved(mcp, stdio_class, expected):
    mcp["servers"] = [_server("srv_std1", "local-one", url = "stdio: demo")]
    mcp["allowed"] = lambda s: False
    mcp["stdio_class"] = stdio_class

    block = tools.mcp_availability_summary()

    assert expected in block


def test_availability_marks_on_demand_services_without_calling_them_failures(mcp):
    mcp["servers"] = [
        _server("srv_bl1", "hosted-blender", builtin_id = "blender", url = "builtin:hosted-blender"),
        _server("srv_un1", "unity-app", builtin_id = "unity", url = "http://127.0.0.1:8080/mcp"),
        _server("srv_go1", "godot-app", builtin_id = "godot", url = "http://127.0.0.1:9080/mcp"),
    ]
    tools.hosted_blender.is_server = lambda s: s.get("builtin_id") == "blender"
    mcp["cooloff"] = {"srv_go1"}

    block = tools.mcp_availability_summary()

    assert (
        "hosted-blender — on-demand hosted service (started when used; not verified running)"
        in block
    )
    assert "unity-app — on-demand desktop app (not verified running)" in block
    assert (
        "godot-app — on-demand desktop app (not verified running; last connection attempt failed)"
        in block
    )
    assert "connection failed at last check" not in block


def test_availability_does_not_leak_across_concurrent_chat_selections(mcp):
    mcp["servers"] = [_server("srv_a1", "alpha"), _server("srv_b2", "beta")]

    def run(selected):
        token = tools._MCP_SERVER_IDS.set(frozenset(selected))
        try:
            return tools.mcp_availability_summary()
        finally:
            tools._MCP_SERVER_IDS.reset(token)

    with concurrent.futures.ThreadPoolExecutor(max_workers = 2) as pool:
        first, second = [
            f.result() for f in (pool.submit(run, {"srv_a1"}), pool.submit(run, {"srv_b2"}))
        ]

    assert "alpha — discoverability and reachability unknown (not verified)" in first
    assert "beta — discoverability and reachability unknown (not verified)" in second
    assert "not selected in this chat: 1" in first
    assert "not selected in this chat: 1" in second
    assert "beta —" not in first and "alpha —" not in second


def test_availability_is_deterministic_and_bounded(mcp):
    mcp["servers"] = [_server("srv_%02d" % i, "server-%02d" % i) for i in range(20)]

    first = tools.mcp_availability_summary()
    second = tools.mcp_availability_summary()

    assert first == second
    assert "server-00 — discoverability and reachability unknown (not verified)" in first
    assert "+8 more" in first  # 20 visible, 12 shown
    assert (
        "- State counts: configured 20; enabled 20; project-allowed 20; chat-selected 20; visible 20"
        in first
    )


def test_availability_external_provider_omits_names_and_keeps_counts(mcp):
    mcp["servers"] = [
        _server("srv_a1", "private-alpha"),
        _server("srv_b2", "private-beta", enabled = False),
    ]
    mcp["cached"] = {"srv_a1"}
    mcp["checked"] = {"srv_a1": tools.time.monotonic() - 30}

    local = tools.mcp_availability_summary()
    external = tools.mcp_availability_summary(include_names = False)

    assert "private-alpha" in local
    assert "private-alpha" not in external
    assert "private-beta" not in external
    assert "srv_a1" not in external and "127.0.0.1" not in external
    assert "- Visible in this chat: 1 servers (names omitted for an external provider)" in external
    assert "reachable at last check: 1" in external
    assert "- Not visible in this chat: 1 — turned off in Settings → MCP servers: 1" in external
    assert (
        "- State counts: configured 2; enabled 1; project-allowed 2; chat-selected 2; visible 1"
        in external
    )


def test_availability_never_emits_urls_credentials_or_schemas(mcp):
    mcp["servers"] = [
        _server(
            "srv_secret1",
            "secret-server",
            url = "http://user:pass@127.0.0.1:9999/mcp?token=SUPERSECRET",
        )
    ]

    block = tools.mcp_availability_summary()

    for fragment in (
        "SUPERSECRET",
        "user:pass",
        "http://",
        "127.0.0.1",
        "srv_secret1",
        "inputSchema",
    ):
        assert fragment not in block


def test_availability_is_compatible_with_direct_and_deferred_mcp_discovery():
    from routes import inference

    availability = "MCP availability in this chat: demo"
    direct = [{"type": "function", "function": {"name": "mcp__demo__echo", "parameters": {}}}]
    deferred = [{"type": "function", "function": {"name": "mcp_tool_search", "parameters": {}}}]
    direct_nudge = inference._build_tool_action_nudge(
        tools = direct, model_name = "m", mcp_availability = availability
    )
    deferred_nudge = inference._build_tool_action_nudge(
        tools = deferred, model_name = "m", mcp_availability = availability
    )

    assert availability in direct_nudge
    assert availability in deferred_nudge
    assert direct_nudge.endswith(availability)
    assert deferred_nudge.endswith(availability)


def test_nudge_carries_the_mcp_availability_block():
    from routes import inference

    nudge = inference._build_tool_action_nudge(
        tools = [{"type": "function", "function": {"name": "terminal", "parameters": {}}}],
        model_name = "m",
        mcp_availability = "MCP availability in this chat: demo",
    )
    assert "MCP availability in this chat: demo" in nudge
    plain = inference._build_tool_action_nudge(
        tools = [{"type": "function", "function": {"name": "terminal", "parameters": {}}}],
        model_name = "m",
    )
    assert "MCP availability" not in plain


def test_availability_reports_chat_mcp_off_and_host_policy_pause(mcp):
    mcp["servers"] = [_server("srv_a1", "alpha"), _server("srv_b2", "beta")]

    off = tools.mcp_availability_summary(mcp_off_reason = "MCP tools are off for this chat")
    assert "- Visible in this chat: none" in off
    assert "- Not visible in this chat: 2 — MCP tools are off for this chat: 2" in off
    assert "alpha" not in off and "beta" not in off

    policy = tools.mcp_availability_summary(mcp_off_reason = "paused by host policy (tools disabled)")
    assert "- Not visible in this chat: 2 — paused by host policy (tools disabled): 2" in policy


def test_payload_helper_redacts_names_only_for_external_providers(mcp):
    from routes import inference

    mcp["servers"] = [_server("srv_a1", "private-alpha")]
    payload = types.SimpleNamespace(session_id = None, mcp_enabled = True)

    local = inference._mcp_availability_for_payload(payload)
    external = inference._mcp_availability_for_payload(payload, external = True)

    assert "private-alpha" in local
    assert "private-alpha" not in external
    assert "names omitted for an external provider" in external


def test_payload_helper_reports_mcp_off_when_the_chat_has_it_disabled(mcp):
    from routes import inference

    mcp["servers"] = [_server("srv_a1", "private-alpha")]
    payload = types.SimpleNamespace(session_id = None, mcp_enabled = False)

    block = inference._mcp_availability_for_payload(payload)

    assert "- Not visible in this chat: 1 — MCP tools are off for this chat: 1" in block
    assert "private-alpha" not in block


def test_payload_helper_reports_host_policy_pause(mcp, monkeypatch):
    from routes import inference

    mcp["servers"] = [_server("srv_a1", "private-alpha")]
    payload = types.SimpleNamespace(session_id = None, mcp_enabled = True)
    monkeypatch.setattr("state.tool_policy.get_tool_policy", lambda: False)

    block = inference._mcp_availability_for_payload(payload)

    assert "- Not visible in this chat: 1 — paused by host policy (tools disabled): 1" in block
    assert "private-alpha" not in block


def test_availability_never_probes_or_starts_a_server(mcp, monkeypatch):
    mcp["servers"] = [_server("srv_a1", "alpha")]

    def fail(*args, **kwargs):
        raise AssertionError("the availability summary must not probe or start a server")

    for name in (
        "list_tools_async",
        "call_tool_sync",
        "cache_tools",
        "record_probe_failure",
        "invalidate_tool_cache",
    ):
        monkeypatch.setattr(tools, name, fail)

    block = tools.mcp_availability_summary()

    assert "alpha — discoverability and reachability unknown (not verified)" in block


def test_remote_access_policy_pause_is_reported_by_the_policy_helper(monkeypatch):
    from core.inference import mcp_client
    from utils import host_policy
    from state import tool_policy

    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(mcp_client, "_managed_mcp_restricted", lambda: False)
    monkeypatch.setattr(host_policy, "loopback_default_active", lambda: True)
    monkeypatch.setattr(tool_policy, "get_cli_tool_policy", lambda: None)
    monkeypatch.setattr(host_policy, "lan_connector_active", lambda: True)
    monkeypatch.setattr(host_policy, "tunnel_connector_active", lambda: False)

    assert mcp_client.stdio_mcp_enabled() is False
    assert (
        mcp_client.stdio_mcp_disabled_class()
        == "paused while Remote Access is on (local-command MCP)"
    )

    # A public tunnel pauses local-command MCP only until the owner allows MCP.
    monkeypatch.setattr(host_policy, "lan_connector_active", lambda: False)
    monkeypatch.setattr(host_policy, "tunnel_connector_active", lambda: True)
    monkeypatch.setattr("utils.remote_access_settings.remote_access_allows_mcp", lambda: False)
    assert (
        mcp_client.stdio_mcp_disabled_class()
        == "paused while Remote Access is on (local-command MCP)"
    )
    monkeypatch.setattr("utils.remote_access_settings.remote_access_allows_mcp", lambda: True)
    assert mcp_client.stdio_mcp_disabled_class() is None
