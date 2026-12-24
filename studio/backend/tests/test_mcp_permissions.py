# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from fastapi import HTTPException

from core.inference import mcp_client
from core.inference.mcp_permissions import needs_approval, saved_permissions
from core.inference.studio_tools_mcp import STUDIO_TOOLS_MCP_PATH
from core.inference.tools import is_high_risk_tool_call
from models.mcp_servers import McpServerUpdate
from routes import mcp_servers as routes_mcp
from state.tool_policy import needs_tool_confirmation
from storage import mcp_servers_db as db

READS, CHANGES = {"readOnlyHint": True}, {"destructiveHint": True}
WRITES = {"readOnlyHint": False, "destructiveHint": False}
ASKS = {
    "send_email": (CHANGES, True),
    "createIssue": ({}, True),
    "list_issues": ({}, False),
    "hf_whoami": (READS, False),
    "mystery": ({}, True),
    "delete_all": (READS, True),
    "lookup": (CHANGES, True),
    "respond_to_event": (WRITES, True),
    "schedule_meeting": (WRITES, True),
    "completeTask": ({"read_only_hint": False}, True),
    "click": (WRITES, True),
    "list_events": (READS, False),
}


@pytest.fixture(autouse = True)
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    mcp_client.invalidate_tool_cache()
    db.create_server("app1", "App", "https://app.example/mcp")
    listed = [{"name": name, "annotations": hints} for name, (hints, _) in ASKS.items()]
    mcp_client.cache_tools("app1", mcp_client.McpToolList(listed))
    yield
    mcp_client.invalidate_tool_cache()


def _asks(tool, mode = "auto", server = "app1", arguments = None, bypass = False):  # fmt: skip
    return needs_tool_confirmation(
        permission_mode = mode,
        name = f"mcp__{server}__{tool}",
        arguments = arguments or {},
        is_high_risk = is_high_risk_tool_call,
        confirm_tool_calls = True,
        bypass_permissions = bypass,
    )


def _update(server = "app1", by_key = False, **fields):  # fmt: skip
    sent = McpServerUpdate(**fields)
    asyncio.run(routes_mcp.update_mcp_server(server, sent, current_subject = "u", via_api_key = by_key))


def test_by_default_only_reading_runs_without_asking():
    assert {tool: _asks(tool) for tool in ASKS} == {tool: asks for tool, (_, asks) in ASKS.items()}
    assert _asks("hf_whoami", arguments = {"path": "/Users/me/.ssh/id_rsa"}) is True
    assert _asks("list_issues", "ask") is True and _asks("send_email", "off") is False
    assert _asks("send_email", bypass = True) is False


def test_choices_for_the_app_and_for_one_tool():
    _update(tool_permissions = {"*": "allow", "send_email": "ask"})
    assert _asks("send_email") is True and _asks("createIssue", "ask") is False
    _update(tool_permissions = {"*": "ask", "send_email": "changes"})
    assert _asks("list_issues") is True
    _update(tool_permissions = {"*": "changes"})
    assert saved_permissions(db.get_server("app1")) == {}


def test_a_tool_marked_as_changing_something_is_shown_as_asking_and_can_be_allowed():
    listed = routes_mcp.list_mcp_server_tools("app1", current_subject = "u")
    assert {t["name"] for t in listed if t["changes"]} >= {"respond_to_event", "completeTask"}
    assert not {t["name"] for t in listed if t["changes"]} & {"list_events", "list_issues"}
    _update(tool_permissions = {"respond_to_event": "allow"})
    assert _asks("respond_to_event") is False and _asks("schedule_meeting") is True


def test_apps_with_their_own_approval_do_not_ask_twice_and_managed_ones_do_ask():
    db.create_server("tools1", "Unsloth", f"http://127.0.0.1:8888{STUDIO_TOOLS_MCP_PATH}")
    assert _asks("update_status_page", server = "tools1") is False
    gmail = "https://gmailmcp.googleapis.com/mcp/v1"
    db.create_server("g1", "Gmail", gmail, connector_id = "gmail", use_oauth = True)
    assert _asks("create_draft", server = "g1") is False
    draft = ("mcp__g1__create_draft", {}, "auto", lambda: False)
    assert needs_approval(*draft) is False and needs_approval(*draft, for_agent = True) is True
    db.create_server("b1", "Blender", "https://b.example/mcp", builtin_id = "blender")
    assert _asks("delete_object", server = "blender") is True
    _update("b1", tool_permissions = {"delete_object": "allow"})
    assert _asks("delete_object", server = "blender") is False


def test_an_api_key_cannot_loosen_a_choice_and_a_new_address_drops_allow():
    with pytest.raises(HTTPException) as refused:
        _update(by_key = True, tool_permissions = {"*": "allow"})
    assert refused.value.status_code == 403
    _update(tool_permissions = {"*": "allow", "send_email": "ask"})
    _update(url = "https://other.example/mcp")
    assert saved_permissions(db.get_server("app1")) == {"send_email": "ask"}


def test_an_api_key_never_sees_a_key_inside_an_address():
    url = "https://me:pw@k.example/mcp?region=eu&api_key=sk-1"
    db.create_server("k1", "Keyed", url)

    def shown(by_key):
        return routes_mcp.list_mcp_servers(current_subject = "u", via_api_key = by_key)[-1].url

    masked = "https://hidden@k.example/mcp?region=eu&api_key=hidden"
    assert (shown(True), shown(False)) == (masked, url)
    _update("k1", by_key = True, url = masked, display_name = "Renamed")
    assert (db.get_server("k1")["url"], db.get_server("k1")["display_name"]) == (url, "Renamed")
