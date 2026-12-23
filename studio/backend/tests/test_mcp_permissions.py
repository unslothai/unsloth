# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from fastapi import HTTPException

from core.inference import mcp_client
from core.inference.mcp_permissions import saved_permissions
from core.inference.studio_tools_mcp import STUDIO_TOOLS_MCP_PATH
from core.inference.tools import is_high_risk_tool_call
from models.mcp_servers import McpServerUpdate
from routes import mcp_servers as routes_mcp
from state.tool_policy import needs_tool_confirmation
from storage import mcp_servers_db as db

_TOOLS = [
    {"name": "send_email", "annotations": {"destructiveHint": True}},
    {"name": "createIssue"},
    {"name": "list_issues"},
    {"name": "hf_whoami", "annotations": {"readOnlyHint": True}},
    {"name": "mystery"},
    {"name": "delete_all", "annotations": {"readOnlyHint": True}},
    {"name": "lookup", "annotations": {"destructiveHint": True}},
]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())
    mcp_client.invalidate_tool_cache()
    db.create_server("app1", "App", "https://app.example/mcp")
    mcp_client.cache_tools("app1", mcp_client.McpToolList(_TOOLS))
    yield "app1"
    mcp_client.invalidate_tool_cache()


def _asks(
    tool,
    mode = "auto",
    arguments = None,
    server = "app1",
    **kwargs,
):
    options = {
        "confirm_tool_calls": True,
        "bypass_permissions": False,
        "is_high_risk": is_high_risk_tool_call,
        **kwargs,
    }
    return needs_tool_confirmation(
        permission_mode = mode, name = f"mcp__{server}__{tool}", arguments = arguments or {}, **options
    )


def _choose(**choices):
    return asyncio.run(
        routes_mcp.update_mcp_server(
            "app1", McpServerUpdate(tool_permissions = choices), current_subject = "u"
        )
    )


@pytest.mark.parametrize(
    "tool,asks",
    [
        ("send_email", True),
        ("createIssue", True),
        ("lookup", True),
        ("delete_all", True),  # a read-only claim never overrides the name
        ("mystery", True),
        ("list_issues", False),
        ("hf_whoami", False),
    ],
)
def test_by_default_only_reading_runs_without_asking(app, tool, asks):
    assert _asks(tool) is asks


def test_a_read_only_tool_aimed_at_a_key_file_still_asks(app):
    assert _asks("hf_whoami", arguments = {"path": "/Users/me/.ssh/id_rsa"}) is True


def test_choices_for_the_app_and_for_one_tool(app):
    _choose(**{"*": "allow"})
    assert _asks("send_email") is False and _asks("send_email", "ask") is False
    _choose(send_email = "ask")
    assert _asks("send_email") is True and _asks("createIssue") is False
    _choose(**{"*": "ask", "send_email": "changes"})
    assert _asks("list_issues") is True
    _choose(**{"*": "changes"})
    assert saved_permissions(db.get_server("app1")) == {}


def test_the_chat_modes_keep_their_meaning(app):
    assert _asks("list_issues", "ask") is True
    assert _asks("send_email", "off") is False
    assert _asks("send_email", confirm_tool_calls = False) is False
    assert _asks("send_email", bypass_permissions = True) is False


def test_apps_with_their_own_approval_do_not_ask_twice(app):
    db.create_server("tools1", "Unsloth", f"http://127.0.0.1:8888{STUDIO_TOOLS_MCP_PATH}")
    # Its own check decides, not the word "update".
    assert _asks("update_status_page", server = "tools1") is False
    gmail = "https://gmailmcp.googleapis.com/mcp/v1"
    db.create_server("g1", "Gmail", gmail, connector_id = "gmail", use_oauth = True)
    assert _asks("create_draft", server = "g1") is False


def test_an_api_key_cannot_loosen_a_choice_and_a_new_address_drops_allow(app):
    payload = McpServerUpdate(tool_permissions = {"*": "allow"})
    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            routes_mcp.update_mcp_server("app1", payload, current_subject = "u", via_api_key = True)
        )
    assert refused.value.status_code == 403
    _choose(**{"*": "allow", "send_email": "ask"})
    moved = McpServerUpdate(url = "https://other.example/mcp")
    asyncio.run(routes_mcp.update_mcp_server("app1", moved, current_subject = "u"))
    assert saved_permissions(db.get_server("app1")) == {"send_email": "ask"}


def test_an_api_key_never_sees_a_key_inside_an_address(app):
    url = "https://me:pw@k.example/mcp?region=eu&api_key=sk-1"
    db.create_server("k1", "Keyed", url)
    shown = {
        row.id: row.url
        for row in routes_mcp.list_mcp_servers(current_subject = "u", via_api_key = True)
    }["k1"]
    assert shown == "https://hidden@k.example/mcp?region=eu&api_key=hidden"
    payload = McpServerUpdate(url = shown, display_name = "Renamed")
    asyncio.run(routes_mcp.update_mcp_server("k1", payload, current_subject = "u", via_api_key = True))
    assert (db.get_server("k1")["url"], db.get_server("k1")["display_name"]) == (url, "Renamed")
    assert routes_mcp.list_mcp_servers(current_subject = "u")[1].url == url
