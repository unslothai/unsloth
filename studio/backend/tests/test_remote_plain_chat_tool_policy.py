# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remote plain chat relies on the backend's explicit-empty allowlist contract.

A hub launched with `--enable-tools` lets that CLI policy outrank a request's
`enable_tools: false`, so the desktop's remote guard pins `enabled_tools` to an
empty list instead of omitting it: an omitted allowlist selects the full
catalog, an explicit empty one selects nothing.
"""

import asyncio
import os
import sys
import types

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

import routes.inference as routes_mod
from state import tool_policy


def _payload(enabled_tools):
    return types.SimpleNamespace(
        enable_tools = False,
        enabled_tools = enabled_tools,
        mcp_enabled = False,
        rag_scope = None,
        thread_id = None,
        bypass_permissions = False,
        deep_research_armed = False,
    )


def _selected_names(payload):
    tools = asyncio.run(
        routes_mod._select_request_tools(payload, tools_on = True, mcp_allowed = False)
    )
    return [tool["function"]["name"] for tool in tools]


def test_empty_allowlist_selects_no_tools_under_a_cli_on_policy(monkeypatch):
    monkeypatch.setattr(routes_mod, "_thread_has_conversation_archive", lambda _tid: False)
    tool_policy.set_tool_policy(True)
    try:
        # The CLI on-policy outranks the request's own flag, as documented.
        assert routes_mod._base_enable_tools(_payload([])) is True
        assert _selected_names(_payload([])) == []
    finally:
        tool_policy.reset_tool_policy()


def test_omitted_allowlist_selects_the_full_catalog_under_a_cli_on_policy(monkeypatch):
    monkeypatch.setattr(routes_mod, "_thread_has_conversation_archive", lambda _tid: False)
    tool_policy.set_tool_policy(True)
    try:
        names = _selected_names(_payload(None))
        # The contrast that makes the empty list load-bearing: omitting the
        # allowlist is how a request asks for every built-in tool.
        assert "python" in names
        assert "terminal" in names
    finally:
        tool_policy.reset_tool_policy()
