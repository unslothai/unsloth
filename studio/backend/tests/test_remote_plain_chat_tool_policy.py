# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remote plain chat relies on the backend's explicit-empty allowlist contract.

A hub launched with `--enable-tools` lets that CLI policy outrank a request's
`enable_tools: false`, so the desktop's remote guard pins `enabled_tools` to an
empty list instead of omitting it: an omitted allowlist selects the full
catalog, an explicit empty one selects nothing.

The empty list is not the whole contract. The hub appends
`search_conversation` for an archived thread "regardless of allowlist", and
offers the chat-memory tools whenever the thread has saved memory; both paths
stand down only for the hub's kill switches (`tool_choice: "none"` and a
per-message tool-call budget of 0). The guarded payload therefore pins those
too, and the cases below model the payload the guard actually emits — thread
id kept, archive present, memory present — instead of a thread-less payload
with the archive stubbed away, which is how this test suite originally missed
the recall/memory paths.
"""

import asyncio
import os
import sys
import types

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

import routes.inference as routes_mod
from core import chat_memory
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
    tools = asyncio.run(routes_mod._select_request_tools(payload, tools_on = True, mcp_allowed = False))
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


def _guarded_payload(**overrides):
    """The payload shape `applyRemoteChatToolPolicy` emits for a remote target.

    Thread id and compaction/context fields survive the guard; execution
    fields do not. `tool_choice`/`max_tool_calls_per_message` default to the
    pinned kill switches; the pre-fix shape is one override away so the
    contrast cases can reproduce what the hub used to select.
    """
    payload = types.SimpleNamespace(
        enable_tools = False,
        enabled_tools = [],
        tools = None,
        tool_choice = "none",
        max_tool_calls_per_message = 0,
        mcp_enabled = False,
        rag_scope = None,
        thread_id = "thread-1",
        bypass_permissions = False,
        deep_research_armed = False,
        background_tool_calls = None,
        context_policy = "checkpoint",
        context_overflow = "truncate_oldest",
        messages = [types.SimpleNamespace(role = "user", content = "hi", tool_calls = None)],
        session_id = None,
        n = 1,
        stream = True,
    )
    for key, value in overrides.items():
        setattr(payload, key, value)
    return payload


def _route_selected_names(payload):
    """Selection the way the GGUF route computes it (inference.py's tool path).

    Mirrors the route's own expressions with the module's helpers: the client
    kill switch first, then the effective policy, then the checkpoint-recall
    reopening — which the route only attempts when the loop is usable.
    """
    client_disabled = payload.tool_choice == "none" and not (
        routes_mod._explicit_studio_tool_loop_requested(payload)
    )
    tools_on = False if client_disabled else routes_mod._effective_enable_tools(payload)
    if tools_on and not routes_mod._launcher_tool_default_applies(payload, True):
        tools_on = False
    mcp_allowed = (
        not client_disabled
        and bool(payload.mcp_enabled)
        and tool_policy.get_tool_policy() is not False
    )
    loop_unusable = (
        client_disabled
        or payload.max_tool_calls_per_message == 0
        or (getattr(payload, "n", None) or 1) > 1
    )
    use_tools = bool(tools_on or mcp_allowed)
    if (
        not use_tools
        and not loop_unusable
        and routes_mod._checkpoint_recall_may_enable_tools(payload)
    ):
        use_tools = True
    if not use_tools:
        return []
    tools = asyncio.run(
        routes_mod._select_request_tools(
            payload,
            tools_on = bool(tools_on),
            mcp_allowed = mcp_allowed,
            checkpoint_fitted = routes_mod._rolling_context_policy(payload) is not None,
        )
    )
    return [tool["function"]["name"] for tool in tools]


def _hub_state(monkeypatch, *, archive: bool, memory: bool):
    monkeypatch.setattr(routes_mod, "_thread_has_conversation_archive", lambda _tid: archive)
    monkeypatch.setattr(routes_mod, "_thread_has_checkpoint", lambda _tid, _msgs = None: archive)
    if memory:
        monkeypatch.setattr(chat_memory, "thread_context", lambda _tid: {"projectId": None})
        # The real offer() returns only the memory tool; search_conversation
        # reaches a selection through the selector's own archive branch, never
        # through the memory offer.
        monkeypatch.setattr(chat_memory, "offer", lambda _tid: [chat_memory.TOOL])
    else:
        monkeypatch.setattr(chat_memory, "thread_context", lambda _tid: None)
        monkeypatch.setattr(chat_memory, "offer", lambda _tid: [])


def test_guarded_payload_gets_no_tools_from_an_archived_thread_under_a_cli_on_policy(monkeypatch):
    _hub_state(monkeypatch, archive = True, memory = False)
    tool_policy.set_tool_policy(True)
    try:
        payload = _guarded_payload()
        assert routes_mod._recall_calls_are_disabled(payload)
        assert _route_selected_names(payload) == []
    finally:
        tool_policy.reset_tool_policy()


def test_guarded_payload_gets_no_tools_when_the_thread_has_saved_memory(monkeypatch):
    _hub_state(monkeypatch, archive = True, memory = True)
    tool_policy.reset_tool_policy()
    payload = _guarded_payload()
    # `tool_choice: "none"` is what withdraws the memory offer itself, and with
    # it the external route's studio loop can never be "requested" either.
    assert routes_mod._memory_tool_requested(payload) is False
    assert routes_mod._explicit_studio_tool_loop_requested(payload) is False
    assert routes_mod._connection_recall_opens_loop(payload, True) is False
    assert _route_selected_names(payload) == []


def test_guarded_payload_gets_no_tools_from_a_checkpointed_thread(monkeypatch):
    _hub_state(monkeypatch, archive = True, memory = False)
    tool_policy.reset_tool_policy()
    payload = _guarded_payload()
    # Checkpoint recall may still arm in isolation; the route never opens the
    # loop for a payload whose tool calls are disabled.
    assert routes_mod._checkpoint_recall_may_enable_tools(payload) is True
    assert routes_mod._tool_calls_are_disabled(payload) is True
    assert _route_selected_names(payload) == []


def test_pre_fix_payload_shape_leaks_recall_and_memory_tools(monkeypatch):
    """The shape the guard emitted before the kill switches were pinned.

    Kept as the regression contrast: with no `tool_choice` and no budget pin,
    an archived thread hands the remote request `search_conversation`, and a
    thread with saved memory hands it the persistent-write `update_memory`.
    """
    _hub_state(monkeypatch, archive = True, memory = False)
    tool_policy.set_tool_policy(True)
    try:
        legacy = _guarded_payload(tool_choice = None, max_tool_calls_per_message = None)
        assert routes_mod._recall_calls_are_disabled(legacy) is False
        assert _route_selected_names(legacy) == ["search_conversation"]
    finally:
        tool_policy.reset_tool_policy()

    _hub_state(monkeypatch, archive = False, memory = True)
    tool_policy.reset_tool_policy()
    legacy = _guarded_payload(tool_choice = None, max_tool_calls_per_message = None)
    # Memory alone hands the request exactly the persistent-write memory tool.
    assert _route_selected_names(legacy) == ["update_memory"]
