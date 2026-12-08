# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""API callers get tools by default and MCP only when the owner turns it on; the chat UI is unaffected."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from core.inference import tools as inference_tools
from state import tool_policy
from utils import account_context
from utils import api_tools_settings as ats


class _Store:
    def __init__(self):
        self.data = {}

    def get(
        self,
        key,
        default = None,
    ):
        return self.data.get(key, default)

    def upsert(self, values):
        self.data.update(values)


@pytest.fixture()
def store(monkeypatch):
    s = _Store()
    import storage.studio_db as db

    monkeypatch.setattr(db, "get_app_setting", s.get)
    monkeypatch.setattr(db, "upsert_app_settings", s.upsert)
    ats._cache.update(tools = None, mcp = None)
    monkeypatch.setattr(tool_policy, "_tool_policy", None)
    yield s
    ats._cache.update(tools = None, mcp = None)


@pytest.fixture()
def as_api(monkeypatch):
    base = account_context.current_account()
    token = account_context.bind_account(replace(base, via_api_key = True))
    yield
    account_context.reset_account(token)


def test_tools_are_on_and_mcp_is_off_by_default(store):
    assert ats.api_tools_enabled() is True
    assert ats.api_mcp_enabled() is False
    assert ats.api_tools_status()["default_enable_tools"] is True
    assert ats.api_tools_status()["default_enable_mcp"] is False


def test_a_choice_is_saved_and_kept(store):
    ats.set_api_tools(mcp = True, tools = False)
    assert store.data == {ats.API_ENABLE_MCP_KEY: True, ats.API_ENABLE_TOOLS_KEY: False}
    store.data.clear()
    assert ats.api_mcp_enabled() is True
    assert ats.api_tools_enabled() is False


def test_only_booleans_are_accepted(store):
    with pytest.raises(ValueError):
        ats.set_api_tools(tools = "no")  # type: ignore[arg-type]
    assert store.data == {}


def test_an_unreadable_setting_falls_back_to_the_default_and_is_read_again(store, monkeypatch):
    import storage.studio_db as db

    def broken(*_a, **_k):
        raise OSError("locked")

    monkeypatch.setattr(db, "get_app_setting", broken)
    assert ats.api_tools_enabled() is True
    assert ats.api_mcp_enabled() is False
    monkeypatch.setattr(db, "get_app_setting", store.get)
    store.data[ats.API_ENABLE_MCP_KEY] = True
    assert ats.api_mcp_enabled() is True


def test_the_chat_ui_keeps_tools_whatever_the_api_setting(store):
    ats.set_api_tools(tools = False)
    assert tool_policy.get_tool_policy() is None


def test_an_api_caller_loses_tools_when_they_are_turned_off(store, as_api):
    assert tool_policy.get_tool_policy() is None
    ats.set_api_tools(tools = False)
    assert tool_policy.get_tool_policy() is False
    ats.set_api_tools(tools = True)
    assert tool_policy.get_tool_policy() is None


def test_an_api_caller_gets_no_mcp_tools_until_enabled(store, as_api, monkeypatch):
    called = []

    def _servers():
        called.append(1)
        return []

    monkeypatch.setattr(inference_tools.mcp_servers_db, "list_servers", _servers)
    assert asyncio.run(inference_tools.get_enabled_mcp_tools()) == []
    assert called == []
    ats.set_api_tools(mcp = True)
    assert asyncio.run(inference_tools.get_enabled_mcp_tools()) == []
    assert called, "with MCP on the server list is read"


def test_the_chat_ui_still_reads_mcp_servers_while_the_api_has_mcp_off(store, monkeypatch):
    called = []
    monkeypatch.setattr(
        inference_tools.mcp_servers_db, "list_servers", lambda: called.append(1) or []
    )
    assert asyncio.run(inference_tools.get_enabled_mcp_tools()) == []
    assert called
