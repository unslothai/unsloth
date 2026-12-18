# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""External connections size the MCP listing against the served window, so a large catalog is searched."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.inference import tools as tools_mod


def _drive(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class _Selected(Exception):
    """_select_request_tools was reached; carries what the route had set up before it."""


class _LoopEntered(Exception):
    """stream_with_studio_tools was reached; carries the ToolLoopRun it was given."""


_SEARCH_SPEC = {
    "type": "function",
    "function": {"name": "mcp_tool_search", "description": "Search MCP tools.", "parameters": {}},
}


def _route(
    monkeypatch,
    served,
    catalog = None,
    select = None,
    **overrides,
):
    """Runs the external route for a saved custom connection until it selects tools or enters the loop."""
    from models.inference import ChatCompletionRequest
    from routes import inference as inf
    from routes import providers

    class _Client:
        def __init__(self, **kwargs):
            self.provider_type = kwargs.get("provider_type")

        async def served_context_window(self, model):
            return served

        async def served_model_reads_images(self, model):
            return None

        async def served_engine(self, model):
            return None, None

        async def served_chat_template(self, model):
            return None

        async def serves_ollama(self):
            return False

        async def close(self):
            return None

    monkeypatch.setattr(
        inf.providers_db,
        "get_provider",
        lambda pid: {
            "id": pid,
            "provider_type": "custom",
            "base_url": "http://127.0.0.1:8080/v1",
            "api_type": "chat_completions",
            "display_name": "Saved connection",
            "is_enabled": True,
        },
    )
    monkeypatch.setattr(inf, "resolve_provider_api_key_or_400", lambda *a, **k: "k")
    monkeypatch.setattr(inf, "ExternalProviderClient", _Client)
    # Only the saved connection's type finds the catalog window.
    monkeypatch.setattr(
        providers,
        "cached_catalog_model_context",
        lambda namespace, model: catalog if namespace == "custom" else None,
    )

    async def default_select(*args, **kwargs):
        raise _Selected(tools_mod._MCP_LISTING_CONTEXT_TOKENS.get())

    monkeypatch.setattr(inf, "_select_request_tools", select or default_select)

    def loop(transport, **kwargs):
        raise _LoopEntered(kwargs["run"])

    monkeypatch.setattr(inf, "stream_with_studio_tools", loop)

    async def is_disconnected():
        return False

    request = SimpleNamespace(
        headers = {"X-Unsloth-Events": "1"},
        state = SimpleNamespace(skip_api_monitor = True),
        is_disconnected = is_disconnected,
    )
    fields = dict(
        messages = [{"role": "user", "content": "hello"}],
        provider_id = "saved-1",
        external_model = "served-model",
        stream = True,
        enable_tools = True,
        mcp_enabled = True,
    )
    fields.update(overrides)

    async def go():
        response = await inf._proxy_to_external_provider(
            ChatCompletionRequest(**fields), request, "t"
        )
        return [chunk async for chunk in response.body_iterator]

    with pytest.raises((_Selected, _LoopEntered)) as excinfo:
        _drive(go())
    return excinfo.value.args[0]


@pytest.fixture(autouse = True)
def _clean_policy():
    from state.tool_policy import reset_tool_policy

    reset_tool_policy()
    tools_mod._MCP_LISTING_CONTEXT_TOKENS.set(None)
    yield
    reset_tool_policy()


def test_the_served_window_sizes_the_listing(monkeypatch):
    assert _route(monkeypatch, 65_536) == 65_536


def test_a_smaller_configured_window_wins(monkeypatch):
    assert _route(monkeypatch, 65_536, context_window = 32_768) == 32_768


def test_a_saved_connection_falls_back_to_its_catalog_window(monkeypatch):
    assert _route(monkeypatch, None, catalog = 200_000) == 200_000


def test_an_unknown_window_still_lists_every_tool(monkeypatch):
    assert _route(monkeypatch, None) is None


def test_a_later_turn_keeps_the_tools_the_thread_loaded(monkeypatch):
    restored = []

    def mcp_restored_names(messages, tools, ctx):
        restored.append(ctx)
        return ("mcp__srv__ping",)

    async def select(*args, **kwargs):
        return [_SEARCH_SPEC]

    monkeypatch.setattr(tools_mod, "mcp_restored_names", mcp_restored_names)
    run = _route(monkeypatch, 65_536, select = select)
    assert restored == [65_536]
    assert run.loaded_mcp_tools == ("mcp__srv__ping",)


def test_a_local_gguf_with_the_same_window_does_not_price_the_listing(monkeypatch):
    from routes import inference as inf

    local = SimpleNamespace(
        is_loaded = True, context_length = 65_536, count_chat_tokens = lambda *a, **k: 1
    )
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: local)
    # Outside an external request the same backend is used to price text.
    assert tools_mod._loaded_token_counter(65_536) is not None

    async def select(*args, **kwargs):
        raise _Selected(tools_mod._loaded_token_counter(65_536))

    assert _route(monkeypatch, 65_536, select = select) is None
