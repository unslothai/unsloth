# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""External connections size the MCP listing against the served window, so a large catalog is searched."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference import tools as tools_mod


def _drive(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class _Selected(Exception):
    """_select_request_tools was reached; carries the listing window set before it."""


def _proxy_window(
    monkeypatch,
    served,
    catalog = None,
    **overrides,
):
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
    monkeypatch.setattr(providers, "cached_catalog_model_context", lambda *a: catalog)

    async def select(*args, **kwargs):
        raise _Selected(tools_mod._MCP_LISTING_CONTEXT_TOKENS.get())

    monkeypatch.setattr(inf, "_select_request_tools", select)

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
    with pytest.raises(_Selected) as excinfo:
        _drive(inf._proxy_to_external_provider(ChatCompletionRequest(**fields), request, "t"))
    return excinfo.value.args[0]


@pytest.fixture(autouse = True)
def _clean_policy():
    from state.tool_policy import reset_tool_policy

    reset_tool_policy()
    tools_mod._MCP_LISTING_CONTEXT_TOKENS.set(None)
    yield
    reset_tool_policy()


def test_the_served_window_sizes_the_listing(monkeypatch):
    assert _proxy_window(monkeypatch, 65_536) == 65_536


def test_a_smaller_configured_window_wins(monkeypatch):
    assert _proxy_window(monkeypatch, 65_536, context_window = 32_768) == 32_768


def test_the_catalog_window_is_the_fallback(monkeypatch):
    assert _proxy_window(monkeypatch, None, catalog = 200_000) == 200_000


def test_an_unknown_window_still_lists_every_tool(monkeypatch):
    assert _proxy_window(monkeypatch, None) is None


def _custom_server(health_status: int, health: dict):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            # No meta.n_ctx or max_model_len, as Strata's listing.
            return httpx.Response(200, json = {"data": [{"id": "qwen4", "owned_by": "strata"}]})
        if request.url.path == "/health":
            return httpx.Response(health_status, json = health)
        return httpx.Response(404, json = {})

    return lambda: httpx.AsyncClient(transport = httpx.MockTransport(respond))


def _served_window(monkeypatch, health_status, health):
    for cache in (ep_mod._served_windows, ep_mod._listed_windows, ep_mod._served_engines):
        cache.clear()
    monkeypatch.setattr(ep_mod, "_client", _custom_server(health_status, health))
    client = ep_mod.ExternalProviderClient("custom", "http://127.0.0.1:9/v1", "")
    return _drive(client.served_context_window("qwen4"))


def test_a_strata_connection_reports_its_health_window(monkeypatch):
    health = {"service": "strata", "status": "ok", "loaded": True, "max_context": 262_144}
    assert _served_window(monkeypatch, 200, health) == 262_144


def test_an_unrecognised_custom_server_has_no_window(monkeypatch):
    assert _served_window(monkeypatch, 404, {}) is None
