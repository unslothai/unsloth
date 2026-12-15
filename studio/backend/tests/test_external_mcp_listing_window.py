# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""External connections size the MCP listing against the served window, so a large catalog is searched."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from core.inference import external_provider as ep_mod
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


def _custom_server(
    models: dict | None,
    health: dict | None,
    delay: dict | None = None,
    hits: list | None = None,
):
    """A custom server: ``None`` for a path answers 404, ``delay`` maps a path to a stall in seconds."""
    delay = delay or {}

    async def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if hits is not None:
            hits.append(path)
        await asyncio.sleep(delay.get(path, 0.0))
        body = {"/v1/models": models, "/health": health}.get(path)
        return httpx.Response(200 if body is not None else 404, json = body or {})

    return lambda: httpx.AsyncClient(transport = httpx.MockTransport(respond))


def _strata_client(monkeypatch, **server):
    for cache in (
        ep_mod._served_windows,
        ep_mod._listed_windows,
        ep_mod._served_engines,
        ep_mod._served_health,
    ):
        cache.clear()
    monkeypatch.setattr(ep_mod, "_client", _custom_server(**server))
    return ep_mod.ExternalProviderClient("custom", "http://127.0.0.1:9/v1", "")


_LISTING = {"data": [{"id": "qwen4", "owned_by": "strata"}]}
_STRATA_HEALTH = {"service": "strata", "status": "ok", "loaded": True, "max_context": 262_144}


@pytest.mark.parametrize(
    "models",
    [_LISTING, None, {"data": []}],
    ids = ["listing without a window", "no /models", "empty /models"],
)
def test_a_strata_connection_reports_its_health_window(monkeypatch, models):
    client = _strata_client(monkeypatch, models = models, health = _STRATA_HEALTH)
    assert _drive(client.served_context_window("qwen4")) == 262_144


def test_an_unrecognised_custom_server_has_no_window(monkeypatch):
    client = _strata_client(monkeypatch, models = _LISTING, health = None)
    assert _drive(client.served_context_window("qwen4")) is None


def test_a_stalled_template_read_does_not_hold_back_the_window(monkeypatch):
    monkeypatch.setattr(ep_mod, "_SERVED_WINDOW_TIMEOUT_S", 0.5)
    client = _strata_client(
        monkeypatch, models = _LISTING, health = _STRATA_HEALTH, delay = {"/props": 5.0}
    )
    started = time.monotonic()
    assert _drive(client.served_context_window("qwen4")) == 262_144
    assert time.monotonic() - started < 0.5


def test_a_stalled_health_is_probed_once_per_request(monkeypatch):
    monkeypatch.setattr(ep_mod, "_SERVED_WINDOW_TIMEOUT_S", 0.2)
    hits = []
    client = _strata_client(
        monkeypatch, models = _LISTING, health = _STRATA_HEALTH, delay = {"/health": 5.0}, hits = hits
    )

    async def window_then_template():
        # The order the external route reads them in.
        return await client.served_context_window("qwen4"), await client.served_engine("qwen4")

    started = time.monotonic()
    window, (engine, _template) = _drive(window_then_template())
    assert (window, engine) == (None, None)
    assert hits.count("/health") == 1
    assert time.monotonic() - started < 1.0


def test_a_stalled_listing_does_not_hold_back_the_health_window(monkeypatch):
    monkeypatch.setattr(ep_mod, "_SERVED_WINDOW_TIMEOUT_S", 0.3)
    client = _strata_client(
        monkeypatch, models = _LISTING, health = _STRATA_HEALTH, delay = {"/v1/models": 5.0}
    )
    started = time.monotonic()
    assert _drive(client.served_context_window("qwen4")) == 262_144
    assert time.monotonic() - started < 1.0
    # The window is what gets cached, so the next request defers too without probing again.
    assert _drive(client.served_context_window("qwen4")) == 262_144


def test_a_cancelled_request_does_not_hide_the_window_from_the_next(monkeypatch):
    hits = []
    client = _strata_client(
        monkeypatch, models = _LISTING, health = _STRATA_HEALTH, delay = {"/health": 0.3}, hits = hits
    )

    async def cancel_then_retry():
        first = asyncio.ensure_future(client.served_context_window("qwen4"))
        while "/health" not in hits:
            await asyncio.sleep(0.01)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        return await client.served_context_window("qwen4")

    assert _drive(cancel_then_retry()) == 262_144


def test_an_expired_health_window_is_not_reused_when_the_refresh_fails(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request = request)

    monkeypatch.setattr(
        ep_mod, "_client", lambda: httpx.AsyncClient(transport = httpx.MockTransport(refuse))
    )
    client = ep_mod.ExternalProviderClient("custom", "http://127.0.0.1:9/v1", "")
    key = (client.base_url, client._credential_digest(), "qwen4")
    ep_mod._served_health.clear()
    ep_mod._served_health[key] = (time.monotonic() - 1, "strata", 262_144)
    assert _drive(client.served_engine_window("qwen4")) is None
