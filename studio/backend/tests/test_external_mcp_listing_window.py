# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""External connections size the MCP listing against the served window, so a large catalog is searched."""

from __future__ import annotations

import asyncio
import threading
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
    api_type = "chat_completions",
    engine = None,
    template = None,
    saved = {},
    **overrides,
):
    """Runs the external route for a saved custom connection until it selects tools or enters the loop."""
    from models.inference import ChatCompletionRequest
    from routes import inference as inf
    from routes import providers
    from core.inference.external_provider import ExternalProviderClient

    class _Client:
        supports_mcp_match_exchange = ExternalProviderClient.supports_mcp_match_exchange

        def __init__(self, **kwargs):
            self.provider_type = kwargs.get("provider_type")
            self.api_type = api_type
            self._engine = SimpleNamespace(id = engine) if engine else None
            self._served_as = None

        async def ask_ahead(self, model, **questions):
            return None

        async def served_context_window(self, model):
            return served

        async def served_model_reads_images(self, model):
            return None

        async def served_engine(self, model):
            return None, template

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
            "api_type": api_type,
            "display_name": "Saved connection",
            "is_enabled": True,
            **saved,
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


@pytest.mark.parametrize(
    "engine, api_type, stable",
    [
        ("strata", "chat_completions", True),
        ("strata", "responses", False),
        (None, "chat_completions", False),
    ],
)
def test_only_supported_engines_keep_a_stable_listing_between_matches(
    monkeypatch, engine, api_type, stable
):
    async def select(*args, **kwargs):
        return [_SEARCH_SPEC]

    monkeypatch.setattr(tools_mod, "mcp_match_exchange", lambda messages, tools: None)
    run = _route(
        monkeypatch,
        65_536,
        select = select,
        api_type = api_type,
        engine = engine,
        thread_id = "chat",
    )
    assert run.mcp_match_exchange == ({} if stable else None)


@pytest.mark.parametrize(
    "provider_type, api_type, hold, stable",
    [
        ("custom", "chat_completions", True, True),
        ("vllm", "chat_completions", True, True),
        ("ollama", "chat_completions", True, True),
        ("custom", "chat_completions", False, False),
        ("custom", "responses", True, False),
        ("mistral", "chat_completions", True, False),
    ],
)
def test_a_saved_connection_can_ask_for_a_stable_listing(
    tmp_path, monkeypatch, provider_type, api_type, hold, stable
):
    from auth import storage as auth_storage
    from models.providers import ProviderCreate, ProviderUpdate
    from routes import providers
    from storage import providers_db

    async def select(*args, **kwargs):
        return [_SEARCH_SPEC]

    monkeypatch.setattr(auth_storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(providers_db, "_schema_ready", set())
    signed_in = dict(credential = ("alice", None), via_api_key = False)
    new = ProviderCreate(
        provider_type = provider_type,
        display_name = "Mine",
        base_url = "http://127.0.0.1:8080/v1",
        api_type = api_type,
        hold_mcp_tools = hold,
    )
    created = _drive(providers.create_provider_config(new, **signed_in))
    renamed = ProviderUpdate(display_name = "Renamed")
    _drive(providers.update_provider_config(created.id, renamed, **signed_in))
    saved = providers_db.get_provider(created.id)
    monkeypatch.setattr(tools_mod, "mcp_match_exchange", lambda messages, tools: None)
    run = _route(
        monkeypatch,
        65_536,
        select = select,
        api_type = api_type,
        saved = saved,
        thread_id = "chat",
    )
    assert run.mcp_match_exchange == ({"may_drop_calls": True} if stable else None)


_OPENS_NO_THOUGHT_AFTER_TOOLS = """{%- for m in messages %}<{{ m.role }}>{{ m.content }}
{% endfor -%}
{%- if add_generation_prompt and messages[-1].role != "tool" %}<assistant>
{%- if enable_thinking %}<think>{% endif %}{% endif %}"""


@pytest.mark.parametrize(
    "template, thinking, costs",
    [
        (_OPENS_NO_THOUGHT_AFTER_TOOLS, True, True),
        (_OPENS_NO_THOUGHT_AFTER_TOOLS, False, False),
        (
            _OPENS_NO_THOUGHT_AFTER_TOOLS.replace('and messages[-1].role != "tool" ', ""),
            True,
            False,
        ),
    ],
)
def test_matches_that_would_cost_the_reasoning_are_marked(monkeypatch, template, thinking, costs):
    async def select(*args, **kwargs):
        return [_SEARCH_SPEC]

    names = ["mcp__srv__ping", "mcp__srv__over_the_cap"]
    exchange = {"events": [], "messages": [{"role": "tool"}], "names": names}
    monkeypatch.setattr(tools_mod, "mcp_match_exchange", lambda messages, tools: exchange)
    monkeypatch.setattr(tools_mod, "mcp_restored_names", lambda *args: tuple(names[:1]))
    run = _route(
        monkeypatch,
        65_536,
        select = select,
        engine = "strata",
        template = template,
        thread_id = "chat",
        enable_thinking = thinking,
    )
    assert run.mcp_match_exchange.get("costs_thinking", False) is costs
    assert run.loaded_mcp_tools == ("mcp__srv__ping",)


def test_a_held_listing_does_not_hide_whether_the_reply_starts_in_a_thought():
    from routes.inference import _upstream_tool_healing_context

    class _Client:
        async def served_engine(self, model):
            return None, _OPENS_NO_THOUGHT_AFTER_TOOLS

    _, closers_for = _drive(_upstream_tool_healing_context(_Client(), "custom", "m", None))
    body = {"messages": [{"role": "user", "content": "hi"}], "tools": [_SEARCH_SPEC] * 2}
    for thinking, closers in ((True, ("</think>",)), (False, ())):
        body["chat_template_kwargs"] = {"enable_thinking": thinking, "tools": [_SEARCH_SPEC]}
        assert closers_for(body) == closers


@pytest.mark.parametrize("engine", ["strata", "llama_cpp"])
def test_deferred_schema_only_reaches_the_llama_parser(monkeypatch, engine):
    import json

    import httpx

    from core.inference import external_provider
    from core.inference.external_provider import ExternalProviderClient
    from core.inference.external_tool_transport import OAICompatTransport

    bodies = []

    def handle(request):
        if request.method == "GET":
            if request.url.path == "/health" and engine == "strata":
                return httpx.Response(200, json = {"service": "strata"})
            if request.url.path == "/props" and engine == "llama_cpp":
                return httpx.Response(200, json = {"default_generation_settings": {}})
            return httpx.Response(404)
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content = b"data: [DONE]\n\n")

    async def go():
        async with httpx.AsyncClient(transport = httpx.MockTransport(handle)) as http:
            monkeypatch.setattr(external_provider, "_http_client", http)
            client = ExternalProviderClient(
                provider_type = "custom", base_url = f"http://{engine}.example/v1", api_key = ""
            )
            await client.served_engine("local")
            assert client.supports_mcp_match_exchange
            for name in ("ping", "pong"):
                extra = {"type": "function", "function": {"name": f"mcp__srv__{name}"}}
                transport = OAICompatTransport(client, model = "local")
                transport.grammar_tools = [_SEARCH_SPEC, extra]
                async for _ in transport.stream(
                    messages = [{"role": "user", "content": name}],
                    tools = [_SEARCH_SPEC],
                    tool_choice = None,
                    cancel_event = threading.Event(),
                ):
                    pass

    _drive(go())
    assert len(bodies) == 2
    for body, name in zip(bodies, ("ping", "pong")):
        if engine == "llama_cpp":
            assert body["tools"][-1]["function"]["name"] == f"mcp__srv__{name}"
            assert body["chat_template_kwargs"]["tools"] == [_SEARCH_SPEC]
        else:
            assert body["tools"] == [_SEARCH_SPEC]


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
