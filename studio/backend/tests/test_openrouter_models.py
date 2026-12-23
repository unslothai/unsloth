# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import time

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient
from core.inference.provider_model_capabilities import provider_model_capabilities
from core.inference.providers import get_provider_info
from models.providers import ProviderTestRequest
from routes import providers as providers_route

CATALOG = {
    "data": [
        {
            "id": "old/chat",
            "created": 100,
            "context_length": 8192,
            "architecture": {"output_modalities": ["text"]},
            "endpoints": ["/api/v1/chat/completions"],
        },
        {
            "id": "new/chat",
            "created": 300,
            "context_length": 131072,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "endpoints": ["/api/v1/chat/completions", "/api/v1/messages"],
            "reasoning": {"supported_efforts": ["low", "high"], "mandatory": False},
            "top_provider": {"max_completion_tokens": 32768},
            "supported_parameters": ["reasoning", "tools"],
        },
        {
            "id": "new/chat:batch",
            "created": 300,
            "architecture": {"output_modalities": ["text"]},
            "endpoints": [],
        },
        {
            "id": "some/image-gen",
            "created": 200,
            "architecture": {"output_modalities": ["image"]},
            "endpoints": ["/api/v1/chat/completions"],
        },
        {"id": "legacy/no-metadata", "created": 50},
    ]
}


@pytest.fixture
def catalog_server(monkeypatch):
    state = {"calls": 0, "fail": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        await asyncio.sleep(0.01)
        assert request.url.path == "/api/v1/models"
        if state["fail"]:
            return httpx.Response(503)
        return httpx.Response(200, json = CATALOG)

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})
    return state


def _expire_catalog():
    for key, (_, models) in ep_mod._openrouter_catalog.items():
        ep_mod._openrouter_catalog[key] = (0.0, models)


def _client(api_key: str = "") -> ExternalProviderClient:
    return ExternalProviderClient(
        provider_type = "openrouter",
        base_url = "https://openrouter.ai/api/v1",
        api_key = api_key,
    )


def test_registry_uses_live_catalog_and_names_no_model():
    info = get_provider_info("openrouter")
    assert info.get("model_list_mode", "remote") == "remote"
    assert "default_models" not in info


def test_the_routers_own_models_and_latest_aliases_lead_the_list(monkeypatch):
    listed = [
        ("acme/new", 400),
        ("~acme/chat-latest", 100),
        ("openrouter/auto", 50),
        ("~other/pro-latest", 300),
        ("openrouter/free", 200),
        ("acme/old", 10),
    ]
    payload = {
        "data": [
            {
                "id": model_id,
                "created": created,
                "architecture": {"output_modalities": ["text"]},
                "endpoints": ["/api/v1/chat/completions"],
            }
            for model_id, created in listed
        ]
    }
    monkeypatch.setattr(
        ep_mod,
        "_http_client",
        httpx.AsyncClient(
            transport = httpx.MockTransport(lambda _request: httpx.Response(200, json = payload))
        ),
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})
    models = asyncio.run(_client().list_models())
    assert [m["id"] for m in models] == [
        "openrouter/free",
        "openrouter/auto",
        "~other/pro-latest",
        "~acme/chat-latest",
        "acme/new",
        "acme/old",
    ]


def test_filters_non_chat_models_and_sorts_newest_first(catalog_server):
    models = asyncio.run(_client().list_models())
    assert [m["id"] for m in models] == ["new/chat", "old/chat", "legacy/no-metadata"]
    assert models[0]["context_length"] == 131072


def test_keeps_metadata_for_model_capabilities(catalog_server):
    models = asyncio.run(_client().list_models())
    caps = {c["id"]: c for c in provider_model_capabilities("openrouter", models)}
    assert caps["new/chat"]["input_modalities"] == ["text"]
    assert caps["new/chat"]["reasoning"]["supported_efforts"] == ["low", "high"]
    assert caps["new/chat"]["max_output_tokens"] == 32768
    assert caps["new/chat"]["supported_parameters"] == ["reasoning", "tools"]


def test_catalog_is_cached_across_clients(catalog_server):
    async def run():
        await asyncio.gather(*(_client().list_models() for _ in range(5)))
        await _client().list_models()

    asyncio.run(run())
    assert catalog_server["calls"] == 1


def test_catalog_cache_is_scoped_to_the_api_key(catalog_server):
    async def run():
        await _client("key-a").list_models()
        await _client("key-b").list_models()
        await _client("key-a").list_models()

    asyncio.run(run())
    assert catalog_server["calls"] == 2


def test_serves_stale_catalog_and_backs_off_when_refresh_fails(catalog_server):
    first = asyncio.run(_client().list_models())
    _expire_catalog()
    catalog_server["fail"] = True
    assert asyncio.run(_client().list_models()) == first
    assert asyncio.run(_client().list_models()) == first
    assert catalog_server["calls"] == 2


def test_a_slow_catalog_does_not_block_another_key(monkeypatch):
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") == "Bearer slow":
            await release.wait()
        return httpx.Response(200, json = CATALOG)

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})

    async def run():
        slow = asyncio.create_task(_client("slow").list_models())
        await asyncio.sleep(0)
        fast = await asyncio.wait_for(_client("fast").list_models(), timeout = 1)
        release.set()
        await slow
        return fast

    assert [m["id"] for m in asyncio.run(run())][0] == "new/chat"


def test_raises_when_no_cache_and_fetch_fails(catalog_server):
    catalog_server["fail"] = True
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(_client().list_models())


def test_connection_test_does_not_pass_on_a_cached_catalog(catalog_server, monkeypatch):
    monkeypatch.setattr(providers_route, "validate_provider_base_url", lambda url: url)
    monkeypatch.setattr(providers_route, "resolve_provider_api_key_or_400", lambda *a, **k: "")
    request = ProviderTestRequest(provider_type = "openrouter")
    assert asyncio.run(providers_route.test_provider(request, "tester", False)).success
    catalog_server["fail"] = True
    result = asyncio.run(providers_route.test_provider(request, "tester", False))
    assert not result.success


def test_mcp_images_follow_the_models_dev_catalog_per_model(monkeypatch):
    """A vision model reached through OpenRouter gets browser screenshots; a text one does not."""
    from core.inference.provider_model_capabilities import trim_models_dev_catalog
    from routes.inference import _external_takes_mcp_images

    catalog = trim_models_dev_catalog(
        {
            "openrouter": {
                "models": {
                    "anthropic/claude-sonnet-4.6": {"modalities": {"input": ["text", "image"]}},
                    "deepseek/deepseek-chat": {"modalities": {"input": ["text"]}},
                }
            }
        }
    )
    monkeypatch.setattr(
        providers_route, "_model_catalog_cache", {"fetched_at": 0, "providers": catalog}
    )
    info = get_provider_info("openrouter")
    vision = info["supports_vision"]

    for model in (
        "anthropic/claude-sonnet-4.6",
        "~anthropic/claude-sonnet-4.6",
        "anthropic/claude-sonnet-4.6:nitro",
    ):
        assert _external_takes_mcp_images("openrouter", vision, model, info) is True, model
    for model in ("deepseek/deepseek-chat", "deepseek/deepseek-chat:free", "some/unlisted"):
        assert _external_takes_mcp_images("openrouter", vision, model, info) is False, model


def test_live_listing_answers_for_models_models_dev_does_not_list(monkeypatch):
    """OpenRouter's own /models answers first, so a model models.dev has not caught up with still sees."""
    listing = {
        "data": [
            {"id": "fresh/vision", "architecture": {"input_modalities": ["text", "image"]}},
            {"id": "fresh/text", "architecture": {"input_modalities": ["text"]}},
            {"id": "~fresh/latest", "architecture": {"input_modalities": ["text", "image"]}},
        ]
    }
    state = {"fail": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503) if state["fail"] else httpx.Response(200, json = listing)

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})
    monkeypatch.setattr(ep_mod, "_openrouter_inputs_retry_at", {})
    monkeypatch.setattr(ep_mod, "_openrouter_refreshes", {})
    client = _client("key")

    for model in ("fresh/vision", "~fresh/vision", "fresh/vision:free"):
        assert asyncio.run(client.openrouter_model_inputs(model)) == ["text", "image"], model
    assert asyncio.run(client.openrouter_model_inputs("~fresh/latest:nitro")) == ["text", "image"]
    assert asyncio.run(client.openrouter_model_inputs("fresh/text")) == ["text"]
    assert asyncio.run(client.openrouter_model_inputs("not/listed")) is None
    other = ExternalProviderClient(
        provider_type = "openai", base_url = "https://x.test/v1", api_key = "k"
    )
    assert asyncio.run(other.openrouter_model_inputs("fresh/vision")) is None

    # A listing that cannot be fetched is no answer, so models.dev decides.
    state["fail"] = True
    assert asyncio.run(_client("other-key").openrouter_model_inputs("fresh/vision")) is None


def test_custom_gateway_model_inputs_use_exact_ids_and_one_listing(monkeypatch):
    listing = {
        "data": [
            {
                "id": "deepseek/deepseek-v4.1-flash:free",
                "architecture": {"input_modalities": ["text"]},
            },
            {"id": "vision/model", "architecture": {"input_modalities": ["text", "image"]}},
        ]
    }
    paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json = listing)

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})
    monkeypatch.setattr(ep_mod, "_openrouter_inputs_retry_at", {})
    monkeypatch.setattr(ep_mod, "_openrouter_refreshes", {})
    client = ExternalProviderClient(
        provider_type = "custom", base_url = "https://gw.example/v1", api_key = "k"
    )
    assert asyncio.run(client.model_input_modalities("deepseek/deepseek-v4.1-flash:free")) == [
        "text"
    ]
    # A custom gateway id is exact: `:free` never falls back to a base model.
    assert asyncio.run(client.model_input_modalities("vision/model:free")) is None
    assert asyncio.run(client.model_input_modalities("vision/model")) == ["text", "image"]
    assert paths == ["/v1/models"]
    assert asyncio.run(client.openrouter_model_inputs("vision/model")) is None


def test_a_stalled_listing_costs_one_timeout_not_one_per_turn(monkeypatch):
    """A refresh that times out serves the stale listing and backs off; with nothing cached the
    lookup backs off too, so the next tool turn does not wait again."""
    listing = {
        "data": [{"id": "fresh/vision", "architecture": {"input_modalities": ["text", "image"]}}]
    }
    state = {"calls": 0, "stall": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["stall"]:
            # What a real transport raises once the request's timeout passes; MockTransport has none.
            raise httpx.ReadTimeout("stalled", request = request)
        return httpx.Response(200, json = listing)

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})
    monkeypatch.setattr(ep_mod, "_openrouter_inputs_retry_at", {})
    monkeypatch.setattr(ep_mod, "_openrouter_refreshes", {})
    monkeypatch.setattr(ep_mod, "_OPENROUTER_INPUTS_WAIT_S", 0.2)

    async def lookups(client, n):
        return [await client.openrouter_model_inputs("fresh/vision") for _ in range(n)]

    client = _client("key")
    assert asyncio.run(lookups(client, 1)) == [["text", "image"]]
    _expire_catalog()
    state["stall"], state["calls"] = True, 0
    assert asyncio.run(lookups(client, 2)) == [["text", "image"]] * 2
    assert state["calls"] == 1, "the second turn reuses the stale listing during backoff"

    state["calls"] = 0
    assert asyncio.run(lookups(_client("uncached-key"), 2)) == [None, None]
    assert state["calls"] == 1, "with nothing cached the lookup backs off instead of waiting again"


def _lookup_state(monkeypatch, handler):
    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ep_mod, "_openrouter_catalog", {})
    monkeypatch.setattr(ep_mod, "_openrouter_catalog_locks", {})
    monkeypatch.setattr(ep_mod, "_openrouter_inputs_retry_at", {})
    monkeypatch.setattr(ep_mod, "_openrouter_refreshes", {})
    monkeypatch.setattr(ep_mod, "_OPENROUTER_INPUTS_WAIT_S", 0.2)


_VISION_LISTING = {
    "data": [{"id": "fresh/vision", "architecture": {"input_modalities": ["text", "image"]}}]
}


def test_concurrent_chats_share_one_failed_refresh_and_a_later_success_wins(monkeypatch):
    state = {"calls": 0, "fail": True}

    async def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        await asyncio.sleep(0.05)
        if state["fail"]:
            raise httpx.ReadTimeout("stalled", request = request)
        return httpx.Response(200, json = _VISION_LISTING)

    _lookup_state(monkeypatch, handler)

    async def scenario():
        chats = [_client("key") for _ in range(3)]
        first = await asyncio.gather(*(c.openrouter_model_inputs("fresh/vision") for c in chats))
        calls_after_failure = state["calls"]
        state["fail"] = False
        await _client("key").list_models()
        later = await chats[0].openrouter_model_inputs("fresh/vision")
        return first, calls_after_failure, later

    first, calls_after_failure, later = asyncio.run(scenario())
    assert first == [None, None, None]
    assert calls_after_failure == 1, "three concurrent lookups make one request"
    assert later == ["text", "image"], "a fresh listing answers before the failure backoff"


def test_one_deadline_covers_a_slow_body_and_the_lock_wait(monkeypatch):
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.6)
        return httpx.Response(200, json = _VISION_LISTING)

    _lookup_state(monkeypatch, slow)

    async def scenario():
        client = _client("key")
        started = time.monotonic()
        missed = await client.openrouter_model_inputs("fresh/vision")
        waited = time.monotonic() - started
        # The refresh was not cancelled: it fills the cache, and that answers the next turn.
        await asyncio.sleep(0.8)
        filled = await client.openrouter_model_inputs("fresh/vision")

        # A refresh held elsewhere (the model picker) is waited on within the same deadline.
        other = _client("other-key")
        lock = ep_mod._openrouter_catalog_locks.setdefault(
            other._openrouter_cache_key(), asyncio.Lock()
        )
        async with lock:
            started = time.monotonic()
            behind_lock = await other.openrouter_model_inputs("fresh/vision")
            lock_wait = time.monotonic() - started
        return missed, waited, filled, behind_lock, lock_wait

    missed, waited, filled, behind_lock, lock_wait = asyncio.run(scenario())
    assert missed is None and waited < 0.5, waited
    assert filled == ["text", "image"]
    assert behind_lock is None and lock_wait < 0.5, lock_wait


def test_a_finished_refresh_releases_its_client(monkeypatch):
    """The registry only shares a refresh while it runs: a failed one's traceback holds the client."""
    import gc
    import weakref

    async def unavailable(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    _lookup_state(monkeypatch, unavailable)

    async def scenario():
        client = _client("key")
        assert await client.openrouter_model_inputs("fresh/vision") is None
        assert ep_mod._openrouter_refreshes == {}
        return weakref.ref(client)

    released = asyncio.run(scenario())
    gc.collect()
    assert released() is None

    async def newer_entry_survives():
        loop = asyncio.get_running_loop()
        old, new = loop.create_future(), loop.create_future()
        old.set_result([])
        ep_mod._openrouter_refreshes["k"] = new
        ep_mod._forget_openrouter_refresh("k", old)
        assert ep_mod._openrouter_refreshes["k"] is new
        new.set_result([])
        ep_mod._forget_openrouter_refresh("k", new)
        assert "k" not in ep_mod._openrouter_refreshes

    asyncio.run(newer_entry_survives())


def test_the_live_listing_outranks_models_dev_in_the_gate(monkeypatch):
    from core.inference.provider_model_capabilities import trim_models_dev_catalog
    from routes.inference import _external_takes_mcp_images as gate

    catalog = trim_models_dev_catalog(
        {"openrouter": {"models": {"old/vision": {"modalities": {"input": ["text", "image"]}}}}}
    )
    monkeypatch.setattr(
        providers_route, "_model_catalog_cache", {"fetched_at": 0, "providers": catalog}
    )
    info = get_provider_info("openrouter")
    vision = info["supports_vision"]

    assert gate("openrouter", vision, "fresh/vision", info, live_inputs = ["text", "image"]) is True
    assert gate("openrouter", vision, "fresh/vision", info) is False
    assert gate("openrouter", vision, "old/vision", info, live_inputs = ["text"]) is False
    assert gate("openrouter", vision, "old/vision", info) is True
