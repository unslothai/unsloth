# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import external_provider
from routes import providers


@pytest.fixture
def catalog(monkeypatch):
    config = {
        "provider_type": "openai",
        "base_url": "https://api.openai.com/v1",
        "display_name": "OpenAI",
        "is_enabled": True,
        "models": ["gpt-5.5"],
        "extra_headers": {"OpenAI-Project": "proj-test"},
        "shared_by_owner": False,
    }
    state = {"response": httpx.Response(200, json = {"data": []}), "requests": [], "key": "test"}
    monkeypatch.setattr(providers.providers_db, "get_provider", lambda _id: config.copy())
    monkeypatch.setattr(providers.providers_db, "get_own_provider", lambda _id: config.copy())
    monkeypatch.setattr(providers.providers_db, "is_owner_shared_provider", lambda _id: False)
    monkeypatch.setattr(providers, "resolve_provider_api_key_or_400", lambda *a, **k: state["key"])

    def handle(request):
        state["requests"].append(request)
        return state["response"]

    async_client = httpx.AsyncClient(transport = httpx.MockTransport(handle))
    monkeypatch.setattr(external_provider, "_client", lambda: async_client)
    app = FastAPI()
    app.include_router(providers.router, prefix = "/providers")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with TestClient(app) as client:
        yield client, config, state


def test_fetches_live_openai_models_and_filters_by_capability_and_shutdown(catalog):
    client, config, state = catalog
    today = datetime.now(timezone.utc).date()
    tomorrow = (today + timedelta(days = 1)).isoformat()
    state["response"] = httpx.Response(
        200,
        json = {
            "data": [
                {"id": "gpt-realtime-2.1-mini", "shutdown_date": None},
                {"id": "gpt-4o-mini-tts", "shutdown_date": tomorrow},
                {"id": "tts-1", "shutdown_date": today.isoformat()},
                {"id": "gpt-5.5"},
                {"id": "gpt-realtime-whisper"},
                {"id": ["tts-1-hd"]},
            ]
        },
    )
    response = client.get("/providers/openai/speech-models")
    assert response.status_code == 200, response.text
    assert response.json() == [
        {"id": "gpt-realtime-2.1-mini", "max_speed": 1.5, "shutdown_date": None},
        {"id": "gpt-4o-mini-tts", "max_speed": 4, "shutdown_date": tomorrow},
    ]
    (request,) = state["requests"]
    assert (request.method, str(request.url)) == ("GET", "https://api.openai.com/v1/models")
    assert request.headers["Authorization"] == "Bearer test"
    assert request.headers["OpenAI-Project"] == "proj-test"

    state["response"] = httpx.Response(200, json = {"data": []})
    assert client.get("/providers/openai/speech-models").json() == []


def test_chat_catalog_still_filters_openai_speech_models(catalog):
    client, _, state = catalog
    state["response"] = httpx.Response(
        200,
        json = {
            "data": [
                {"id": "gpt-realtime-2.1-mini"},
                {"id": "tts-1"},
                {"id": "gpt-5.5"},
            ]
        },
    )
    response = client.post("/providers/models", json = {"provider_type": "openai"})
    assert response.status_code == 200, response.text
    assert [model["id"] for model in response.json()] == ["gpt-5.5"]


@pytest.mark.parametrize(
    "override",
    [
        {"base_url": "https://api.openai.com.example.test/v1"},
        {"base_url": "https://example.openai.azure.com/openai/v1"},
        {"base_url": "https://api.openai.com:8443/v1"},
        {"provider_type": "custom"},
        {"is_enabled": False},
    ],
)
def test_rejects_ineligible_connections_before_using_their_key(catalog, monkeypatch, override):
    client, config, state = catalog
    config.update(override)
    monkeypatch.setattr(
        providers, "resolve_provider_api_key_or_400", lambda *a, **k: pytest.fail("read key")
    )
    assert client.get("/providers/openai/speech-models").status_code == 400
    assert state["requests"] == []


def test_refused_base_url_is_a_400_before_using_the_key(catalog, monkeypatch):
    client, _, state = catalog

    def refuse(_url):
        raise ValueError("Provider base URL resolves to a private address.")

    monkeypatch.setattr(providers, "validate_provider_base_url", refuse)
    monkeypatch.setattr(
        providers, "resolve_provider_api_key_or_400", lambda *a, **k: pytest.fail("read key")
    )
    response = client.get("/providers/openai/speech-models")
    assert response.status_code == 400 and "private address" in response.text
    assert state["requests"] == []


def test_shared_connection_without_speech_models_skips_the_owner_key(catalog, monkeypatch):
    client, config, state = catalog
    config["shared_by_owner"] = True
    monkeypatch.setattr(
        providers, "resolve_provider_api_key_or_400", lambda *a, **k: pytest.fail("read key")
    )
    assert client.get("/providers/openai/speech-models").json() == []
    assert state["requests"] == []


def test_catalog_failure_and_missing_key_have_distinct_errors(catalog):
    client, _, state = catalog
    state["key"] = ""
    missing = client.get("/providers/openai/speech-models")
    assert missing.status_code == 400 and state["requests"] == []
    state["key"] = "test"
    state["response"] = httpx.Response(403, text = "sensitive upstream error")
    refused = client.get("/providers/openai/speech-models")
    assert refused.status_code == 502 and "sensitive upstream error" not in refused.text


def test_remote_api_key_cannot_trigger_credentialed_lookup(catalog):
    client, _, state = catalog
    client.app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert client.get("/providers/openai/speech-models").status_code == 403
    assert state["requests"] == []


def test_edit_during_key_resolution_prevents_the_lookup(catalog, monkeypatch):
    client, config, state = catalog

    def resolve(*args, **kwargs):
        config["base_url"] = "https://example.test/v1"
        return "new-key"

    monkeypatch.setattr(providers, "resolve_provider_api_key_or_400", resolve)
    assert client.get("/providers/openai/speech-models").status_code == 409
    assert state["requests"] == []
