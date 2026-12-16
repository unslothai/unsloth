# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import external_provider
from core.inference.external_provider import parse_voice_listing
from core.inference.openai_realtime_speech import OPENAI_SPEECH_VOICES
from routes import providers


@pytest.fixture
def voices(monkeypatch):
    config = {
        "provider_type": "unsloth_studio",
        "base_url": "http://192.168.0.116:8888/v1",
        "display_name": "MacBook-Air",
        "is_enabled": True,
        "models": ["Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF"],
        "extra_headers": None,
        "shared_by_owner": False,
    }
    state = {"response": httpx.Response(200, json = {"voices": []}), "requests": []}
    monkeypatch.setattr(providers.providers_db, "get_provider", lambda _id: dict(config))
    monkeypatch.setattr(providers.providers_db, "get_own_provider", lambda _id: dict(config))
    monkeypatch.setattr(providers.providers_db, "is_owner_shared_provider", lambda _id: False)
    monkeypatch.setattr(
        providers, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-unsloth-x"
    )
    monkeypatch.setattr(providers, "validate_provider_base_url", lambda url: url)

    def handle(request):
        state["requests"].append(request)
        response = state["response"]
        if callable(response):
            return response(request)
        if isinstance(response, Exception):
            raise response
        return response

    async_client = httpx.AsyncClient(transport = httpx.MockTransport(handle))
    monkeypatch.setattr(external_provider, "_client", lambda: async_client)
    app = FastAPI()
    app.include_router(providers.router, prefix = "/providers")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with TestClient(app) as client:
        yield client, config, state


def test_a_remote_unsloth_lists_its_saved_voices_by_id(voices):
    client, _, state = voices
    saved = [{"id": "v1", "name": "Narrator", "url": "/v1/x"}, {"id": "v2", "name": "Pirate"}]
    state["response"] = httpx.Response(200, json = {"voices": saved})
    response = client.get("/providers/mac/voices")
    assert response.json() == [{"id": "v1", "name": "Narrator"}, {"id": "v2", "name": "Pirate"}]
    (request,) = state["requests"]
    assert str(request.url) == "http://192.168.0.116:8888/v1/audio/voices"
    assert request.headers["Authorization"] == "Bearer sk-unsloth-x"


@pytest.mark.parametrize("workflows, saved", [(["speak"], False), (["speak", "clone"], True)])
def test_built_in_speakers_come_first_and_saved_clips_need_clone(voices, workflows, saved):
    client, _, state = voices

    def handle(request):
        if request.url.path.endswith("/models"):
            data = [
                {"id": "other", "audio_voices": ["nope"]},
                {
                    "id": "kokoro",
                    "audio_voices": ["af_bella", "am_adam"],
                    "audio_workflows": workflows,
                },
            ]
            return httpx.Response(200, json = {"data": data})
        return httpx.Response(200, json = {"voices": [{"id": "v1", "name": "Narrator"}]})

    state["response"] = handle
    rows = client.get("/providers/mac/voices", params = {"model": "kokoro"}).json()
    assert [row["id"] for row in rows] == ["af_bella", "am_adam"] + (["v1"] if saved else [])


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, json = {"detail": "Not Found"}),
        httpx.Response(200, text = "<html>"),
        httpx.Response(200, json = {"data": "nope"}),
        httpx.ConnectError("refused"),
    ],
)
def test_a_server_without_a_voice_list_suggests_nothing(voices, response):
    client, _, state = voices
    state["response"] = response
    answer = client.get("/providers/k/voices")
    assert (answer.status_code, answer.json()) == (200, [])


@pytest.mark.parametrize(
    "model, missing",
    [
        ("", set()),
        ("tts-1", {"ballad", "verse", "marin", "cedar"}),
        ("tts-1-hd", {"ballad", "verse", "marin", "cedar"}),
        ("gpt-realtime-2.1-mini", {"fable", "nova", "onyx"}),
        ("gpt-4o-mini-tts", set()),
    ],
)
def test_direct_openai_lists_the_models_voices_without_a_request(voices, model, missing):
    client, config, state = voices
    config.update(provider_type = "openai", base_url = "https://api.openai.com/v1")
    rows = client.get("/providers/o/voices", params = {"model": model}).json()
    assert set(OPENAI_SPEECH_VOICES) - {row["id"] for row in rows} == missing
    assert state["requests"] == []


def test_a_disabled_connection_is_refused(voices):
    client, config, state = voices
    config["is_enabled"] = False
    assert client.get("/providers/k/voices").status_code == 400
    assert state["requests"] == []


def test_voice_listing_shapes():
    # Studio objects, Kokoro-FastAPI name lists (deduped), junk skipped, capped at 500.
    listed = parse_voice_listing(["a", {"voice_id": "b"}, {"name": "c"}, "a", 3, {"id": " "}])
    assert [v["id"] for v in listed] == ["a", "b", "c"]
    assert parse_voice_listing({"voices": None}) == []
    assert len(parse_voice_listing({"voices": [f"v{i}" for i in range(900)]})) == 500


def test_a_shared_connection_lists_voices_only_for_granted_models(voices):
    client, config, state = voices
    config["shared_by_owner"] = True
    for params in ({"model": "not-shared"}, {}, {"model": "  "}):
        assert client.get("/providers/mac/voices", params = params).status_code == 403
    assert state["requests"] == []


@pytest.mark.parametrize("entry, saved", [({}, False), ({"audio_workflows": ["clone"]}, True)])
def test_a_shared_connection_lists_saved_voices_only_for_a_cloning_model(voices, entry, saved):
    client, config, state = voices
    config["shared_by_owner"] = True
    granted = config["models"][0]

    def handle(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json = {"data": [{"id": granted, **entry}]})
        return httpx.Response(200, json = {"voices": [{"id": "v1", "name": "Narrator"}]})

    state["response"] = handle
    rows = client.get("/providers/mac/voices", params = {"model": granted}).json()
    assert [row["id"] for row in rows] == (["v1"] if saved else [])
