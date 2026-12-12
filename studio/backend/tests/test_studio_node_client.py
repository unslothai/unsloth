# SPDX-License-Identifier: MIT-0

import asyncio

import httpx
import pytest

from core.inference import external_provider as ep
from core.inference.external_provider import ExternalProviderClient


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def _client(
    monkeypatch,
    handler,
    *,
    api_key = "",
):
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    monkeypatch.setattr(
        ep, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(record))
    )
    client = ExternalProviderClient("custom", "http://studio.example/v1", api_key)
    return client, requests


def test_studio_health_verifies_identity_without_inventing_auth(monkeypatch):
    def handler(request):
        assert request.url.path == "/api/health"
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            json = {"service": "Unsloth UI Backend", "studio_root_id": "a" * 64},
        )

    client, requests = _client(monkeypatch, handler)
    health = _run(client.studio_health())

    assert health["studio_root_id"] == "a" * 64
    assert len(requests) == 1


def test_studio_health_rejects_an_openai_compatible_non_studio_server(monkeypatch):
    client, _ = _client(monkeypatch, lambda _request: httpx.Response(200, json = {"data": []}))

    with pytest.raises(ValueError, match = "not an Unsloth Studio node"):
        _run(client.studio_health())


def test_studio_health_allows_a_source_install_without_an_install_id(monkeypatch):
    client, _ = _client(
        monkeypatch,
        lambda _request: httpx.Response(
            200, json = {"service": "Unsloth UI Backend", "studio_root_id": ""}
        ),
    )

    assert _run(client.studio_health())["studio_root_id"] == ""


@pytest.mark.parametrize("action", ["load", "unload"])
def test_studio_lifecycle_uses_the_management_api_outside_v1(monkeypatch, action):
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == f"/models/{action}"
        assert request.headers["authorization"] == "Bearer node-secret"
        assert request.read() == b'{"model":"unsloth/test"}'
        return httpx.Response(200, json = {"success": True, "model": "unsloth/test"})

    client, requests = _client(monkeypatch, handler, api_key = "node-secret")

    result = _run(client.manage_studio_model(action, "unsloth/test"))

    assert result["success"] is True
    assert len(requests) == 1


def test_studio_lifecycle_requires_confirmation(monkeypatch):
    client, _ = _client(
        monkeypatch,
        lambda _request: httpx.Response(200, json = {"success": False}),
    )

    with pytest.raises(ValueError, match = "did not confirm"):
        _run(client.manage_studio_model("load", "m"))


def test_studio_lifecycle_rejects_an_unknown_action_before_network():
    client = ExternalProviderClient("custom", "http://studio.example/v1", "")

    with pytest.raises(ValueError, match = "Unknown Studio model action"):
        _run(client.manage_studio_model("restart", "m"))
