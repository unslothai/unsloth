# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remote Unsloth connections (unslothai/unsloth#20442): handshake + client reading it.

Covers both halves of the contract - what an instance advertises and what a peer concludes
from it - because a mismatch there is exactly how a remote instance ends up looking like a
generic llama.cpp server again.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from core.inference.provider_model_capabilities import (
    MODEL_CAPABILITY_PROVIDERS,
    provider_model_capabilities,
)
from core.inference.providers import PROVIDER_REGISTRY, list_available_providers
from core.inference.remote_unsloth import (
    PROBE_ADVERTISED,
    PROBE_NO_HANDSHAKE,
    PROBE_UNAUTHORIZED,
    PROBE_UNREACHABLE,
    CAPABILITIES_URL_PATH,
    MODEL_ROW_KEY,
    PROBED_ENDPOINTS,
    PROTOCOL_VERSION,
    REMOTE_CAPABILITIES,
    REMOTE_UNSLOTH_PROVIDER_TYPE,
    capability_names,
    decorate_model_rows,
    handshake_url,
    normalize_capabilities,
    normalize_handshake,
    probe_remote_instance_status,
    remote_unsloth_model_capabilities,
)
from routes.unsloth_instance import advertised_endpoints, build_handshake

# keys old cached frontends read off every registry row; do not drop or rename
LEGACY_REGISTRY_KEYS = frozenset(
    {
        "provider_type",
        "display_name",
        "base_url",
        "default_models",
        "model_capabilities",
        "supports_streaming",
        "supports_vision",
        "supports_tool_calling",
        "model_list_mode",
        "auth_kind",
        "base_url_editable",
        "model_ids_editable",
    }
)


def _registry_row() -> dict:
    entry = next(
        row
        for row in list_available_providers(include_hidden = True)
        if row["provider_type"] == REMOTE_UNSLOTH_PROVIDER_TYPE
    )
    return entry


def test_registry_row_is_a_self_hosted_preset():
    info = PROVIDER_REGISTRY[REMOTE_UNSLOTH_PROVIDER_TYPE]
    assert info["display_name"] == "Remote Unsloth"
    # The remote host runs Studio's own tool loop, so local tools stay on for its models.
    assert info["studio_tools"] is True
    assert info["model_list_mode"] == "remote"
    assert LEGACY_REGISTRY_KEYS <= set(_registry_row())


def test_registry_row_stays_hidden_until_bundles_know_it():
    """Same rule as llama.cpp/vLLM/Ollama: the frontend preset renders it, not the row."""
    visible = {row["provider_type"] for row in list_available_providers()}
    assert REMOTE_UNSLOTH_PROVIDER_TYPE not in visible
    assert _registry_row()["hidden"] is True


def test_handshake_advertises_every_known_flag_as_a_bool():
    body = build_handshake(route_paths = ["/v1/models"], probe_live = False)
    assert body["object"] == "unsloth.instance.capabilities"
    assert body["protocol_version"] == PROTOCOL_VERSION
    assert set(body["capabilities"]) == set(REMOTE_CAPABILITIES)
    assert all(isinstance(v, bool) for v in body["capabilities"].values())
    assert body["capability_names"] == capability_names(body["capabilities"])
    assert set(body["endpoints"]) == set(PROBED_ENDPOINTS)


def test_endpoint_advertisement_reads_the_mounted_routes():
    endpoints = advertised_endpoints(["/v1/models", "/v1/embeddings"])
    assert endpoints["/v1/models"] is True
    # Absent must read False: an unknown endpoint cannot be advertised as available.
    assert endpoints["/v1/responses"] is False


def test_a_failing_probe_cannot_fail_the_handshake(monkeypatch):
    """One broken subsystem downgrades its own flag; it never 500s the capability list."""

    def _boom(dotted: str) -> bool:
        if dotted.endswith("studio_tool_loop"):
            raise RuntimeError("sandboxed probe exploded")
        return True

    monkeypatch.setattr("routes.unsloth_instance._module_present", _boom)
    body = build_handshake(route_paths = [], probe_live = False)
    assert body["capabilities"]["tools"] is False
    assert body["capabilities"]["rag"] is True
    assert "tools" in body["probe_errors"]
    assert "RuntimeError" in body["probe_errors"]["tools"]


def test_normalize_capabilities_is_total_and_drops_unknown_names():
    normalized = normalize_capabilities({"tools": 1, "mcp": None, "quantum_teleport": True})
    assert set(normalized) == set(REMOTE_CAPABILITIES)
    assert normalized["tools"] is True and normalized["mcp"] is False
    assert "quantum_teleport" not in normalized


@pytest.mark.parametrize(
    "junk",
    [
        None,
        [],
        {},
        {"object": "list", "data": []},  # an OpenAI-shaped body is not our handshake
        {"object": "unsloth.instance.capabilities"},  # no protocol version
        {"object": "unsloth.instance.capabilities", "protocol_version": True},
        {"object": "unsloth.instance.capabilities", "protocol_version": 0},
    ],
)
def test_normalize_handshake_rejects_anything_that_is_not_one(junk):
    assert normalize_handshake(junk) is None


def test_normalize_handshake_reports_flags_it_does_not_know():
    """A newer remote must not silently confuse an older reader."""
    payload = build_handshake(route_paths = ["/v1/models"], probe_live = False)
    payload["capabilities"]["warp_drive"] = True
    result = normalize_handshake(payload)
    assert result is not None
    assert "warp_drive" not in result["capabilities"]
    assert result["unknown_capabilities"] == ["warp_drive"]


def test_decorating_model_rows_is_additive_only():
    row = {
        "id": "qwen3-14b",
        "object": "model",
        "created": 1,
        "owned_by": "unsloth",
        "loaded": True,
    }
    stamped = decorate_model_rows([row, "junk"], capabilities = {"tools": True, "rag": False})[0]
    for key, value in row.items():
        assert stamped[key] == value, "OpenAI fields must not change"
    assert stamped[MODEL_ROW_KEY]["protocol_version"] == PROTOCOL_VERSION
    assert stamped[MODEL_ROW_KEY]["capabilities"] == ["tools"]


def test_rows_a_server_never_stamped_are_not_credited():
    models = [{"id": "plain-model"}, {"id": ""}, 42]
    assert remote_unsloth_model_capabilities(models) == []


def test_stamped_rows_map_onto_the_provider_capability_shape():
    rows = decorate_model_rows(
        [{"id": "qwen3-14b", "input_modalities": ["text", "image"], "max_output_tokens": 8192}],
        capabilities = {"tools": True, "mcp": True, "rag": False},
    )
    entries = provider_model_capabilities(REMOTE_UNSLOTH_PROVIDER_TYPE, rows)
    assert entries == [
        {
            "id": "qwen3-14b",
            "input_modalities": ["text", "image"],
            "max_output_tokens": 8192,
            "supported_parameters": ["mcp", "tools"],
        }
    ]
    from models.providers import ProviderModelCapabilityInfo

    assert ProviderModelCapabilityInfo(**entries[0]).id == "qwen3-14b"


def test_remote_unsloth_is_capability_probed():
    assert REMOTE_UNSLOTH_PROVIDER_TYPE in MODEL_CAPABILITY_PROVIDERS


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        # A connection stores the OpenAI base, so the handshake hangs off its root.
        ("http://192.168.1.20:8888/v1", "http://192.168.1.20:8888/v1/unsloth/capabilities"),
        ("http://192.168.1.20:8888/v1/", "http://192.168.1.20:8888/v1/unsloth/capabilities"),
        ("https://studio.example.com", "https://studio.example.com/v1/unsloth/capabilities"),
        ("https://studio.example.com/", "https://studio.example.com/v1/unsloth/capabilities"),
    ],
)
def test_handshake_url_works_from_a_v1_or_a_root_base(base_url, expected):
    assert handshake_url(base_url) == expected


async def _probe_with(handler):
    """One probe against a mocked transport; the client is closed by the context manager."""
    async with httpx.AsyncClient(transport = httpx.MockTransport(handler)) as client:
        _, handshake = await probe_remote_instance_status(
            "http://peer.local/v1", "sk-unsloth-x", client = client
        )
        return handshake


def test_probe_reads_a_live_handshake():
    body = build_handshake(route_paths = ["/v1/models"], studio_version = "2026.11.30")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == CAPABILITIES_URL_PATH
        assert request.headers["authorization"] == "Bearer sk-unsloth-x"
        return httpx.Response(200, json = body)

    result = asyncio.run(_probe_with(handler))
    assert result is not None
    assert result["protocol_version"] == PROTOCOL_VERSION
    assert result["studio_version"] == "2026.11.30"
    assert set(result["capabilities"]) == set(REMOTE_CAPABILITIES)


@pytest.mark.parametrize(
    "response",
    [
        None,  # transport error
        httpx.Response(404, text = "not found"),  # pre-handshake build
        httpx.Response(401, text = "unauthorized"),
        httpx.Response(200, text = "<html>cloudflare</html>"),  # a proxy's page
    ],
)
def test_probe_returns_none_when_there_is_no_usable_handshake(response):
    def handler(request: httpx.Request) -> httpx.Response:
        if response is None:
            raise httpx.ConnectError("nothing listening")
        return response

    assert asyncio.run(_probe_with(handler)) is None


async def _probe_status_with(handler):
    async with httpx.AsyncClient(transport = httpx.MockTransport(handler)) as client:
        return await probe_remote_instance_status(
            "http://peer.local/v1", "sk-unsloth-x", client = client
        )


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (None, PROBE_UNREACHABLE),
        (httpx.Response(404, text = "not found"), PROBE_NO_HANDSHAKE),
        (httpx.Response(401, text = "unauthorized"), PROBE_UNAUTHORIZED),
        (httpx.Response(403, text = "forbidden"), PROBE_UNAUTHORIZED),
        (httpx.Response(200, text = "<html>cloudflare</html>"), PROBE_NO_HANDSHAKE),
    ],
)
def test_probe_status_says_why_there_is_no_handshake(response, expected):
    """``None`` cannot tell the UI what to say.

    An older peer is fine to keep using, a dead host is not, and a key that does not work needs
    fixing first - so the reason has to survive the probe instead of collapsing into one value.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if response is None:
            raise httpx.ConnectError("nothing listening")
        return response

    status, handshake = asyncio.run(_probe_status_with(handler))
    assert handshake is None
    assert status == expected


def test_probe_status_reports_an_advertised_peer():
    body = build_handshake(route_paths = [], probe_live = False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json = body)

    status, handshake = asyncio.run(_probe_status_with(handler))
    assert status == PROBE_ADVERTISED
    assert handshake is not None and handshake["protocol_version"] == PROTOCOL_VERSION


def _saved_connection_probe(
    monkeypatch,
    provider_row,
    status,
    handshake = None,
):
    """Drives the saved-connection route directly: the point is its contract, not its wiring."""
    from fastapi import HTTPException

    from routes import providers as providers_routes

    providers_routes._remote_capabilities_cache.clear()
    monkeypatch.setattr(providers_routes, "_own_provider_or_error", lambda pid: provider_row)
    monkeypatch.setattr(providers_routes, "validate_provider_base_url", lambda url: url)
    monkeypatch.setattr(
        providers_routes, "resolve_provider_api_key_or_400", lambda *args, **kwargs: ""
    )
    calls = {"count": 0}

    async def _probe(
        base_url,
        api_key = None,
        timeout = 8.0,
    ):
        calls["count"] += 1
        return status, handshake

    monkeypatch.setattr(providers_routes, "probe_remote_instance_status", _probe)
    try:
        body = asyncio.run(
            providers_routes.read_remote_unsloth_capabilities("conn-1", "subject", False)
        )
    except HTTPException as exc:
        return exc.status_code, None, calls
    return 200, body, calls


_REMOTE_ROW = {
    "id": "conn-1",
    "provider_type": REMOTE_UNSLOTH_PROVIDER_TYPE,
    "base_url": "http://peer.local/v1",
}


def test_only_a_remote_unsloth_connection_can_be_probed(monkeypatch):
    row = dict(_REMOTE_ROW, provider_type = "openai")
    status_code, body, _ = _saved_connection_probe(monkeypatch, row, PROBE_ADVERTISED)
    assert status_code == 400 and body is None


def test_an_advertised_peer_reaches_the_ui_with_its_flags(monkeypatch):
    handshake = normalize_handshake(
        {
            "object": "unsloth.instance.capabilities",
            "protocol_version": PROTOCOL_VERSION,
            "capabilities": {"tools": False, "image_generation": True},
        }
    )
    assert handshake is not None
    status_code, body, _ = _saved_connection_probe(
        monkeypatch, _REMOTE_ROW, PROBE_ADVERTISED, handshake
    )
    assert status_code == 200
    assert body.status == "advertised"
    assert body.capabilities["tools"] is False
    assert body.capabilities["image_generation"] is True
    # The answer arrives as the full known vocabulary, so a client never infers "absent" from a gap.
    assert set(body.capabilities) == set(REMOTE_CAPABILITIES)


def test_a_peer_without_the_route_is_reported_not_empty(monkeypatch):
    """An older build must read as "nothing known", never as "everything off"."""
    status_code, body, _ = _saved_connection_probe(monkeypatch, _REMOTE_ROW, PROBE_NO_HANDSHAKE)
    assert status_code == 200
    assert body.status == "no_handshake"
    assert body.capabilities == {}


def test_one_peer_answer_is_reused_across_a_picker_open(monkeypatch):
    """The composer asks per render; a handshake is cached, a model listing is not."""
    status_code, _, calls = _saved_connection_probe(monkeypatch, _REMOTE_ROW, PROBE_NO_HANDSHAKE)
    assert status_code == 200
    from routes import providers as providers_routes

    asyncio.run(providers_routes.read_remote_unsloth_capabilities("conn-1", "subject", False))
    assert calls["count"] == 1


def test_probe_borrows_a_client_without_closing_it():
    """The connection flow probes, then lists models on the same client."""
    body = build_handshake(route_paths = [], probe_live = False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ok"] = True
        return httpx.Response(200, json = body)

    client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    status, handshake = asyncio.run(
        probe_remote_instance_status("http://peer.local", None, client = client)
    )
    assert status == PROBE_ADVERTISED
    assert handshake is not None and seen.get("ok") is True
    # Still open for the caller's follow-up listing.
    assert not client.is_closed
    asyncio.run(client.aclose())


def test_probe_closes_a_client_it_opened(monkeypatch):
    """An owned client must not leak, or every connection check leaks a transport."""
    body = build_handshake(route_paths = [], probe_live = False)
    opened = {}

    def _client(timeout: float):
        opened["client"] = httpx.AsyncClient(
            transport = httpx.MockTransport(lambda request: httpx.Response(200, json = body))
        )
        return opened["client"]

    monkeypatch.setattr("core.inference.remote_unsloth._new_async_client", _client)
    _, handshake = asyncio.run(probe_remote_instance_status("http://peer.local"))
    assert handshake is not None
    assert opened["client"].is_closed


def test_handshake_body_is_json_serialisable():
    body = build_handshake(route_paths = list(PROBED_ENDPOINTS), probe_live = False)
    assert json.loads(json.dumps(body))["object"] == "unsloth.instance.capabilities"


def test_handshake_response_forbids_caching(monkeypatch):
    """A cached handshake would hide a feature the peer gained, so nothing may keep one."""
    import sys
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from routes import unsloth_instance

    # Mount the router on its own: this checks the response contract, not the whole app, and
    # the probe runs are stubbed so the test does not pay for them.
    monkeypatch.setitem(sys.modules, "main", SimpleNamespace(STUDIO_VERSION = "test"))
    monkeypatch.setattr(
        unsloth_instance,
        "build_handshake",
        lambda **_: {"object": "unsloth.instance.capabilities", "protocol_version": 1},
    )
    app = FastAPI()
    app.include_router(unsloth_instance.router, prefix = "/v1/unsloth")
    app.dependency_overrides[unsloth_instance.get_current_subject] = lambda: "test-subject"

    response = TestClient(app).get("/v1/unsloth/capabilities")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
