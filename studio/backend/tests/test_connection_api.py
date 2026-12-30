# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A signed-in owner grants one saved chat model to one ordinary key."""

import http.server
import json
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage
from auth.authentication import create_access_token
from storage import credential_secrets, providers_db
from utils.model_aliases import ModelAliasMiddleware

from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .test_external_provider_sampling_over_the_wire import _Server
from .test_remote_unsloth_peer import Peer

SETTINGS = "/api/settings/connection-models"
CHAT = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "hello"}]
OWNER = storage.DEFAULT_ADMIN_USERNAME


def bearer(raw):
    return {"Authorization": f"Bearer {raw}"}


@pytest.fixture
def upstream():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body["model"], self.headers.get("Authorization")))
            chunk = {
                "id": "chatcmpl-test",
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
            }
            data = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target = server.serve_forever, args = (0.02,), daemon = True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", seen
        finally:
            server.shutdown()


@pytest.fixture
def client(owner_auth, upstream, monkeypatch):
    from routes import inference, settings

    async def local_catalog(quant_pins = False, stale_ok = False):
        return [{"id": "local", "object": "model", "loaded": True}]

    monkeypatch.setattr(inference, "_openai_catalog_objects", local_catalog)
    monkeypatch.setattr(inference, "_openai_model_objects", lambda: [])
    monkeypatch.setattr(
        credential_secrets, "get_or_create_credential_encryption_key", lambda: b"k" * 32
    )
    providers_db.create_provider("box", "custom", "Home GPU", upstream[0], ["org/model:1", "other"])
    credential_secrets.save_provider_api_key("box", "test-provider-key")
    app = FastAPI()
    app.add_middleware(ModelAliasMiddleware)
    app.include_router(settings.router, prefix = "/api/settings")
    app.include_router(inference.router, prefix = "/v1")
    with TestClient(app) as client:
        client.headers.update(bearer(create_access_token(OWNER)))
        yield client


def grant(
    client,
    key,
    enabled = True,
    name = None,
):
    if name is None:
        response = client.get(SETTINGS)
        assert response.status_code == 200, response.text
        name = next(k for k, v in response.json()["models"].items() if v["model"] == "org/model:1")
    response = client.patch(SETTINGS, json = {"key_id": key["id"], "model": name, "enabled": enabled})
    assert response.status_code == 200, response.text
    return name


def listed(client, headers):
    res = client.get("/v1/models", headers = headers)
    assert res.status_code == 200, res.text
    return [m["id"] for m in res.json()["data"]]


@pytest.mark.parametrize("access", ["inference", "full"])
def test_grant_discovery_and_revocation(client, upstream, access):
    raw, key = storage.create_api_key(OWNER, "IDE", access = access)
    other = bearer(storage.create_api_key(OWNER, "other")[0])
    headers = bearer(raw)
    assert listed(client, headers) == ["local"]
    name = grant(client, key)
    assert listed(client, headers) == ["local", name]
    assert listed(client, other) == ["local"]
    assert listed(client, {}) == ["local"]
    assert client.get("/v1/models/" + name, headers = headers).json()["id"] == name
    assert client.get("/v1/models/" + name, headers = other).status_code == 404
    body = {"model": name, "messages": MESSAGES}
    assert client.post(CHAT, headers = other, json = body).status_code == 404
    assert (
        client.post(CHAT, headers = headers, json = dict(body, external_model = "other")).status_code
        == 400
    )
    assert not upstream[1]
    response = client.post(CHAT, headers = headers, json = body)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "hi"
    assert response.json()["model"] == name
    assert upstream[1] == [("/v1/chat/completions", "org/model:1", "Bearer test-provider-key")]
    grant(client, key, False, name)
    assert listed(client, headers) == ["local"]
    assert client.post(CHAT, headers = headers, json = body).status_code == 404
    assert len(upstream[1]) == 1


@pytest.mark.parametrize("path", [CHAT, "/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("saved_key", [False, True])
def test_connection_stream(client, upstream, path, saved_key):
    if not saved_key:
        credential_secrets.delete_provider_api_key("box")
    raw, key = storage.create_api_key(OWNER, "script", access = "inference")
    name = grant(client, key)
    body = (
        {"input": "hello"}
        if path.endswith("responses")
        else {"messages": MESSAGES, "max_tokens": 32}
    )
    response = client.post(path, headers = bearer(raw), json = dict(body, model = name, stream = True))
    assert response.status_code == 200, response.text
    assert "hi" in response.text
    assert name in response.text
    expected = "Bearer test-provider-key" if saved_key else None
    assert upstream[1] == [("/v1/chat/completions", "org/model:1", expected)]


def test_only_owner_sessions_manage_grants(client):
    raw, key = storage.create_api_key(OWNER, "regular")
    special = [
        storage.create_api_key(OWNER, "internal", internal = True)[1],
        storage.create_api_key(OWNER, "start", purpose = storage.UNSLOTH_START_API_KEY_PURPOSE)[1],
        storage.create_api_key(OWNER, "expired", expires_at = "2020-01-01T00:00:00+00:00")[1],
    ]
    data = client.get(SETTINGS).json()
    assert [k["id"] for k in data["keys"]] == [key["id"]]
    assert raw not in json.dumps(data)
    assert "test-provider-key" not in json.dumps(data)
    body = {"key_id": key["id"], "model": next(iter(data["models"])), "enabled": True}
    assert client.get(SETTINGS, headers = bearer(raw)).status_code == 403
    assert client.patch(SETTINGS, headers = bearer(raw), json = body).status_code == 403
    for row in special:
        assert client.patch(SETTINGS, json = dict(body, key_id = row["id"])).status_code == 404
    storage.revoke_api_key(OWNER, key["id"])
    assert client.patch(SETTINGS, json = body).status_code == 404


def test_only_saved_chat_models_and_distinct_connections(client, upstream):
    for kind in [
        "openai_codex",
        "github_copilot",
        "claude_agent",
        "opencode_go",
        "typesafe",
        "lemonade",
    ]:
        providers_db.create_provider(kind, kind, "Excluded", upstream[0], ["model"])
    providers_db.create_provider(
        "d", "custom", "Decision", upstream[0], ["model"], api_type = "systemone"
    )
    providers_db.create_provider("v", "vllm", "Other GPU", upstream[0], ["org/model:1"])
    data = client.get(SETTINGS).json()
    assert len(data["models"]) == 3
    assert {v["connection"] for v in data["models"].values()} == {"Home GPU", "Other GPU"}


@pytest.mark.parametrize(
    "change", [{"models": ["other"]}, {"is_enabled": False}, {"base_url": "http://127.0.0.1:1/v1"}]
)
def test_stale_grants_are_unusable_and_removable(client, upstream, change):
    raw, key = storage.create_api_key(OWNER, "app")
    name = grant(client, key)
    providers_db.update_provider("box", **change)
    assert name not in listed(client, bearer(raw))
    assert (
        client.post(
            CHAT, headers = bearer(raw), json = {"model": name, "messages": MESSAGES}
        ).status_code
        == 404
    )
    assert not upstream[1]
    assert (
        client.patch(
            SETTINGS, json = {"key_id": key["id"], "model": name, "enabled": True}
        ).status_code
        == 409
    )
    grant(client, key, False, name)
    assert client.get(SETTINGS).json()["keys"][0]["models"] == []


def test_model_alias_keeps_the_same_grant_and_no_other_route_inherits_it(
    client, upstream, monkeypatch
):
    from utils import model_aliases

    raw, key = storage.create_api_key(OWNER, "app")
    name = grant(client, key)
    monkeypatch.setattr(
        model_aliases, "get_model_aliases", lambda: [{"name": "work", "model": name}]
    )
    assert "work" in listed(client, bearer(raw))
    body = {"model": "work", "messages": MESSAGES}
    assert client.post(CHAT, headers = bearer(raw), json = body).status_code == 200
    assert upstream[1][-1][2] == "Bearer test-provider-key"
    # The pre-existing external:: path and provider_id form keep their original policy.
    for target in ({"model": "external::box::other"}, {"model": "other", "provider_id": "box"}):
        resp = client.post(CHAT, headers = bearer(raw), json = {**body, **target, "stream": True})
        assert resp.status_code == 200, resp.text
        assert upstream[1][-1] == ("/v1/chat/completions", "other", None)
    grant(client, key, False, name)
    assert "work" not in listed(client, bearer(raw))
    assert client.post(CHAT, headers = bearer(raw), json = body).status_code == 404


def test_chat_only_refuses_local_routes(client, upstream):
    raw, key = storage.create_api_key(OWNER, "app")
    name = grant(client, key)
    for path, fields in [
        ("/v1/completions", {"prompt": "hi"}),
        ("/v1/embeddings", {"input": "hi"}),
        ("/v1/messages/count_tokens", {"messages": MESSAGES}),
    ]:
        res = client.post(path, headers = bearer(raw), json = {"model": name, **fields})
        assert res.status_code == 400, res.text
    assert not upstream[1]


@pytest.mark.parametrize("kind", ["llama_cpp", "ollama", "vllm"])
def test_self_hosted_chat_without_a_local_load(client, upstream, kind):
    providers_db.create_provider("remote", kind, "Lab", upstream[0], ["lab/model"])
    raw, key = storage.create_api_key(OWNER, "editor", access = "inference")
    name = next(
        name
        for name, row in client.get(SETTINGS).json()["models"].items()
        if row["connection"] == "Lab"
    )
    grant(client, key, name = name)
    response = client.post(CHAT, headers = bearer(raw), json = {"model": name, "messages": MESSAGES})
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "hi"
    assert ("/v1/chat/completions", "lab/model", None) in upstream[1]


def test_revocation_during_request_preparation_stops_the_send(client, upstream, monkeypatch):
    from core.inference import connection_api

    raw, key = storage.create_api_key(OWNER, "app")
    name = grant(client, key)
    resolve = connection_api.resolve

    def revoke_after_lookup(model):
        target = resolve(model)
        assert storage.set_connection_model_access(OWNER, None, key["id"], model, False)
        return target

    monkeypatch.setattr(connection_api, "resolve", revoke_after_lookup)
    response = client.post(CHAT, headers = bearer(raw), json = {"model": name, "messages": MESSAGES})
    assert response.status_code == 403, response.text
    assert not upstream[1]


def test_remote_unsloth_grant_does_not_run_tools_on_the_peer(client, monkeypatch):
    from core.inference import remote_unsloth

    class ChatPeer(Peer):
        def do_POST(self):
            self.record_post()
            delta = {"content": "hi"}
            self.send_sse([{"choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}]}])

    monkeypatch.setattr(remote_unsloth, "_probe_cache", {})
    raw, key = storage.create_api_key(OWNER, "app", access = "full")
    with _Server(handler = ChatPeer) as peer:
        providers_db.create_provider("peer", "unsloth_studio", "Lab", peer.base_url, ["lab/model"])
        credential_secrets.save_provider_api_key("peer", "test-peer-key")
        models = client.get(SETTINGS).json()["models"]
        name = next(k for k, v in models.items() if v["connection"] == "Lab")
        grant(client, key, name = name)
        body = {"model": name, "messages": MESSAGES, "stream": True}
        tools = {"enable_tools": True, "enabled_tools": ["python"], "permission_mode": "off"}
        headers = {**bearer(raw), "X-Unsloth-Events": "1"}
        response = client.post(CHAT, headers = headers, json = {**body, **tools})
        providers_db.update_provider("peer", remote_tools_only = True)
        refused = client.post(CHAT, headers = headers, json = {**body, **tools})
        plain = client.post(CHAT, headers = headers, json = body)
    assert response.status_code == 200, response.text
    assert "hi" in response.text
    assert refused.status_code == 400
    assert "only without tools" in refused.text
    assert plain.status_code == 200, plain.text
    chats = [b for b in peer.bodies if b["_path"].endswith("/chat/completions")]
    assert len(chats) == 2
    for sent in chats:
        assert sent["_headers"]["authorization"] == "Bearer test-peer-key"
        assert not sent.get("enable_tools") and not sent.get("enabled_tools")
        assert "permission_mode" not in sent


@pytest.mark.parametrize("tools", [False, True])
def test_chat_uses_a_model_a_remote_unsloth_published(client, monkeypatch, tools):
    from core.inference import remote_unsloth

    class ChatPeer(Peer):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            self.record_post()
            delta = {"content": "hi STOP bye"}
            self.send_sse([{"choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}]}])

    monkeypatch.setattr(remote_unsloth, "_probe_cache", {})
    name = "connection::lab-model-0123456789abcdef01234567"
    with _Server(handler = ChatPeer) as peer:
        providers_db.create_provider(
            "peer",
            "unsloth_studio",
            "Lab",
            peer.base_url,
            [name],
            extra_headers = {"X-Gate": "saved"},
        )
        credential_secrets.save_provider_api_key("peer", "test-peer-key")
        # The chat page names a connection's model in both fields.
        body = {
            "model": name,
            "external_model": name,
            "provider_id": "peer",
            "provider_type": "unsloth_studio",
            "messages": MESSAGES,
            "stream": True,
        }
        if tools:
            body.update(enable_tools = True, enabled_tools = ["python"])
        else:
            body["stop"] = ["STOP"]
        events = {"X-Unsloth-Events": "1"}
        response = client.post(CHAT, headers = events, json = body)
        assert response.status_code == 200, response.text
        assert "hi" in response.text
        assert tools or "bye" not in response.text
        # The owner's saved key and headers stay out of reach of an API key sending the same request.
        raw = storage.create_api_key(OWNER, "app")[0]
        client.post(CHAT, headers = {**bearer(raw), **events}, json = body)
    chats = [b for b in peer.bodies if b["_path"].endswith("/chat/completions")]
    assert chats[0]["model"] == name
    assert bool(chats[0].get("enable_tools")) == tools
    sent = [(b["_headers"].get("authorization"), b["_headers"].get("x-gate")) for b in chats]
    assert sent == [("Bearer test-peer-key", "saved"), (None, None)]
