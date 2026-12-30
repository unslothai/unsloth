# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage as auth_storage
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import external_provider, server_models
from routes import providers as providers_route
from storage import credential_secrets, providers_db

KEY = "sk-very-secret-26685"
KINDS = ["llama_swap", "llama_server", "ollama", "lm_studio"]


class FakeServer:
    def __init__(self, kind):
        self.kind, self.loaded, self.calls = kind, {"org/a:Q4"}, []
        self.behave = lambda method, path: None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _answer(self, method):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size)) if size else None
                fake.calls.append((method, self.path, body, self.headers.get("Authorization")))
                code, answer, headers = fake.behave(method, self.path) or (
                    *fake.answer(method, self.path, body),
                    {},
                )
                data = json.dumps(answer).encode()
                self.send_response(code)
                for name, value in {**headers, "Content-Length": str(len(data))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._answer("GET")

            def do_POST(self):
                self._answer("POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target = self.httpd.serve_forever, daemon = True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def answer(self, method, path, body):
        every = ["org/a:Q4", "org/b:Q8"]
        on = lambda m: m in self.loaded
        post = method == "POST"
        if self.kind == "llama_swap":
            if path == "/running":
                return 200, {
                    "running": [{"model": m, "state": "ready"} for m in sorted(self.loaded)]
                }
            if path in ("/models", "/v1/models"):
                return 200, {"data": [{"id": m, "object": "model"} for m in every]}
            if post and path.startswith("/api/models/unload/"):
                self.loaded.discard(unquote(path.removeprefix("/api/models/unload/")))
                return 200, "OK"
        if self.kind == "llama_server":
            if path == "/models":
                state = lambda m: {"value": "loaded" if on(m) else "unloaded"}
                return 200, {"data": [{"id": m, "status": state(m)} for m in every]}
            if post and path == "/models/load":
                self.loaded.add(body["model"])
                return 200, {"success": True}
            if post and path == "/models/unload?wait=1":
                self.loaded.discard(body["model"])
                return 200, {"success": True}
        if self.kind == "ollama":
            if path == "/api/ps":
                return 200, {"models": [{"name": m, "model": m} for m in sorted(self.loaded)]}
            if path == "/api/tags":
                embed = {"name": "embed:latest", "capabilities": ["embedding"]}
                cloud = {"name": "gpt-oss:120b-cloud", "remote_host": "https://ollama.com:443"}
                return 200, {"models": [*({"name": m} for m in every), embed, cloud]}
            if post and path == "/api/generate":
                (self.loaded.discard if body.get("keep_alive") == 0 else self.loaded.add)(
                    body["model"]
                )
                return 200, {"done": True}
        if self.kind == "lm_studio":
            if path == "/api/v1/models":
                ids = lambda m: [{"id": m}, {"id": f"{m}:2"}] if on(m) else []
                return 200, {"models": [{"key": m, "loaded_instances": ids(m)} for m in every]}
            if post and path == "/api/v1/models/load":
                self.loaded.add(body["model"])
                return 200, {"status": "loaded"}
            if post and path == "/api/v1/models/unload":
                self.loaded.discard(body["instance_id"].removesuffix(":2"))
                return 200, {}
        return 404, {"error": "not found"}


@pytest.fixture
def fake(request):
    server = FakeServer(getattr(request, "param", "llama_server"))
    yield server
    server.httpd.shutdown()
    server.httpd.server_close()


@pytest.fixture
def api(tmp_path, monkeypatch, fake):
    monkeypatch.setattr(auth_storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", None)
    for store in (providers_db, credential_secrets):
        monkeypatch.setattr(store, "studio_db_path", lambda: tmp_path / "studio.db")
        monkeypatch.setattr(store, "ensure_dir", lambda _path: None)
        monkeypatch.setattr(store, "_schema_ready", set())
    monkeypatch.setattr(external_provider, "_http_client", httpx.AsyncClient(trust_env = False))
    app = FastAPI()
    app.include_router(providers_route.router, prefix = "/api/providers")
    app.dependency_overrides = {
        get_current_subject: lambda: "unsloth",
        authenticated_via_api_key: lambda: False,
    }
    with TestClient(app) as client:
        client.app = app
        save(fake)
        yield client


def save(
    fake,
    provider_type = None,
    url = None,
):
    providers_db.delete_provider("row")
    providers_db.create_provider(
        id = "row",
        provider_type = provider_type or ("ollama" if fake.kind == "ollama" else "custom"),
        display_name = "Mine",
        base_url = url or fake.url,
    )
    credential_secrets.save_provider_api_key("row", KEY)


URL = "/api/providers/row/server-models"


def states(response):
    assert response.status_code == 200, response.text
    return {row["id"]: row["state"] for row in response.json()["models"]}


@pytest.mark.parametrize("fake", KINDS, indirect = True)
def test_a_model_is_listed_unloaded_and_loaded(api, fake):
    listed = api.get(URL)
    can_load = fake.kind != "llama_swap"
    assert listed.json()["server"] == fake.kind
    assert listed.json()["can_load"] is can_load
    rest = {"org/b:Q8": "unloaded"} if can_load else {}
    assert states(listed) == {"org/a:Q4": "loaded", **rest}

    gone = states(api.post(f"{URL}/unload", json = {"model": "org/a:Q4"}))
    assert fake.loaded == set()
    assert gone == ({"org/a:Q4": "unloaded", **rest} if can_load else {})
    if fake.kind == "lm_studio":
        sent = [body for method, _, body, _ in fake.calls if method == "POST"]
        assert sent == [{"instance_id": "org/a:Q4"}, {"instance_id": "org/a:Q4:2"}]

    loaded = api.post(f"{URL}/load", json = {"model": "org/b:Q8"})
    if can_load:
        assert states(loaded)["org/b:Q8"] == "loaded"
        assert fake.loaded == {"org/b:Q8"}
    else:
        assert loaded.status_code == 404
    assert {auth for *_, auth in fake.calls} == {f"Bearer {KEY}"}
    assert KEY not in listed.text + loaded.text


@pytest.mark.parametrize("fake", ["ollama"], indirect = True)
def test_ollama_behind_a_custom_connection_is_recognised(api, fake):
    save(fake, "custom")
    assert api.get(URL).json()["server"] == "ollama"


@pytest.mark.parametrize("fake", ["ollama"], indirect = True)
def test_an_embedding_model_of_an_older_ollama_loads(api, fake):
    def older(method, path):
        if path == "/api/generate":
            return 400, {"error": "does not support generate"}, {}
        if path == "/api/embed":
            fake.loaded.add("org/b:Q8")
            return 200, {"embeddings": []}, {}
        return None

    fake.behave = older
    assert states(api.post(f"{URL}/load", json = {"model": "org/b:Q8"}))["org/b:Q8"] == "loaded"


def test_an_unload_waits_for_the_model_to_leave(api, fake, monkeypatch):
    monkeypatch.setattr(server_models, "_UNLOADED_POLL_S", 0.05)
    lists = []

    def slow(method, path):
        if method == "POST":
            lists.clear()
            return 200, {"success": True}, {}
        if path == "/models":
            lists.append(path)
            if len(lists) == 3:
                fake.loaded.clear()
        return None

    fake.behave = slow
    gone = states(api.post(f"{URL}/unload", json = {"model": "org/a:Q4"}))
    assert gone["org/a:Q4"] == "unloaded"
    fake.loaded = {"org/a:Q4"}
    fake.behave = lambda method, path: (200, {}, {}) if method == "POST" else None
    assert states(api.post(f"{URL}/unload", json = {"model": "org/a:Q4"}))["org/a:Q4"] == "unloading"


def test_a_starting_and_a_failed_model_are_told_apart(api, fake):
    status = {"value": "loading"}
    fake.behave = lambda method, path: (
        (200, {"data": [{"id": "m", "status": status}]}, {}) if path == "/models" else None
    )
    assert states(api.get(URL)) == {"m": "loading"}
    status = {"value": "unloaded", "failed": True, "exit_code": 1}
    assert states(api.get(URL)) == {"m": "failed"}


def test_any_other_server_answers_without_a_list(api, fake):
    fake.behave = lambda method, path: (
        (200, {"object": "list", "data": [{"id": "gpt"}]}, {})
        if path == "/models"
        else (404, {}, {})
    )
    assert api.get(URL).json() == {"server": None, "can_load": False, "models": []}
    save(fake, "vllm")
    fake.calls.clear()
    assert api.get(URL).json()["server"] is None
    assert fake.calls == []


@pytest.mark.parametrize("fake", KINDS, indirect = True)
def test_a_server_error_shows_its_status_and_never_the_key(api, fake, capfd, caplog):
    fake.behave = lambda method, path: (
        (500, {"error": f"bad key {KEY}"}, {}) if method == "POST" else None
    )
    answer = api.post(f"{URL}/unload", json = {"model": "org/a:Q4"})
    assert (answer.status_code, answer.json()["detail"]) == (502, "The server answered HTTP 500.")
    fake.behave = lambda method, path: (401, {}, {}) if method == "POST" else None
    answer = api.post(f"{URL}/unload", json = {"model": "org/a:Q4"})
    assert answer.json()["detail"] == "The server rejected the API key."
    out = capfd.readouterr()
    assert KEY not in answer.text + out.out + out.err + caplog.text


def test_a_silent_or_missing_server_is_an_error_in_time(api, fake, monkeypatch):
    monkeypatch.setattr(server_models, "_STATE_TIMEOUT_S", 0.3)
    monkeypatch.setattr(server_models, "_UNLOAD_TIMEOUT_S", 0.3)
    fake.behave = lambda method, path: time.sleep(1.5) if method == "POST" else None
    answer = api.post(f"{URL}/unload", json = {"model": "org/a:Q4"})
    assert (answer.status_code, answer.json()["detail"]) == (
        502,
        "The server took too long to answer.",
    )
    fake.behave = lambda method, path: time.sleep(1.5)
    assert api.get(URL).status_code == 502
    fake.behave = lambda method, path: time.sleep(1.5) if path == "/running" else None
    assert api.get(URL).json()["server"] == "llama_server"
    save(fake, url = "http://127.0.0.1:9/v1")
    answer = api.get(URL)
    assert answer.status_code == 502 and "Couldn't reach" in answer.json()["detail"]


def test_a_redirect_is_not_followed(api, fake):
    other = FakeServer("llama_server")
    fake.behave = lambda method, path: (
        (307, {}, {"Location": other.url.removesuffix("/v1") + path}) if method == "POST" else None
    )
    answer = api.post(f"{URL}/unload", json = {"model": "org/a:Q4"})
    other.httpd.shutdown()
    other.httpd.server_close()
    assert (answer.status_code, answer.json()["detail"]) == (502, "The server answered HTTP 307.")
    assert other.calls == []


def test_only_a_listed_model_reaches_the_server(api, fake):
    for model in ("nope", "../../x", "http://evil.example"):
        assert api.post(f"{URL}/load", json = {"model": model}).status_code == 404
    assert api.post(f"{URL}/unload", json = {"model": ""}).status_code == 422
    assert not [call for call in fake.calls if call[0] == "POST"]


def test_only_the_owner_in_the_interface_may_ask(api, fake, monkeypatch):
    fake.calls.clear()
    api.app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert api.get(URL).status_code == 403
    assert api.post(f"{URL}/unload", json = {"model": "org/a:Q4"}).status_code == 403
    api.app.dependency_overrides[authenticated_via_api_key] = lambda: False
    monkeypatch.setattr(providers_route.account_access, "managed_account", lambda: True)
    assert api.get(URL).status_code == 403
    assert api.post(f"{URL}/load", json = {"model": "org/b:Q8"}).status_code == 403
    assert fake.calls == []


def test_a_disabled_or_unknown_connection_is_not_asked(api, fake):
    fake.calls.clear()
    providers_db.update_provider("row", is_enabled = False)
    assert api.get(URL).status_code == 400
    assert api.get("/api/providers/none/server-models").status_code == 404
    assert fake.calls == []
