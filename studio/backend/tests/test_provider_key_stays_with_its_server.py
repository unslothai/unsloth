# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A saved API key is only sent to the server it was entered for."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi import HTTPException

from auth import storage as auth_storage
from core.inference import key_exchange
from models.providers import ProviderModelsRequest, ProviderUpdate
from routes import providers as providers_route
from storage import credential_secrets, providers_db

SAVED = "https://a.example/v1"


@pytest.fixture(autouse = True)
def saved_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", None)
    for store in (providers_db, credential_secrets):
        monkeypatch.setattr(store, "studio_db_path", lambda: tmp_path / "studio.db")
        monkeypatch.setattr(store, "ensure_dir", lambda _path: None)
        monkeypatch.setattr(store, "_schema_ready", set())
    monkeypatch.setattr(providers_route, "validate_provider_base_url", lambda url: url.rstrip("/"))
    monkeypatch.setattr(key_exchange, "decrypt_api_key", lambda envelope: "sk-" + envelope)
    _save(SAVED)


def _save(
    url,
    key = "sk-old",
    headers = None,
    provider_type = "custom",
):
    providers_db.delete_provider("row")
    credential_secrets.delete_provider_api_key("row")
    providers_db.create_provider(
        id = "row",
        provider_type = provider_type,
        display_name = "A",
        base_url = url,
        extra_headers = headers,
    )
    if key:
        credential_secrets.save_provider_api_key("row", key)


def _update(**fields):
    return asyncio.run(
        providers_route.update_provider_config(
            "row", ProviderUpdate(**fields), credential = ("alice", None), via_api_key = False
        )
    )


def _state():
    row = providers_db.get_provider("row")
    return row["base_url"], credential_secrets.get_provider_api_key("row")


@pytest.mark.parametrize(
    "url",
    [
        "https://b.example/v1",
        "https://a.example.evil.test/v1",
        "http://a.example/v1",
        "https://a.example:8443/v1",
        "https://a.example@b.example/v1",
    ],
)
def test_another_server_needs_a_key_of_its_own(url):
    with pytest.raises(HTTPException) as refused:
        _update(base_url = url, display_name = "B")
    assert refused.value.status_code == 400 and "another server" in refused.value.detail
    assert _state() == (SAVED, "sk-old")
    assert providers_db.get_provider("row")["display_name"] == "A"

    assert _update(base_url = url, encrypted_api_key = "new").has_api_key
    assert _state() == (url, "sk-new")
    _save(SAVED)
    assert not _update(base_url = url, clear_api_key = True).has_api_key
    assert _state() == (url, None)


@pytest.mark.parametrize(
    "fields",
    [
        {"display_name": "Renamed"},
        {"base_url": SAVED, "display_name": "Renamed"},
        {"base_url": "https://a.example/other/v2"},
        {"base_url": "https://A.example:443/v1"},
        {"base_url": None, "is_enabled": False},
    ],
)
def test_the_same_server_keeps_its_key(fields):
    assert _update(**fields).has_api_key
    assert _state() == (fields.get("base_url") or SAVED, "sk-old")


@pytest.mark.parametrize(
    ("saved", "sent"),
    [
        ("http://[0:0:0:0:0:0:0:1]:8000/v1", "http://[::1]:8000/v1"),
        ("https://b\u00fccher.example/v1", "https://xn--bcher-kva.example/v1"),
        ("https://A.example:443/v1/", "https://a.example/v1"),
        ("http://127.1:8000/v1", "http://127.0.0.1:8000/v1"),
    ],
)
def test_another_spelling_of_the_same_server_keeps_its_key(saved, sent):
    _save(saved)
    assert _update(base_url = sent, display_name = "Renamed").has_api_key
    assert _state() == (sent, "sk-old")


def test_a_built_in_connection_without_an_address_uses_the_default_one():
    _save("", provider_type = "openai")
    assert _update(base_url = "https://api.openai.com/v1").has_api_key
    _save("", provider_type = "openai")
    with pytest.raises(HTTPException):
        _update(base_url = "https://b.example/v1")


def test_a_connection_without_a_key_moves_freely():
    _save(SAVED, key = None)
    _update(base_url = "http://b.example/v1")
    assert _state() == ("http://b.example/v1", None)


def test_saved_headers_can_hold_a_key_too():
    _save(SAVED, key = None, headers = {"X-Key": "secret"})
    with pytest.raises(HTTPException) as refused:
        _update(base_url = "https://b.example/v1", encrypted_api_key = "new")
    assert "extra headers" in refused.value.detail
    _update(base_url = "https://b.example/v1", extra_headers = {"X-Key": "other"})
    assert providers_db.get_provider("row")["extra_headers"] == {"X-Key": "other"}


def test_the_new_server_never_sees_the_old_key():
    seen = {}

    def serve(name):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.setdefault(name, []).append(self.headers.get("Authorization"))
                body = json.dumps({"data": [{"id": "m"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target = server.serve_forever, daemon = True).start()
        return server, f"http://127.0.0.1:{server.server_port}/v1"

    def list_models():
        payload = ProviderModelsRequest(provider_type = "custom", provider_id = "row")
        return asyncio.run(
            providers_route.list_provider_models(payload, _current_subject = "a", via_api_key = False)
        )

    (a, url_a), (b, url_b) = serve("a"), serve("b")
    try:
        _save(url_a)
        list_models()
        try:
            _update(base_url = url_b)
        except HTTPException:
            pass
        list_models()
    finally:
        for server in (a, b):
            server.shutdown()
            server.server_close()
    assert "Bearer sk-old" in seen["a"]
    assert "Bearer sk-old" not in seen.get("b", [])
