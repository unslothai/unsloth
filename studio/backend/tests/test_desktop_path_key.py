# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Desktop app attached to a server it did not start gets the key that server checks grants with."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage
from routes import auth as auth_route
from utils import native_path_leases as leases

URL = "/api/auth/desktop-path-key"
LOCAL = ("127.0.0.1", 50000)


@pytest.fixture(autouse = True)
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(storage, "_api_key_pbkdf2_salt_cache", None)
    monkeypatch.setattr(auth_route, "_LOGIN_BUCKETS", {})
    monkeypatch.setattr(auth_route, "_LOGIN_IP_BUCKETS", {})
    monkeypatch.delenv(leases.LEASE_SECRET_ENV, raising = False)
    for name in ("_CACHED_LEASE_SECRET", "_GENERATED_LEASE_SECRET", "_SCRUB_SAVED_SECRET"):
        monkeypatch.setattr(leases, name, None)
    monkeypatch.setattr(leases, "_USED_NONCES", {})
    storage.create_initial_user(
        username = storage.DEFAULT_ADMIN_USERNAME,
        password = "human-password-123",
        jwt_secret = secrets.token_urlsafe(64),
        must_change_password = False,
    )


@pytest.fixture
def secret():
    return storage.create_desktop_secret()


def _client(peer = LOCAL, base_url = "http://127.0.0.1:8888"):
    app = FastAPI()
    app.include_router(auth_route.router, prefix = "/api/auth")
    return TestClient(app, client = peer, base_url = base_url)


def _key(secret) -> bytes:
    response = _client().post(URL, json = {"secret": secret})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    encoded = response.json()["key"]
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))


def _folder_grant(key: bytes, folder) -> str:
    now = int(time.time() * 1000)
    info = os.stat(folder)
    payload = {
        "version": 1,
        "operation": "link-documents",
        "canonical_path": str(folder.resolve()),
        "path_kind": "document-folder",
        "path_type": "directory",
        "source_kind": "dialog",
        "token_id_hash": "hash",
        "issued_at_ms": now,
        "expires_at_ms": now + 60_000,
        "nonce": secrets.token_hex(8),
        "device_id": f"{info.st_dev:x}",
        "file_id": f"{info.st_ino:x}",
    }
    encode = lambda raw: base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    body = encode(json.dumps(payload).encode())
    return f"{body}.{encode(hmac.new(key, body.encode(), hashlib.sha256).digest())}"


def _verify(grant):
    return leases.verify_native_path_lease(grant, operation = "link-documents")


def test_a_grant_signed_with_the_returned_key_is_accepted_once(secret, tmp_path):
    assert not leases.native_path_leases_supported()
    key = _key(secret)
    assert len(key) == 32
    assert key == _key(secret)
    assert leases.native_path_leases_supported()
    grant = _folder_grant(key, tmp_path)
    assert _verify(grant).canonical_path == tmp_path.resolve()
    with pytest.raises(leases.NativePathLeaseError, match = "already used"):
        _verify(grant)


def test_a_restarted_server_refuses_grants_from_before(secret, tmp_path, monkeypatch):
    grant = _folder_grant(_key(secret), tmp_path)
    _verify(grant)
    monkeypatch.setattr(leases, "_GENERATED_LEASE_SECRET", None)
    monkeypatch.setattr(leases, "_USED_NONCES", {})
    _key(secret)
    with pytest.raises(leases.NativePathLeaseError, match = "signature is invalid"):
        _verify(grant)


def test_a_server_the_app_started_keeps_the_key_it_was_given(secret, monkeypatch):
    given = secrets.token_bytes(32)
    monkeypatch.setenv(leases.LEASE_SECRET_ENV, base64.urlsafe_b64encode(given).decode())
    assert _key(secret) == given


def test_the_key_survives_a_child_start_and_never_reaches_the_child(secret, tmp_path):
    key = _key(secret)
    with leases.native_path_secret_removed_for_child_start():
        assert leases.LEASE_SECRET_ENV not in os.environ
    assert leases.LEASE_SECRET_ENV not in os.environ
    _verify(_folder_grant(key, tmp_path))
    assert leases.run_without_native_path_secret(leases.native_path_leases_supported) is False


@pytest.mark.parametrize(
    "client, headers",
    [
        (_client(peer = ("192.168.1.20", 50000)), {}),
        (_client(base_url = "http://192.168.1.5:8888"), {}),
        (_client(base_url = "http://rebound.example:8888"), {}),
        (_client(), {"cf-connecting-ip": "203.0.113.9"}),
        (_client(), {"x-forwarded-for": "203.0.113.9"}),
    ],
    ids = ["lan-peer", "lan-address", "rebound-name", "tunnel", "proxy"],
)
def test_only_a_direct_local_request_gets_the_key(secret, client, headers):
    response = client.post(URL, json = {"secret": secret}, headers = headers)
    assert response.status_code == 403
    assert not leases.native_path_leases_supported()


def test_a_wrong_secret_gets_no_key_and_is_rate_limited(secret):
    client = _client()
    wrong = storage.DESKTOP_SECRET_PREFIX + "A" * 64
    codes = [
        client.post(URL, json = {"secret": wrong}).status_code
        for _ in range(auth_route._LOGIN_MAX_FAILS + 1)
    ]
    assert codes[0] == 401 and codes[-1] == 429
    assert client.post(URL, json = {"secret": "guess"}).status_code == 401
    assert client.post(URL, json = {}).status_code == 422
    assert not leases.native_path_leases_supported()
