# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import secrets

import pytest
from fastapi.testclient import TestClient

from auth import storage

from .support import make_app

USER = "UNSLOTH_STUDIO_TRUSTED_USER_HEADER"
SECRET = "UNSLOTH_STUDIO_TRUSTED_PROXY_SECRET"
PROOF = "X-Unsloth-Proxy-Secret"
STATUS = "/api/auth/status"
LOGIN = "/api/auth/proxy-login"


@pytest.fixture
def proxy(monkeypatch, accounts):
    proof = secrets.token_urlsafe(32)
    monkeypatch.setenv("UNSLOTH_STUDIO_PROXY_HOSTS", "studio.example.com")
    monkeypatch.setenv(USER, "Remote-User")
    monkeypatch.setenv(SECRET, proof)
    monkeypatch.delenv("UNSLOTH_STUDIO_TRUST_FORWARDED", raising = False)
    with TestClient(
        make_app(),
        base_url = "http://127.0.0.1:8888",
        client = ("127.0.0.1", 50000),
        headers = {
            "Host": "studio.example.com",
            "Remote-User": "Alice",
            PROOF: proof,
            "Sec-Fetch-Site": "same-origin",
        },
    ) as client:
        yield client


def test_managed_sign_in_tracks_the_current_device(proxy, accounts):
    status = proxy.get(STATUS)
    assert status.json()["proxy_username"] == "alice"
    assert status.headers["cache-control"] == "no-store"
    response = proxy.post(LOGIN, json = {"username": "alice"})
    assert response.status_code == 200
    token = response.json()
    assert token["account_id"] == accounts["alice"].account_id
    assert not token["must_change_password"]
    devices = proxy.get(
        "/api/auth/sessions", headers = {"Authorization": "Bearer " + token["access_token"]}
    )
    assert sum(row["current"] for row in devices.json()["sessions"]) == 1
    refreshed = proxy.post("/api/auth/refresh", json = {"refresh_token": token["refresh_token"]})
    assert refreshed.json()["account_id"] == token["account_id"]


def test_owner_alias_and_changed_identity(proxy):
    storage.set_owner_login_alias("operator")
    proxy.headers["Remote-User"] = "operator"
    assert proxy.get(STATUS).json()["proxy_username"] == "unsloth"
    assert proxy.post(LOGIN, json = {"username": "unsloth"}).json()["account_id"] == "owner"
    proxy.headers["Remote-User"] = "bob"
    assert proxy.post(LOGIN, json = {"username": "unsloth"}).status_code == 401


def refused(client):
    assert "proxy_username" not in client.get(STATUS).json()
    assert client.post(LOGIN, json = {"username": "alice"}).status_code == 401


def test_requires_configured_local_proxy(proxy, monkeypatch):
    for key in (USER, SECRET, "UNSLOTH_STUDIO_PROXY_HOSTS"):
        with monkeypatch.context() as patch:
            patch.delenv(key)
            refused(proxy)
    with TestClient(proxy.app, base_url = "http://192.168.1.20", headers = proxy.headers) as lan:
        refused(lan)
    proxy.headers["Host"] = "other.example.com"
    refused(proxy)


def test_identity_header_must_have_a_dedicated_name(monkeypatch):
    from auth.proxy_header import trusted_user_header

    monkeypatch.setenv(USER, "Remote-User")
    assert trusted_user_header() == "remote-user"
    for name in (
        "Authorization",
        "Cookie",
        "Host",
        "X-Forwarded-For",
        "X-Api-Key",
        PROOF,
        "bad name",
    ):
        monkeypatch.setenv(USER, name)
        assert trusted_user_header() is None


def test_requires_one_identity_and_proof(proxy):
    for name in ("Sec-Fetch-Site", "Remote-User", PROOF):
        original = proxy.headers.pop(name)
        refused(proxy)
        proxy.headers[name] = "unknown"
        refused(proxy)
        proxy.headers.update([(name, original), (name, original)])
        refused(proxy)
        proxy.headers[name] = original
    assert storage.get_user_record("unknown") is None


def test_only_same_origin_browser_requests_offer_proxy_sign_in(proxy):
    for site in ("same-site", "cross-site", "none"):
        proxy.headers["Sec-Fetch-Site"] = site
        refused(proxy)


def test_unfinished_and_deactivated_accounts(proxy, accounts):
    storage.set_account_active(accounts["alice"].account_id, False)
    refused(proxy)
    storage.issue_account_setup_code(username = "carol")
    proxy.headers["Remote-User"] = "carol"
    assert "proxy_username" not in proxy.get(STATUS).json()
    assert proxy.post(LOGIN, json = {"username": "carol"}).status_code == 401
