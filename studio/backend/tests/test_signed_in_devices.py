# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage
from routes import auth as auth_routes

CHROME_MAC = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
)
SAFARI_IPHONE = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 19_0 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/19.0 Mobile/15E148 Safari/604.1"
)
PASSWORD = "correct-horse-1"


@pytest.fixture
def http(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    storage.ensure_default_admin()
    storage.update_password("unsloth", PASSWORD)
    app = FastAPI()
    app.include_router(auth_routes.router, prefix = "/api/auth")
    with TestClient(app) as client:
        yield client


def sign_in(
    http,
    agent = CHROME_MAC,
    username = "unsloth",
    password = PASSWORD,
):
    response = http.post(
        "/api/auth/login",
        json = {"username": username, "password": password},
        headers = {"User-Agent": agent},
    )
    assert response.status_code == 200, response.text
    return response.json()


def bearer(tokens):
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def devices(http, tokens):
    response = http.get("/api/auth/sessions", headers = bearer(tokens))
    assert response.status_code == 200, response.text
    return response.json()["sessions"]


def refresh(http, tokens):
    return http.post("/api/auth/refresh", json = {"refresh_token": tokens["refresh_token"]})


def test_lists_each_device_and_marks_this_one(http):
    laptop, phone = sign_in(http), sign_in(http, SAFARI_IPHONE)
    listed = {row["system"]: row for row in devices(http, phone)}
    assert listed["macOS"]["browser"] == "Chrome" and not listed["macOS"]["current"]
    assert listed["iPhone"]["browser"] == "Safari" and listed["iPhone"]["current"]
    assert {row["system"] for row in devices(http, laptop) if row["current"]} == {"macOS"}


def test_signing_out_one_device_ends_it_now_and_leaves_the_other(http):
    laptop, phone = sign_in(http), sign_in(http, SAFARI_IPHONE)
    spent = phone
    phone = refresh(http, phone).json()
    target = next(row["id"] for row in devices(http, laptop) if row["system"] == "iPhone")
    assert http.delete(f"/api/auth/sessions/{target}", headers = bearer(laptop)).status_code == 204

    assert http.get("/api/auth/sessions", headers = bearer(phone)).status_code == 401
    assert refresh(http, phone).status_code == 401
    assert refresh(http, spent).status_code == 401
    assert [row["system"] for row in devices(http, laptop)] == ["macOS"]
    assert refresh(http, laptop).status_code == 200
    assert http.delete(f"/api/auth/sessions/{target}", headers = bearer(laptop)).status_code == 404


def test_logging_out_ends_only_this_device(http, monkeypatch):
    from state import resumable_streams

    stopped = []
    monkeypatch.setattr(resumable_streams, "cancel_owner", stopped.append)
    laptop, phone = sign_in(http), sign_in(http, SAFARI_IPHONE)
    assert http.post("/api/auth/logout", headers = bearer(phone)).status_code == 204
    assert stopped == []
    assert http.get("/api/auth/sessions", headers = bearer(phone)).status_code == 401
    assert refresh(http, laptop).status_code == 200
    assert http.post("/api/auth/logout", headers = bearer(laptop)).status_code == 204
    assert len(stopped) == 1


def test_sign_out_others_keeps_this_device_and_the_desktop_app(http):
    secret = storage.create_desktop_secret()
    desktop = http.post("/api/auth/desktop-login", json = {"secret": secret}).json()
    http.post("/api/auth/desktop-login", json = {"secret": secret})
    laptop, phone = sign_in(http), sign_in(http, SAFARI_IPHONE)
    assert len(devices(http, laptop)) == 3
    response = http.post("/api/auth/sessions/sign-out-others", headers = bearer(laptop))
    assert response.json() == {"signed_out": 1}
    assert {row["desktop"] for row in devices(http, laptop)} == {True, False}
    assert http.get("/api/auth/sessions", headers = bearer(phone)).status_code == 401
    assert next(row for row in devices(http, desktop) if row["desktop"])["current"]
    assert http.delete("/api/auth/sessions/desktop", headers = bearer(laptop)).status_code == 409


def test_desktop_app_can_log_out_and_sign_back_in(http):
    secret = storage.create_desktop_secret()
    desktop = http.post("/api/auth/desktop-login", json = {"secret": secret}).json()
    assert http.post("/api/auth/logout", headers = bearer(desktop)).status_code == 204
    assert refresh(http, desktop).status_code == 401
    again = http.post("/api/auth/desktop-login", json = {"secret": secret}).json()
    assert devices(http, again)[0]["current"]


def test_api_keys_cannot_see_or_end_sign_ins(http):
    laptop = sign_in(http)
    raw_key, _row = storage.create_api_key("unsloth", "ci")
    key = {"Authorization": f"Bearer {raw_key}"}
    target = devices(http, laptop)[0]["id"]
    assert http.get("/api/auth/sessions", headers = key).status_code == 403
    assert http.delete(f"/api/auth/sessions/{target}", headers = key).status_code == 403
    assert http.post("/api/auth/sessions/sign-out-others", headers = key).status_code == 403
    assert refresh(http, laptop).status_code == 200


def test_one_account_cannot_end_another_accounts_sign_in(http):
    owner = sign_in(http)
    issued = storage.issue_account_setup_code(username = "alice")
    code = issued["setup_code"]
    alice = sign_in(http, SAFARI_IPHONE, "alice", code)
    changed = http.post(
        "/api/auth/change-password",
        json = {"current_password": code, "new_password": "another-horse-2"},
        headers = {**bearer(alice), "User-Agent": SAFARI_IPHONE},
    )
    assert changed.status_code == 200, changed.text
    alice = changed.json()
    owners = devices(http, owner)[0]["id"]
    assert [row["system"] for row in devices(http, alice)] == ["iPhone"]
    assert http.delete(f"/api/auth/sessions/{owners}", headers = bearer(alice)).status_code == 404
    assert refresh(http, owner).status_code == 200


def test_sign_ins_from_before_the_update_keep_working(http):
    legacy = sign_in(http)
    conn = storage.get_connection()
    try:
        conn.execute(
            "UPDATE refresh_tokens SET session_id = NULL, browser = NULL, system = NULL,"
            " signed_in_at = NULL, last_used_at = NULL"
        )
        conn.commit()
    finally:
        conn.close()
    renewed = refresh(http, legacy).json()
    listed = devices(http, renewed)
    assert len(listed) == 1 and listed[0]["current"] and listed[0]["signed_in_at"] is None
