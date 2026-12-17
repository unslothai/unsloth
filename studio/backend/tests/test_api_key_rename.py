# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Renaming a token changes its label, not its credential or access."""

import secrets

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage
from auth.authentication import authenticated_without_credential, get_current_subject
from routes import auth as auth_routes


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(32))
    app = FastAPI()
    app.include_router(auth_routes.router, prefix = "/api/auth")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_without_credential] = lambda: False
    return TestClient(app)


def test_rename_keeps_the_credential_and_metadata(keys):
    raw, original = storage.create_api_key(
        "unsloth", "development", access = "inference", expires_at = "2099-01-01T00:00:00+00:00"
    )
    response = keys.patch(f"/api/auth/api-keys/{original['id']}", json = {"name": "  Production  "})
    assert response.status_code == 200, response.text
    updated = response.json()
    assert updated["name"] == "Production"
    for field in (
        "id",
        "key_prefix",
        "created_at",
        "last_used_at",
        "expires_at",
        "access",
        "purpose",
    ):
        assert updated[field] == original[field]
    assert "key" not in updated and "key_hash" not in updated
    assert storage.validate_api_key_account(raw, touch = False)[0]["key_access"] == "inference"
    assert keys.get("/api/auth/api-keys").json()["api_keys"][0]["name"] == "Production"


def test_rename_updates_the_managed_account_copy(keys):
    account_id = storage.issue_account_setup_code(username = "alice")["account"]["account_id"]
    raw, original = storage.create_api_key("alice", "before", account_id = account_id)
    updated = storage.update_api_key("alice", original["id"], name = "after", account_id = account_id)
    assert updated["name"] == "after"
    conn = storage.get_connection()
    try:
        copy = conn.execute(
            "SELECT name FROM account_api_keys WHERE key_hash = ?", (original["key_hash"],)
        ).fetchone()
        assert copy["name"] == "after"
    finally:
        conn.close()
    assert storage.validate_api_key_account(raw, touch = False) is not None
    assert storage.update_api_key("alice", original["id"], name = "wrong", account_id = "other") is None


def test_access_updates_still_work_and_combined_updates_are_supported(keys):
    _raw, original = storage.create_api_key("unsloth", "before")
    path = f"/api/auth/api-keys/{original['id']}"
    assert keys.patch(path, json = {"access": "inference"}).json()["name"] == "before"
    response = keys.patch(path, json = {"name": "after", "access": "full"})
    assert response.status_code == 200
    assert response.json()["name"] == "after" and response.json()["access"] == "full"
    assert storage.update_api_key("unsloth", original["id"], access = "inference")["name"] == "after"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"name": ""},
        {"name": "   "},
        {"name": None},
        {"name": "x" * 129},
        {"access": None},
        {"name": "valid", "access": None},
        {"access": "admin"},
    ],
)
def test_invalid_updates_are_rejected_without_changes(keys, body):
    _raw, original = storage.create_api_key("unsloth", "before")
    assert keys.patch(f"/api/auth/api-keys/{original['id']}", json = body).status_code == 422
    assert storage.list_api_keys("unsloth")[0]["name"] == "before"


def test_internal_revoked_and_other_users_keys_cannot_be_renamed(keys):
    for username, internal, revoked in [
        ("unsloth", True, False),
        ("unsloth", False, True),
        ("other", False, False),
    ]:
        _raw, original = storage.create_api_key(username, "before", internal = internal)
        if revoked:
            storage.revoke_api_key(username, original["id"])
        response = keys.patch(f"/api/auth/api-keys/{original['id']}", json = {"name": "after"})
        assert response.status_code == 404
        assert storage.list_api_keys(username, include_internal = True)[0]["name"] == "before"


def test_rename_cannot_claim_the_reserved_cli_name(keys):
    _raw, original = storage.create_api_key("unsloth", "before")
    response = keys.patch(
        f"/api/auth/api-keys/{original['id']}", json = {"name": storage.UNSLOTH_START_API_KEY_NAME}
    )
    assert response.status_code == 403
    assert storage.list_api_keys("unsloth")[0]["name"] == "before"
