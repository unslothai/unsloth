# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Expiry enforcement for API keys (tz-aware ``expires_at``) and JWT access
tokens (``exp`` claim). Both must surface as 401 on protected routes."""

from __future__ import annotations

import asyncio
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from auth import storage
from auth.authentication import create_access_token, get_current_subject


@pytest.fixture(autouse = True)
def isolated_auth_db(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(storage, "_api_key_pbkdf2_salt_cache", None)
    monkeypatch.setattr(storage, "_identity_secret_cache", None)
    storage._reset_api_key_hash_cache()
    yield
    storage._reset_api_key_hash_cache()


def seed_user():
    storage.create_initial_user(
        username = storage.DEFAULT_ADMIN_USERNAME,
        password = "human-password-123",
        jwt_secret = secrets.token_urlsafe(64),
    )


def iso_from_now(**delta):
    return (datetime.now(timezone.utc) + timedelta(**delta)).isoformat()


def make_key(expires_at):
    raw, _row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME,
        name = "test",
        expires_at = expires_at,
    )
    return raw


def subject_of(token):
    """Run the real FastAPI auth dependency against a bearer token."""
    credentials = HTTPAuthorizationCredentials(scheme = "Bearer", credentials = token)
    return asyncio.run(get_current_subject(credentials))


def test_unexpired_key_validates():
    seed_user()
    assert (
        storage.validate_api_key(make_key(iso_from_now(days = 1))) == storage.DEFAULT_ADMIN_USERNAME
    )


def test_never_expiring_key_validates():
    seed_user()
    assert storage.validate_api_key(make_key(None)) == storage.DEFAULT_ADMIN_USERNAME


def test_expired_key_rejected():
    seed_user()
    assert storage.validate_api_key(make_key(iso_from_now(seconds = -1))) is None


def test_key_expiring_far_in_past_rejected():
    seed_user()
    assert storage.validate_api_key(make_key(iso_from_now(days = -30))) is None


def test_revoked_key_rejected():
    seed_user()
    raw, row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME,
        name = "doomed",
        expires_at = iso_from_now(days = 1),
    )
    storage.revoke_api_key(storage.DEFAULT_ADMIN_USERNAME, int(row["id"]))
    assert storage.validate_api_key(raw) is None


def test_recovery_requires_the_matching_credential_even_for_the_same_name():
    seed_user()
    raw, row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME, name = "Claude Desktop"
    )

    other, _ = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME, name = "Claude Desktop"
    )
    assert not storage.revoke_matching_api_key(int(row["id"]), other)
    assert storage.validate_api_key(raw) is not None
    assert storage.revoke_matching_api_key(int(row["id"]), raw)
    assert storage.validate_api_key(raw) is None


def test_unknown_key_rejected():
    seed_user()
    assert storage.validate_api_key(storage.API_KEY_PREFIX + secrets.token_hex(16)) is None


def test_dependency_accepts_unexpired_key():
    seed_user()
    assert subject_of(make_key(iso_from_now(days = 1))) == storage.DEFAULT_ADMIN_USERNAME


def test_dependency_rejects_expired_key_as_401():
    seed_user()
    with pytest.raises(HTTPException) as exc:
        subject_of(make_key(iso_from_now(seconds = -1)))
    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid or expired API key"


def test_dependency_accepts_unexpired_jwt():
    seed_user()
    token = create_access_token(storage.DEFAULT_ADMIN_USERNAME, timedelta(minutes = 5))
    assert subject_of(token) == storage.DEFAULT_ADMIN_USERNAME


def test_dependency_rejects_expired_jwt_as_401():
    seed_user()
    token = create_access_token(storage.DEFAULT_ADMIN_USERNAME, timedelta(seconds = -1))
    with pytest.raises(HTTPException) as exc:
        subject_of(token)
    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid or expired token"


def test_cache_skips_pbkdf2_on_repeat(monkeypatch):
    seed_user()
    raw = make_key(iso_from_now(days = 1))
    assert storage.validate_api_key(raw) == storage.DEFAULT_ADMIN_USERNAME

    calls = {"n": 0}
    real = storage._pbkdf2_api_key

    def counting(key):
        calls["n"] += 1
        return real(key)

    monkeypatch.setattr(storage, "_pbkdf2_api_key", counting)
    assert storage.validate_api_key(raw) == storage.DEFAULT_ADMIN_USERNAME
    assert storage.validate_api_key(raw) == storage.DEFAULT_ADMIN_USERNAME
    assert calls["n"] == 0


def test_cache_does_not_bypass_revocation():
    seed_user()
    raw, row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME,
        name = "revoke-after-cache",
        expires_at = iso_from_now(days = 1),
    )
    assert storage.validate_api_key(raw) == storage.DEFAULT_ADMIN_USERNAME
    storage.revoke_api_key(storage.DEFAULT_ADMIN_USERNAME, int(row["id"]))
    assert storage.validate_api_key(raw) is None


def test_cache_does_not_bypass_expiry():
    # Expire via the row, not wall clock, to avoid racing the KDF.
    seed_user()
    raw, row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME,
        name = "expire-after-cache",
        expires_at = iso_from_now(days = 1),
    )
    assert storage.validate_api_key(raw) == storage.DEFAULT_ADMIN_USERNAME
    cache_id = storage._api_key_cache_id(raw)
    assert cache_id in storage._api_key_hash_cache

    conn = storage.get_connection()
    try:
        conn.execute(
            "UPDATE api_keys SET expires_at = ? WHERE id = ?",
            (iso_from_now(days = -1), int(row["id"])),
        )
        conn.commit()
    finally:
        conn.close()

    assert storage.validate_api_key(raw) is None


def test_unknown_key_not_cached():
    seed_user()
    bogus = storage.API_KEY_PREFIX + secrets.token_hex(16)
    assert storage.validate_api_key(bogus) is None
    cache_id = storage._api_key_cache_id(bogus)
    assert cache_id not in storage._api_key_hash_cache


def test_create_api_key_route_stores_tz_aware_expiry():
    from datetime import datetime as _dt

    seed_user()
    raw, row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME,
        name = "route",
        expires_at = iso_from_now(days = 30),
    )
    parsed = _dt.fromisoformat(row["expires_at"])
    assert parsed.tzinfo is not None
    assert storage.validate_api_key(raw) == storage.DEFAULT_ADMIN_USERNAME


@pytest.mark.parametrize("sealed", [False, True])
def test_desktop_key_after_password_reset(tmp_path, monkeypatch, sealed):
    from unsloth_cli.commands import studio
    from routes import claude_desktop as route

    seed_user()
    monkeypatch.setattr(studio, "STUDIO_HOME", tmp_path)
    monkeypatch.setattr(route.desktop, "root", lambda: tmp_path / "Claude-3p")
    monkeypatch.setattr(route.desktop, "pids", lambda: [])
    raw, row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME, name = "Claude Desktop"
    )
    key_id = int(row["id"])
    proof = storage.desktop_key_proof(key_id, raw)
    route.desktop.connect(
        "http://127.0.0.1:8888",
        raw,
        "model",
        key_id = key_id,
        key_created_at = row["created_at"],
        key_proof = proof,
        key_row_proof = storage.desktop_key_proof(key_id, row["created_at"]),
    )
    if sealed:
        profile = route.desktop._paths()[0]
        profile.write_text(profile.read_text("utf-8").replace(raw, "__sealed__:v1:opaque"), "utf-8")
        route.desktop.disconnect(keep_key = True)
    conn = storage.get_connection()
    try:
        studio._cli_update_password(
            conn, storage.DEFAULT_ADMIN_USERNAME, "new-password-123", revoke_api_keys = True
        )
    finally:
        conn.close()
    assert not storage.revoke_matching_api_key(key_id, raw)
    with monkeypatch.context() as foreign:
        foreign.setattr(storage, "_identity_secret_cache", secrets.token_bytes(32))
        assert not storage.revoke_matching_api_key(key_id, raw, proof)
        assert not route._revoke(route.desktop.state())
    assert not storage.revoke_matching_api_key(key_id, raw + "changed", proof)
    route._disconnect(False)
    assert not route.desktop.connected()
