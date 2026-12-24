# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Encrypted installation-wide credential persistence in ``studio.db``. Unsloth is a single-user local
application, so credentials belong to the installation, not to an authenticated subject. The AES key lives
separately in auth.db and the credential kind/scope are authenticated so ciphertext rows cannot be swapped.
"""

from __future__ import annotations

import base64
import logging
import os
import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from auth.storage import get_or_create_credential_encryption_key
from utils.paths import ensure_dir, studio_db_path

logger = logging.getLogger(__name__)

HF_TOKEN_KIND = "hf_token"
HF_TOKEN_SCOPE = "default"
PROVIDER_API_KEY_KIND = "provider_api_key"

OPENAI_CODEX_OAUTH_KIND = "openai_codex_oauth"

OPENAI_CODEX_OAUTH_FLOW_KIND = "openai_codex_oauth_flow"
_FORMAT_VERSION = 1
_NONCE_BYTES = 12

_schema_lock = threading.Lock()
_schema_ready: set[Path] = set()


def _associated_data(credential_kind: str, scope_id: str) -> bytes:
    return f"unsloth-studio-credential\0{credential_kind}\0{scope_id}".encode("utf-8")


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS credential_secrets (
            credential_kind TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            format_version INTEGER NOT NULL,
            nonce BLOB NOT NULL,
            ciphertext BLOB NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (credential_kind, scope_id)
        ) WITHOUT ROWID
        """
    )
    conn.commit()


def reset_schema_state_for_tests() -> None:
    with _schema_lock:
        _schema_ready.clear()


def get_connection() -> sqlite3.Connection:
    # Not at import: unsealing at startup must not make hub_settings open and migrate studio.db.
    from storage.studio_db import connect_studio_db

    db_path = studio_db_path()
    ensure_dir(db_path.parent)
    conn = connect_studio_db(db_path, timeout = 5.0)
    conn.row_factory = sqlite3.Row
    try:
        os.chmod(db_path.parent, 0o700)
        os.chmod(db_path, 0o600)
    except OSError:
        pass
    if db_path not in _schema_ready:
        with _schema_lock:
            schema_path = db_path.resolve()
            if schema_path not in _schema_ready:
                try:
                    _ensure_schema(conn)
                    _schema_ready.add(schema_path)
                except Exception:
                    conn.close()
                    raise
    return conn


def ensure_schema() -> None:
    """Ensure the credential table exists before a shared transaction starts."""
    conn = get_connection()
    conn.close()


def _encrypted_secret(
    credential_kind: str, scope_id: str, plaintext: str
) -> tuple[bytes, bytes, str]:
    if not credential_kind or not scope_id:
        raise ValueError("Credential kind and scope are required")
    if not plaintext:
        raise ValueError("Credential value cannot be empty")
    key = get_or_create_credential_encryption_key()
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(key).encrypt(
        nonce,
        plaintext.encode("utf-8"),
        _associated_data(credential_kind, scope_id),
    )
    return nonce, ciphertext, datetime.now(timezone.utc).isoformat()


_SEALED = "enc:v1:"


def is_sealed(value: Optional[str]) -> bool:
    return isinstance(value, str) and value.startswith(_SEALED)


def seal(credential_kind: str, scope_id: str, plaintext: str) -> str:
    nonce, ciphertext, _ = _encrypted_secret(credential_kind, scope_id, plaintext)
    return _SEALED + base64.b64encode(nonce + ciphertext).decode("ascii")


def unseal(credential_kind: str, scope_id: str, value: str) -> Optional[str]:
    try:
        raw = base64.b64decode(value[len(_SEALED) :], validate = True)
        plaintext = AESGCM(get_or_create_credential_encryption_key()).decrypt(
            raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], _associated_data(credential_kind, scope_id)
        )
        return plaintext.decode("utf-8")
    except Exception:
        logger.warning(
            "Saved credential is unreadable; re-entry is required (kind=%s)", credential_kind
        )
        return None


def upsert_secret(
    credential_kind: str,
    scope_id: str,
    plaintext: str,
    *,
    connection: sqlite3.Connection | None = None,
) -> None:
    """Encrypt and atomically insert or replace one installation credential."""
    nonce, ciphertext, now = _encrypted_secret(credential_kind, scope_id, plaintext)
    owns_connection = connection is None
    conn = connection or get_connection()
    try:
        conn.execute(
            """
            INSERT INTO credential_secrets (
                credential_kind, scope_id, format_version,
                nonce, ciphertext, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(credential_kind, scope_id) DO UPDATE SET
                format_version = excluded.format_version,
                nonce = excluded.nonce,
                ciphertext = excluded.ciphertext,
                updated_at = excluded.updated_at
            """,
            (credential_kind, scope_id, _FORMAT_VERSION, nonce, ciphertext, now, now),
        )
        if owns_connection:
            conn.commit()
    finally:
        if owns_connection:
            conn.close()


def insert_secret_if_absent(credential_kind: str, scope_id: str, plaintext: str) -> bool:
    """Atomically insert a migration credential without replacing an existing value."""
    nonce, ciphertext, now = _encrypted_secret(credential_kind, scope_id, plaintext)
    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO credential_secrets (
                credential_kind, scope_id, format_version,
                nonce, ciphertext, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (credential_kind, scope_id, _FORMAT_VERSION, nonce, ciphertext, now, now),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def get_secret_with_presence(credential_kind: str, scope_id: str) -> "tuple[Optional[str], bool]":
    """One read gives the secret and presence together; absent authorizes, but unreadable must not."""
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT format_version, nonce, ciphertext
            FROM credential_secrets
            WHERE credential_kind = ? AND scope_id = ?
            """,
            (credential_kind, scope_id),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return (None, False)
    if row["format_version"] != _FORMAT_VERSION:
        return (None, True)
    try:
        plaintext = AESGCM(get_or_create_credential_encryption_key()).decrypt(
            bytes(row["nonce"]),
            bytes(row["ciphertext"]),
            _associated_data(credential_kind, scope_id),
        )
        return (plaintext.decode("utf-8"), True)
    except Exception:
        logger.warning(
            "Saved credential is unreadable; re-entry is required (kind=%s)",
            credential_kind,
        )
        return (None, True)


def get_secret(credential_kind: str, scope_id: str) -> Optional[str]:
    """Return a decrypted credential, or ``None`` if absent or unreadable."""
    return get_secret_with_presence(credential_kind, scope_id)[0]


def has_secret(credential_kind: str, scope_id: str) -> bool:
    return get_secret(credential_kind, scope_id) is not None


def secret_row_exists(credential_kind: str, scope_id: str) -> bool:
    """Whether a credential row exists, readable or not; get_secret and has_secret return None for
    both absent and undecryptable, so callers that authorize on absence must use this"""
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT 1
            FROM credential_secrets
            WHERE credential_kind = ? AND scope_id = ?
            """,
            (credential_kind, scope_id),
        ).fetchone()
    finally:
        conn.close()
    return row is not None


def delete_secret(
    credential_kind: str,
    scope_id: str,
    *,
    connection: sqlite3.Connection | None = None,
) -> bool:
    """Idempotently delete one credential; return whether a row existed."""
    owns_connection = connection is None
    conn = connection or get_connection()
    try:
        cursor = conn.execute(
            "DELETE FROM credential_secrets WHERE credential_kind = ? AND scope_id = ?",
            (credential_kind, scope_id),
        )
        if owns_connection:
            conn.commit()
        return cursor.rowcount > 0
    finally:
        if owns_connection:
            conn.close()


def get_hf_token() -> Optional[str]:
    return get_secret(HF_TOKEN_KIND, HF_TOKEN_SCOPE)


def get_hf_token_with_presence() -> "tuple[Optional[str], bool]":
    """The saved HF token and whether one is stored at all. See `get_secret_with_presence`."""
    return get_secret_with_presence(HF_TOKEN_KIND, HF_TOKEN_SCOPE)


def hf_token_row_exists() -> bool:
    """Whether an HF token is saved, readable or not. See `secret_row_exists`."""
    return secret_row_exists(HF_TOKEN_KIND, HF_TOKEN_SCOPE)


def _note_a_credential_this_host_held() -> None:
    """Records the outgoing token identity while it is still there, so a tokenless caller cannot inherit its downloads; unreadable rows record a sentinel."""
    try:
        from hub.utils.hf_tokens import note_host_credential_identity
        note_host_credential_identity(get_hf_token(), a_credential_was_held = hf_token_row_exists())
    except Exception:  # noqa: BLE001 -- bookkeeping must never fail a settings write
        pass


def save_hf_token(token: str) -> None:
    _note_a_credential_this_host_held()
    upsert_secret(HF_TOKEN_KIND, HF_TOKEN_SCOPE, token)
    _note_a_credential_this_host_held()


def save_hf_token_if_absent(token: str) -> bool:
    inserted = insert_secret_if_absent(HF_TOKEN_KIND, HF_TOKEN_SCOPE, token)
    _note_a_credential_this_host_held()
    return inserted


def delete_hf_token() -> bool:
    _note_a_credential_this_host_held()
    return delete_secret(HF_TOKEN_KIND, HF_TOKEN_SCOPE)


def get_provider_api_key(provider_id: str) -> Optional[str]:
    key = get_secret(PROVIDER_API_KEY_KIND, provider_id)
    if key is None and _owner_shared_provider(provider_id):
        from utils.account_context import OWNER, run_as

        # Server-side only: no route returns a saved key.
        key = run_as(OWNER, get_secret, PROVIDER_API_KEY_KIND, provider_id)
    return key


def provider_api_key_saved(provider_id: str) -> bool:
    if has_secret(PROVIDER_API_KEY_KIND, provider_id):
        return True
    if not _owner_shared_provider(provider_id):
        return False
    from utils.account_context import OWNER, run_as

    return run_as(OWNER, has_secret, PROVIDER_API_KEY_KIND, provider_id)


def _owner_shared_provider(provider_id: str) -> bool:
    from utils.account_context import is_owner_context

    if is_owner_context() or not provider_id:
        return False
    from storage import providers_db

    return providers_db.is_owner_shared_provider(provider_id)


def save_provider_api_key(
    provider_id: str,
    api_key: str,
    *,
    connection: sqlite3.Connection | None = None,
) -> None:
    upsert_secret(PROVIDER_API_KEY_KIND, provider_id, api_key, connection = connection)


def save_provider_api_key_if_absent(provider_id: str, api_key: str) -> bool:
    return insert_secret_if_absent(PROVIDER_API_KEY_KIND, provider_id, api_key)


def delete_provider_api_key(
    provider_id: str, *, connection: sqlite3.Connection | None = None
) -> bool:
    return delete_secret(PROVIDER_API_KEY_KIND, provider_id, connection = connection)


def resolve_provider_api_key(provider_id: Optional[str], encrypted_api_key: Optional[str]) -> str:
    """Resolve an explicit request key first, then the installation's saved key."""
    if encrypted_api_key:
        from core.inference.key_exchange import decrypt_api_key
        return decrypt_api_key(encrypted_api_key)
    if provider_id:
        return get_provider_api_key(provider_id) or ""
    return ""
