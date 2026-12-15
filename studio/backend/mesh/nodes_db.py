# SPDX-License-Identifier: MIT-0

"""Persistent registration metadata linking managed nodes to provider rows."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from storage import providers_db

_SCHEMA_LOCK = threading.Lock()
_SCHEMA_READY: set[Path] = set()


def reset_schema_state_for_tests() -> None:
    with _SCHEMA_LOCK:
        _SCHEMA_READY.clear()


def _connection() -> sqlite3.Connection:
    conn = providers_db.get_connection()
    path = Path(providers_db.studio_db_path()).resolve()
    with _SCHEMA_LOCK:
        if path not in _SCHEMA_READY:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mesh_nodes (
                    provider_id TEXT NOT NULL PRIMARY KEY,
                    remote_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
            _SCHEMA_READY.add(path)
    return conn


def register_node(provider_id: str, remote_id: str | None = None) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    conn = _connection()
    try:
        conn.execute(
            """
            INSERT INTO mesh_nodes (provider_id, remote_id, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(provider_id) DO UPDATE SET
                remote_id = excluded.remote_id,
                updated_at = excluded.updated_at
            """,
            (provider_id, remote_id or None, now, now),
        )
        conn.commit()
    finally:
        conn.close()
    return get_registration(provider_id)


def get_registration(provider_id: str) -> dict | None:
    conn = _connection()
    try:
        row = conn.execute(
            "SELECT provider_id, remote_id, created_at, updated_at FROM mesh_nodes WHERE provider_id = ?",
            (provider_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def registrations() -> dict[str, dict]:
    conn = _connection()
    try:
        rows = conn.execute(
            "SELECT provider_id, remote_id, created_at, updated_at FROM mesh_nodes"
        ).fetchall()
        return {row["provider_id"]: dict(row) for row in rows}
    finally:
        conn.close()


def delete_registration(provider_id: str) -> bool:
    conn = _connection()
    try:
        cursor = conn.execute("DELETE FROM mesh_nodes WHERE provider_id = ?", (provider_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()
