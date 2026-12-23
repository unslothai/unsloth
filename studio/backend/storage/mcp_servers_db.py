# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from storage.studio_db import connect_studio_db
from utils.paths import studio_db_path, ensure_dir

_schema_lock = threading.Lock()
_schema_ready: set[Path] = set()


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS mcp_servers (
            id TEXT NOT NULL PRIMARY KEY,
            display_name TEXT NOT NULL,
            url TEXT NOT NULL,
            headers_json TEXT,
            is_enabled INTEGER NOT NULL DEFAULT 1,
            use_oauth INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    # Backfill use_oauth for pre-existing DBs.
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(mcp_servers)").fetchall()}
    if "use_oauth" not in cols:
        conn.execute("ALTER TABLE mcp_servers ADD COLUMN use_oauth INTEGER NOT NULL DEFAULT 0")
    for column in (
        "builtin_id",
        "builtin_config_json",
        "image_input_mappings_json",
        "oauth_client_id",
        "oauth_client_secret",
        "oauth_callback_host",
        "connector_id",
        "oauth_flow",
        "oauth_session",
        "disabled_tools_json",
        "allowed_tools_json",
        "oauth_scopes_json",
        "oauth_resource",
        "pending_setup",
        "slack_permissions",
        "tool_permissions_json",
    ):
        if column not in cols:
            conn.execute(f"ALTER TABLE mcp_servers ADD COLUMN {column} TEXT")
    # OAuth rows from before the host was a choice used localhost.
    conn.execute(
        "UPDATE mcp_servers SET oauth_callback_host = 'localhost'"
        " WHERE use_oauth = 1 AND oauth_callback_host IS NULL"
    )
    # Restarts lose in-memory consent flows; prune only untouched pending rows.
    conn.execute(
        "DELETE FROM mcp_servers WHERE pending_setup IS NOT NULL AND oauth_session IS NULL"
        " AND created_at = updated_at AND datetime(created_at) < datetime('now', '-1 hour')"
    )
    # DML, unlike the DDL above: a read-only first connection would roll it back on close.
    conn.commit()
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS mcp_servers_builtin_id ON mcp_servers(builtin_id)"
    )


def reset_schema_state_for_tests() -> None:
    with _schema_lock:
        _schema_ready.clear()


def get_connection() -> sqlite3.Connection:
    db_path = studio_db_path()
    ensure_dir(db_path.parent)
    conn = connect_studio_db(db_path)
    conn.row_factory = sqlite3.Row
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


def create_server(
    id: str,
    display_name: str,
    url: str,
    headers_json: Optional[str] = None,
    is_enabled: bool = True,
    use_oauth: bool = False,
    builtin_id: Optional[str] = None,
    builtin_config_json: Optional[str] = None,
    image_input_mappings_json: Optional[str] = None,
    oauth_client_id: Optional[str] = None,
    oauth_client_secret: Optional[str] = None,
    oauth_callback_host: Optional[str] = None,
    connector_id: Optional[str] = None,
    oauth_flow: Optional[str] = None,
    slack_permissions: Optional[str] = None,
    disabled_tools_json: Optional[str] = None,
    allowed_tools_json: Optional[str] = None,
    pending_setup: Optional[str] = None,
    oauth_scopes_json: Optional[str] = None,
    oauth_resource: Optional[str] = None,
) -> None:
    from core.inference.mcp_client import DEFAULT_OAUTH_CALLBACK_HOST, validate_mcp_address

    validate_mcp_address(url)
    if use_oauth and not oauth_callback_host:
        oauth_callback_host = DEFAULT_OAUTH_CALLBACK_HOST
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO mcp_servers
                (id, display_name, url, headers_json,
                 is_enabled, use_oauth, created_at, updated_at, builtin_id, builtin_config_json,
                 image_input_mappings_json, oauth_client_id, oauth_client_secret,
                 oauth_callback_host, connector_id, oauth_flow, slack_permissions,
                 disabled_tools_json, allowed_tools_json, pending_setup, oauth_scopes_json, oauth_resource)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                id,
                display_name,
                url,
                headers_json,
                int(is_enabled),
                int(use_oauth),
                now,
                now,
                builtin_id,
                builtin_config_json,
                image_input_mappings_json,
                oauth_client_id,
                oauth_client_secret,
                oauth_callback_host,
                connector_id,
                oauth_flow,
                slack_permissions,
                disabled_tools_json,
                allowed_tools_json,
                pending_setup,
                oauth_scopes_json,
                oauth_resource,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def update_server(id: str, changes: dict) -> bool:
    """Apply column updates and bump ``updated_at``. Returns True on a hit."""
    if not changes:
        return False
    if "url" in changes:
        from core.inference.mcp_client import validate_mcp_address
        validate_mcp_address(changes["url"])
    bool_cols = {"is_enabled", "use_oauth"}
    sets, params = [], []
    for col, value in changes.items():
        sets.append(f"{col} = ?")
        params.append(int(value) if col in bool_cols else value)
    sets.append("updated_at = ?")
    params.extend([datetime.now(timezone.utc).isoformat(), id])

    conn = get_connection()
    try:
        cursor = conn.execute(
            f"UPDATE mcp_servers SET {', '.join(sets)} WHERE id = ?",
            params,
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def replace_google_client(server_ids: list[str], client_id: str, secret: str) -> None:
    conn = get_connection()
    try:
        now = datetime.now(timezone.utc).isoformat()
        with conn:
            conn.executemany(
                """UPDATE mcp_servers SET oauth_client_id = ?, oauth_client_secret = ?,
                   oauth_session = NULL, updated_at = ? WHERE id = ?""",
                [(client_id, secret, now, server_id) for server_id in server_ids],
            )
    finally:
        conn.close()


def delete_server(id: str) -> bool:
    conn = get_connection()
    try:
        cursor = conn.execute("DELETE FROM mcp_servers WHERE id = ?", (id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def get_server(id: str) -> Optional[dict]:
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM mcp_servers WHERE id = ?", (id,)).fetchone()
        return _effective_row(dict(row)) if row else None
    finally:
        conn.close()


def list_servers() -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute("SELECT * FROM mcp_servers ORDER BY created_at").fetchall()
        return [server for row in rows if (server := _effective_row(dict(row))) is not None]
    finally:
        conn.close()


# Managed rows name their tools mcp__<builtin_id>__; other rows use their random hex id.
MANAGED_MCP_IDS = frozenset({"blender", "unity", "unreal", "godot", "figma", "roblox"})


def approval_identity(row: dict) -> bytes:
    fields = (
        "id",
        "url",
        "headers_json",
        "use_oauth",
        "oauth_session",
        "oauth_flow",
        "connector_id",
        "oauth_client_id",
        "oauth_client_secret",
        "oauth_callback_host",
        "slack_permissions",
        "oauth_scopes_json",
        "oauth_resource",
    )
    return hashlib.sha256(json.dumps([row.get(field) for field in fields]).encode()).digest()


def get_server_for_tool(key: str) -> Optional[dict]:
    if key in MANAGED_MCP_IDS:
        return next((row for row in list_servers() if row.get("builtin_id") == key), None)
    return get_server(key)


def _effective_row(row: dict) -> Optional[dict]:
    if row.get("connector_id"):
        from core.inference.mcp_connectors import connector_for_row, get_connector

        # A retired connector must not become an active custom server after an upgrade.
        if get_connector(row["connector_id"]) is None:
            return None
        if not connector_for_row(row):
            # Rows edited by older versions must never inherit catalog credentials.
            row.update(
                connector_id = None,
                oauth_client_id = None,
                oauth_client_secret = None,
                headers_json = None,
                oauth_session = None,
            )
    if row.get("builtin_id") == "blender":
        from integrations.blender.service import resolve_server
        return resolve_server(row)
    if row.get("builtin_id"):
        from integrations.editors import resolve_server
        return resolve_server(row)
    return row
