# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Colab VMs this machine started; a row stays until its VM is stopped because it bills until then."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Iterable, Optional

from storage import linked_instances_db

_COLUMNS = (
    "session",
    "name",
    "gpu",
    "auth",
    "runner",
    "distro",
    "instance_id",
    "vms_before",
    "created_at",
)


def _connect() -> sqlite3.Connection:
    conn = linked_instances_db.get_connection()
    # vms_before: same-GPU VMs already running when `colab new` started; NULL once it saved this one.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS colab_sessions (
            session TEXT NOT NULL PRIMARY KEY,
            name TEXT NOT NULL,
            gpu TEXT NOT NULL,
            auth TEXT,
            runner TEXT,
            distro TEXT,
            instance_id TEXT,
            vms_before TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    return conn


def record(
    session: str,
    name: str,
    gpu: str,
    *,
    auth: Optional[str] = None,
    runner: Optional[str] = None,
    distro: Optional[str] = None,
    vms_before: Iterable[str] = (),
) -> None:
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO colab_sessions "
                "(session, name, gpu, auth, runner, distro, instance_id, vms_before, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                (
                    session,
                    name,
                    gpu,
                    auth,
                    runner,
                    distro,
                    " ".join(vms_before),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
    finally:
        conn.close()


def confirm(session: str) -> None:
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "UPDATE colab_sessions SET vms_before = NULL WHERE session = ?", (session,)
            )
    finally:
        conn.close()


def set_instance(session: str, instance_id: str) -> None:
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "UPDATE colab_sessions SET instance_id = ? WHERE session = ?",
                (instance_id, session),
            )
    finally:
        conn.close()


def get(session: str) -> Optional[dict]:
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM colab_sessions WHERE session = ?", (session,)).fetchone()
        return {c: row[c] for c in _COLUMNS} if row else None
    finally:
        conn.close()


def list_all() -> list[dict]:
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM colab_sessions ORDER BY created_at").fetchall()
        return [{c: r[c] for c in _COLUMNS} for r in rows]
    finally:
        conn.close()


def delete(session: str) -> None:
    conn = _connect()
    try:
        with conn:
            conn.execute("DELETE FROM colab_sessions WHERE session = ?", (session,))
    finally:
        conn.close()
