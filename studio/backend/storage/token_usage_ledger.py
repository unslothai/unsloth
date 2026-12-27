# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sqlite3
import threading
from functools import lru_cache

from storage.studio_db import get_connection
from utils.paths import workspace_root

USAGE_TABLE = "token_usage_events"


def ensure_token_usage_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {USAGE_TABLE} (
            id TEXT NOT NULL PRIMARY KEY,
            created_at INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL
        ) WITHOUT ROWID"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{USAGE_TABLE}_created_at ON {USAGE_TABLE}(created_at)"
    )


class _Counter:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = {}
        self.start = None
        self.total = 0


@lru_cache(maxsize = 256)
def _counter(root):
    return _Counter()


def reset_window():
    counter = _counter(workspace_root())
    with counter.lock:
        counter.start = None


def queue_usage(receipt):
    # Never wait for a SQLite commit on the event loop.
    _counter(workspace_root()).pending[receipt.id] = receipt


def insert_session(conn, receipt):
    cursor = conn.execute(
        f"INSERT OR IGNORE INTO {USAGE_TABLE} (id, created_at, total_tokens) VALUES (?, ?, ?)",
        (receipt.id, receipt.created_at, receipt.total_tokens),
    )
    return commit_usage(conn, receipt, cursor)


def commit_usage(conn, receipt, cursor):
    counter = _counter(workspace_root())
    with counter.lock:
        conn.commit()
        counter.pending.pop(receipt.id, None)
        if cursor.rowcount and counter.start is not None and receipt.created_at >= counter.start:
            counter.total += receipt.total_tokens
    return cursor.rowcount == 1


def window_usage(start_ms: int) -> int:
    counter = _counter(workspace_root())
    with counter.lock:
        if counter.start != start_ms:
            conn = get_connection()
            try:
                counter.total = conn.execute(
                    f"""SELECT COALESCE((SELECT SUM(total_tokens) FROM {USAGE_TABLE}
                                          WHERE created_at >= ?), 0)
                             + COALESCE((SELECT SUM(total_tokens) FROM api_usage_events
                                          WHERE created_at >= ?), 0)""",
                    (start_ms, start_ms),
                ).fetchone()[0]
                counter.start = start_ms
            finally:
                conn.close()
        return counter.total + sum(
            r.total_tokens for r in counter.pending.copy().values() if r.created_at >= start_ms
        )
