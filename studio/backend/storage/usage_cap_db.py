# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An account's token limit and use, kept apart from its chats."""

from __future__ import annotations

import sqlite3
from typing import Any, Optional

TABLES = ("usage_cap", "usage_cap_use", "usage_cap_totals")
# Every time zone's midnight falls on a quarter hour, so these add up to any zone's day.
SLOT_SECONDS = 15 * 60
_KEPT_SLOTS = 62 * 24 * 4

_COLUMNS = (
    "active",
    "period",
    "zone",
    "counting",
    "separate",
    "total_cap",
    "local_cap",
    "cloud_cap",
    "lock_salt",
    "lock_hash",
    "extra_at",
    "extra_reply",
    "extra_spent",
)


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS usage_cap_totals (
            source TEXT PRIMARY KEY, first_slot INTEGER, end_slot INTEGER,
            input INTEGER, new_input INTEGER, output INTEGER
        ) WITHOUT ROWID"""
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS usage_cap (
            id INTEGER NOT NULL PRIMARY KEY CHECK (id = 1),
            active INTEGER NOT NULL DEFAULT 0,
            period TEXT NOT NULL DEFAULT 'daily',
            zone TEXT NOT NULL DEFAULT 'UTC',
            counting TEXT NOT NULL DEFAULT 'all',
            separate INTEGER NOT NULL DEFAULT 0,
            total_cap INTEGER,
            local_cap INTEGER,
            cloud_cap INTEGER,
            lock_salt TEXT,
            lock_hash TEXT,
            extra_at REAL,
            extra_reply TEXT,
            extra_spent INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS usage_cap_use (
            slot INTEGER NOT NULL,
            source TEXT NOT NULL,
            input INTEGER NOT NULL,
            new_input INTEGER NOT NULL,
            output INTEGER NOT NULL,
            PRIMARY KEY (slot, source)
        ) WITHOUT ROWID
        """
    )


def read(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM usage_cap WHERE id = 1").fetchone()


def write(conn: sqlite3.Connection, **values: Any) -> None:
    if unknown := set(values) - set(_COLUMNS):
        raise ValueError(f"Unknown columns: {sorted(unknown)}")
    conn.execute("INSERT OR IGNORE INTO usage_cap (id) VALUES (1)")
    conn.execute(
        f"UPDATE usage_cap SET {', '.join(f'{name} = ?' for name in values)} WHERE id = 1",
        tuple(values.values()),
    )


def add_use(
    conn: sqlite3.Connection, slot: int, source: str, input: int, new_input: int, output: int
) -> None:
    """Amounts may be negative: a call's estimate is corrected once its real usage is known."""
    conn.execute(
        """
        INSERT INTO usage_cap_use (slot, source, input, new_input, output)
        VALUES (:slot, :source, MAX(0, :input), MAX(0, :new_input), MAX(0, :output))
        ON CONFLICT(slot, source) DO UPDATE SET
            input = MAX(0, input + :input),
            new_input = MAX(0, new_input + :new_input),
            output = MAX(0, output + :output)
        """,
        {
            "slot": slot,
            "source": source,
            "input": input,
            "new_input": new_input,
            "output": output,
        },
    )
    conn.execute(
        """UPDATE usage_cap_totals
           SET input = input + ?, new_input = new_input + ?, output = output + ?
           WHERE source = ? AND first_slot <= ? AND ? < end_slot""",
        (input, new_input, output, source, slot, slot),
    )
    conn.execute("DELETE FROM usage_cap_use WHERE slot < ?", (slot - _KEPT_SLOTS,))


def use_between(conn: sqlite3.Connection, start: float, end: float) -> dict[str, sqlite3.Row]:
    window = int(start // SLOT_SECONDS), int(end // SLOT_SECONDS)
    rows = conn.execute(
        "SELECT * FROM usage_cap_totals WHERE first_slot = ? AND end_slot = ?", window
    ).fetchall()
    if not rows:
        # Rebuild only at rollover or a period change. Recipe processes share the same totals.
        rows = conn.execute(
            """SELECT source, SUM(input) AS input, SUM(new_input) AS new_input, SUM(output) AS output
               FROM usage_cap_use WHERE slot >= ? AND slot < ? GROUP BY source""",
            window,
        ).fetchall()
        if conn.in_transaction:
            used = {row["source"]: tuple(row)[1:] for row in rows}
            conn.executemany(
                "INSERT OR REPLACE INTO usage_cap_totals VALUES (?, ?, ?, ?, ?, ?)",
                [(s, *window, *used.get(s, (0, 0, 0))) for s in ("local", "cloud")],
            )
    return {row["source"]: row for row in rows}
