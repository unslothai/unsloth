# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""SQLite 3.51.0-3.51.1 deadlocks when a WAL close races an open."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Mapping
from typing import Any

from utils.valid_unicode import valid_unicode

# Reentrant: GC may close a connection inside a gated connect.
_CONNECTION_GATE = threading.RLock()


def _reset_connection_gate_after_fork() -> None:
    global _CONNECTION_GATE
    _CONNECTION_GATE = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child = _reset_connection_gate_after_fork)


class GatedConnection(sqlite3.Connection):
    # A connection dropped without close() bypasses this gate.
    def close(self) -> None:
        with _CONNECTION_GATE:
            super().close()


def _whole_text(params: Any) -> Any:
    if isinstance(params, Mapping):
        return {key: valid_unicode(value) for key, value in params.items()}
    if any(type(value) is str and not value.isascii() for value in params):
        return tuple(map(valid_unicode, params))
    return params


class TextConnection(GatedConnection):
    """Half an emoji (cut text) is stored as the replacement character: SQLite would refuse the whole row."""

    def execute(
        self,
        sql: str,
        parameters: Any = (),
        /,
    ) -> sqlite3.Cursor:
        try:
            return super().execute(sql, parameters)
        except UnicodeEncodeError:
            return super().execute(sql, _whole_text(parameters))

    def executemany(self, sql: str, parameters: Any, /) -> sqlite3.Cursor:
        return super().executemany(sql, map(_whole_text, parameters))


def connect(database: str | os.PathLike[str], **kwargs: Any) -> sqlite3.Connection:
    kwargs.setdefault("factory", GatedConnection)
    with _CONNECTION_GATE:
        return sqlite3.connect(str(database), **kwargs)


def is_busy_error(exc: sqlite3.OperationalError) -> bool:
    message = str(exc).lower()
    return "locked" in message or "busy" in message


_setup_done: dict[tuple[str, str], tuple] = {}
_setup_lock = threading.Lock()


def setup_once_enabled() -> bool:
    return os.environ.get("UNSLOTH_STUDIO_SQLITE_SETUP_EVERY_CONNECT") != "1"


def file_identity(path: str | os.PathLike[str], st: os.stat_result | None = None) -> tuple | None:
    """ctime: a replacement file can reuse the inode."""
    if st is None:
        try:
            st = os.stat(path)
        except OSError:
            return None
    return (str(path), st.st_dev, st.st_ino, st.st_ctime_ns)


def is_set_up(key: tuple | None, step: str) -> bool:
    return key is not None and setup_once_enabled() and _setup_done.get((step, key[0])) == key


def mark_set_up(key: tuple | None, step: str) -> None:
    if key is None:
        return
    with _setup_lock:
        _setup_done[(step, key[0])] = key


def forget_setup_state() -> None:
    with _setup_lock:
        _setup_done.clear()


def apply_wal_synchronous(conn: sqlite3.Connection, key: tuple | None = None) -> None:
    if is_set_up(key, "wal"):
        conn.execute("PRAGMA synchronous=NORMAL")
        return
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    except (sqlite3.Error, TypeError, IndexError):
        return
    if isinstance(mode, str) and mode.lower() == "wal":
        conn.execute("PRAGMA synchronous=NORMAL")
        mark_set_up(key, "wal")
