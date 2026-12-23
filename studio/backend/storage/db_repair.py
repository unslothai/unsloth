# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Finds and repairs a studio.db that a power cut damaged: one bad page otherwise blanks chats for good."""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Iterator, Optional

from storage import sqlite_gate

logger = logging.getLogger(__name__)

DAMAGED_DETAIL = (
    "Unsloth's chat database is damaged, most likely by a power cut or a crash. "
    "Restart Unsloth to repair it."
)
_VERIFIED_SUFFIX = ".verified"
_DAMAGED_SUFFIX = ".damaged-"
_BATCH_ROWS = 200
_MAX_ROWID = 2**63 - 1
# integrity_check also lists rows that break a NOT NULL, CHECK or type rule; that is not damage.
_ROW_RULE_FINDING = re.compile(r" value in |^CHECK constraint failed")
_CORRUPT_CODES = frozenset((sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB))


def is_corruption_error(exc: BaseException) -> bool:
    return (getattr(exc, "sqlite_errorcode", None) or 0) & 0xFF in _CORRUPT_CODES


def _sibling(db_path: Path, suffix: str) -> Path:
    return db_path.with_name(db_path.name + suffix)


def request_check(db_path: Path) -> None:
    """Have the next start check this database."""
    _sibling(db_path, _VERIFIED_SUFFIX).unlink(missing_ok = True)


def request_check_everywhere() -> None:
    """The failing request does not say whose database it read, so every account's is checked."""
    try:
        from core.training.account_jobs import startup_reconciliation_accounts
        from utils.account_context import run_as
        from utils.paths import studio_db_path

        for account in startup_reconciliation_accounts():
            request_check(run_as(account, studio_db_path))
    except Exception:  # noqa: BLE001 -- the request still has to be answered
        logger.warning("Could not schedule a database check", exc_info = True)


def _left_open_by_a_reboot(db_path: Path) -> bool:
    """A clean close removes the WAL, and only a machine that went down can lose flushed pages."""
    try:
        import psutil
        wal = _sibling(db_path, "-wal").stat()
        return wal.st_size > 0 and wal.st_mtime < psutil.boot_time()
    except Exception:  # noqa: BLE001 -- no WAL, or a host that hides its boot time
        return False


def repair_if_damaged(db_path: Path) -> Optional[Path]:
    """Call before anything holds the database open. Returns the kept damaged copy when it repaired."""
    try:
        if not db_path.is_file() or db_path.stat().st_size == 0:
            return None
        verified = _sibling(db_path, _VERIFIED_SUFFIX)
        if verified.exists() and not _left_open_by_a_reboot(db_path):
            return None
        verified.unlink(missing_ok = True)
        kept = _check_and_repair(db_path)
        verified.touch(mode = 0o600)
        return kept
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Could not check %s for damage: %s", db_path, exc)
        return None


def _is_sound(conn: sqlite3.Connection) -> bool:
    try:
        return all(
            finding == "ok" or _ROW_RULE_FINDING.search(finding)
            for (finding,) in conn.execute("PRAGMA integrity_check(1000)")
        )
    except sqlite3.DatabaseError as exc:
        if is_corruption_error(exc):
            return False
        raise


def _check_and_repair(db_path: Path) -> Optional[Path]:
    with closing(sqlite_gate.connect(db_path, timeout = 5.0, isolation_level = None)) as conn:
        if _is_sound(conn):
            return None
        logger.error("%s is damaged, most likely by a power cut; repairing it", db_path)
        # Fails while another process writes, which leaves the repair to a later start.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
        kept = _keep_copy(db_path)
        try:
            conn.execute("REINDEX")
            if _is_sound(conn):
                logger.warning("Repaired %s without losing rows; the old file is %s", db_path, kept)
                return kept
        except sqlite3.DatabaseError as exc:
            logger.info("Rebuilding the indexes was not enough: %s", exc)
        try:
            _rebuild(conn, db_path)
        except BaseException:
            _remove_copy(kept)
            raise
        logger.warning("Repaired %s from its readable rows; the old file is %s", db_path, kept)
        return kept


def _keep_copy(db_path: Path) -> Path:
    size = db_path.stat().st_size
    if shutil.disk_usage(db_path.parent).free < 4 * size:
        raise OSError(f"repairing needs {4 * size} bytes of free disk space")
    kept = _sibling(db_path, _DAMAGED_SUFFIX + time.strftime("%Y%m%d-%H%M%S"))
    for suffix in ("", "-wal"):
        source = _sibling(db_path, suffix)
        if source.exists():
            shutil.copy2(source, _sibling(kept, suffix))
    # The first copy holds the most, and the newest ones the latest chats.
    copies = sorted(
        path
        for path in db_path.parent.glob(f"{db_path.name}{_DAMAGED_SUFFIX}*")
        if not path.name.endswith(("-wal", "-shm"))
    )
    for old in copies[1:-2]:
        _remove_copy(old)
    return kept


def _remove_copy(kept: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        _sibling(kept, suffix).unlink(missing_ok = True)


def _rebuild(damaged: sqlite3.Connection, db_path: Path) -> None:
    """Copy every readable row into a fresh file, then write that over the original in one transaction."""
    fresh_path = _sibling(db_path, ".repairing")
    fresh_path.unlink(missing_ok = True)
    os.close(os.open(fresh_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        with closing(sqlite_gate.connect(fresh_path, isolation_level = None)) as fresh:
            for pragma in ("page_size", "auto_vacuum", "user_version"):
                value = damaged.execute(f"PRAGMA {pragma}").fetchone()[0]
                fresh.execute(f"PRAGMA {pragma}={value}")
            fresh.execute("PRAGMA synchronous=OFF")
            fresh.execute("PRAGMA ignore_check_constraints=ON")
            schema = damaged.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
            tables = [name for kind, name, _ in schema if kind == "table"]
            fresh.execute("BEGIN")
            for kind, _, sql in schema:
                if kind == "table":
                    fresh.execute(sql)
            for table in tables:
                _copy_table(damaged, fresh, table)
            _restore_references(fresh, tables)
            # Last, so no trigger fires on the copy and a lost page cannot trip a half-built index.
            for kind, _, sql in schema:
                if kind != "table":
                    fresh.execute(sql)
            fresh.execute("COMMIT")
            if not _is_sound(fresh):
                raise sqlite3.DatabaseError("the rebuilt database did not pass its check")
            fresh.backup(damaged)
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            _sibling(fresh_path, suffix).unlink(missing_ok = True)


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _copy_table(damaged: sqlite3.Connection, fresh: sqlite3.Connection, table: str) -> None:
    # hidden: 2 and 3 are generated columns, which take no value.
    info = [
        row
        for row in fresh.execute(f"PRAGMA table_xinfo({_quoted(table)})")
        if row[6] not in (2, 3)
    ]
    names = ", ".join(_quoted(row[1]) for row in info)
    try:
        fresh.execute(f"SELECT rowid FROM {_quoted(table)} LIMIT 0")
        rows = _readable_rowid_rows(damaged, _quoted(table), names)
        names = f"rowid, {names}"
    except sqlite3.OperationalError:
        key = [_quoted(row[1]) for row in sorted(info, key = lambda row: row[5]) if row[5]]
        rows = _readable_keyed_rows(damaged, _quoted(table), names, key)
    marks = ", ".join("?" * (len(info) + names.startswith("rowid")))
    insert = f"INSERT OR IGNORE INTO {_quoted(table)} ({names}) VALUES ({marks})"
    batch = []
    for row in rows:
        batch.append(tuple(row))
        if len(batch) >= _BATCH_ROWS:
            fresh.executemany(insert, batch)
            batch.clear()
    fresh.executemany(insert, batch)


def _readable_rowid_rows(conn: sqlite3.Connection, table: str, names: str) -> Iterator[tuple]:
    start: Optional[int] = 0
    while start is not None:
        last = start
        try:
            for row in conn.execute(
                f"SELECT rowid, {names} FROM {table} NOT INDEXED WHERE rowid >= ? ORDER BY rowid",
                (start,),
            ):
                last = row[0]
                yield row
            return
        except sqlite3.DatabaseError as exc:
            logger.warning("Skipping unreadable rows of %s: %s", table, exc)
        start = _next_readable_rowid(conn, table, last + 1)


def _next_readable_rowid(conn: sqlite3.Connection, table: str, start: int) -> Optional[int]:
    """The first key at or after ``start`` that a seek reaches, stepping over dead pages."""

    def seek(at: int) -> Optional[int]:
        try:
            row = conn.execute(
                f"SELECT rowid FROM {table} NOT INDEXED WHERE rowid >= ? ORDER BY rowid LIMIT 1",
                (at,),
            ).fetchone()
        except sqlite3.DatabaseError:
            return None
        return row[0] if row else None

    found = seek(start)
    dead, step = start, 1
    while found is None and start + step <= _MAX_ROWID:
        dead, found = start + step // 2, seek(start + step)
        step *= 2
    if found is None:
        return None
    reach = found
    while reach - dead > 1:
        middle = (dead + reach) // 2
        nearer = seek(middle)
        if nearer is None:
            dead = middle
        else:
            found, reach = min(found, nearer), middle
    return found


def _readable_keyed_rows(
    conn: sqlite3.Connection, table: str, names: str, key: list[str]
) -> Iterator[tuple]:
    """WITHOUT ROWID tables: from both ends, so one damaged stretch costs only itself."""
    for direction in ("ASC", "DESC"):
        order = ", ".join(f"{column} {direction}" for column in key)
        try:
            yield from conn.execute(f"SELECT {names} FROM {table} ORDER BY {order}")
            return
        except sqlite3.DatabaseError as exc:
            logger.warning("Skipping unreadable rows of %s: %s", table, exc)


def _restore_references(fresh: sqlite3.Connection, tables: list[str]) -> None:
    """A lost chat row must not take its messages along; other rows without their parent go."""
    if {"chat_threads", "chat_messages"} <= set(tables):
        fresh.execute(
            "INSERT INTO chat_threads (id, title, model_type, archived, created_at) "
            "SELECT thread_id, 'Recovered chat', 'base', 0, MIN(created_at) FROM chat_messages "
            "WHERE thread_id NOT IN (SELECT id FROM chat_threads) GROUP BY thread_id"
        )
    changed = True
    while changed:
        changed = False
        for table in tables:
            for link in fresh.execute(f"PRAGMA foreign_key_list({_quoted(table)})").fetchall():
                parent, column, target, on_delete = link[2], link[3], link[4], link[6]
                if parent not in tables:
                    continue
                target = target or next(
                    row[1]
                    for row in fresh.execute(f"PRAGMA table_info({_quoted(parent)})")
                    if row[5]
                )
                action = (
                    f"UPDATE {_quoted(table)} SET {_quoted(column)} = NULL"
                    if on_delete == "SET NULL"
                    else f"DELETE FROM {_quoted(table)}"
                )
                changed |= (
                    fresh.execute(
                        f"{action} WHERE {_quoted(column)} IS NOT NULL AND {_quoted(column)} NOT IN "
                        f"(SELECT {_quoted(target)} FROM {_quoted(parent)})"
                    ).rowcount
                    > 0
                )
