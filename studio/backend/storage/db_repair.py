# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import struct
import sys
import time
from contextlib import closing
from itertools import chain
from pathlib import Path
from typing import BinaryIO, Generator, Iterator, Optional

from storage import sqlite_gate

logger = logging.getLogger(__name__)

DAMAGED_DETAIL = (
    "Unsloth's chat database is damaged, most likely by a power cut or a crash. "
    "Restart Unsloth to repair it."
)
_VERIFIED_SUFFIX = ".verified"
_DAMAGED_SUFFIX = ".damaged-"
_BATCH_ROWS = 200
_READ_AHEAD_BYTES = 1 << 20
# integrity_check also lists rows that break a NOT NULL, CHECK or type rule; that is not damage.
_ROW_RULE_FINDING = re.compile(r" value in |^CHECK constraint failed")
# Python 3.10's sqlite3 has neither SQLITE_CORRUPT (11) and SQLITE_NOTADB (26) nor an error code, only SQLite's text.
_CORRUPT_CODES = frozenset((11, 26))
_CORRUPT_TEXT = re.compile(
    r"disk image is malformed|^malformed database schema|^file is not a database"
)


def is_corruption_error(exc: BaseException) -> bool:
    if sys.version_info < (3, 11):
        return isinstance(exc, sqlite3.DatabaseError) and bool(_CORRUPT_TEXT.search(str(exc)))
    return (getattr(exc, "sqlite_errorcode", None) or 0) & 0xFF in _CORRUPT_CODES


def _sibling(db_path: Path, suffix: str) -> Path:
    return db_path.with_name(db_path.name + suffix)


def request_check(db_path: Path) -> None:
    _sibling(db_path, _VERIFIED_SUFFIX).unlink(missing_ok = True)


def request_check_everywhere() -> None:
    try:
        from core.training.account_jobs import startup_reconciliation_accounts
        from utils.account_context import run_as
        from utils.paths import studio_db_path

        for account in startup_reconciliation_accounts():
            request_check(run_as(account, studio_db_path))
    except Exception:  # noqa: BLE001
        logger.warning("Could not schedule a database check", exc_info = True)


def _left_open_by_a_reboot(db_path: Path) -> bool:
    try:
        import psutil
        wal = _sibling(db_path, "-wal").stat()
        return wal.st_size > 0 and wal.st_mtime < psutil.boot_time()
    except Exception:  # noqa: BLE001
        return False


def repair_if_damaged(db_path: Path) -> Optional[Path]:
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


def _read_ahead(db_path: Path) -> None:
    """integrity_check walks the trees page by page, so on a cold disk nearly every page is a separate read.
    One pass over the file first puts them all in the system's cache."""
    try:
        import psutil

        if db_path.stat().st_size > psutil.virtual_memory().available // 2:
            return
        # POSIX drops SQLite's locks when any handle on the file closes, so nothing else here may have it open.
        if os.name != "nt":
            path = str(db_path.resolve())
            if any(opened.path == path for opened in psutil.Process().open_files()):
                return
        buffer = bytearray(_READ_AHEAD_BYTES)
        with open(db_path, "rb", buffering = 0) as file:
            while file.readinto(buffer):
                pass
    except Exception:  # noqa: BLE001 -- only the speed depends on it
        logger.debug("Could not read %s ahead", db_path, exc_info = True)


def _check_and_repair(db_path: Path) -> Optional[Path]:
    _read_ahead(db_path)
    with closing(sqlite_gate.connect(db_path, isolation_level = None)) as conn:
        if _is_sound(conn):
            return None
    logger.error("%s is damaged, most likely by a power cut; repairing it", db_path)
    kept = _keep_copy(db_path)
    try:
        # POSIX drops SQLite's locks when any handle on the file closes, so this one outlives them.
        with open(db_path, "rb", buffering = 0) as file, closing(_lock_out_others(db_path)) as conn:
            if not _reindex(conn):
                _rebuild(conn, db_path, file)
    except BaseException:
        _remove_copy(kept)
        raise
    logger.warning("Repaired %s; the damaged file is kept as %s", db_path, kept)
    return kept


def _lock_out_others(db_path: Path) -> sqlite3.Connection:
    conn = sqlite_gate.connect(db_path, timeout = 5.0, isolation_level = None)
    try:
        conn.execute("PRAGMA locking_mode=EXCLUSIVE").fetchall()
        # The mode keeps the lock after the transaction ends.
        conn.execute("BEGIN EXCLUSIVE")
        conn.execute("ROLLBACK")
        return conn
    except BaseException:
        conn.close()
        raise


def _reindex(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("REINDEX")
        return _is_sound(conn)
    except sqlite3.DatabaseError as exc:
        logger.info("Rebuilding the indexes was not enough: %s", exc)
        return False


def _keep_copy(db_path: Path) -> Path:
    size = db_path.stat().st_size
    if shutil.disk_usage(db_path.parent).free < 4 * size:
        raise OSError(f"repairing needs {4 * size} bytes of free disk space")
    kept = _sibling(db_path, _DAMAGED_SUFFIX + time.strftime("%Y%m%d-%H%M%S"))
    for suffix in ("", "-wal"):
        source = _sibling(db_path, suffix)
        if source.exists():
            shutil.copy2(source, _sibling(kept, suffix))
    copies = sorted(
        path
        for path in db_path.parent.glob(f"{db_path.name}{_DAMAGED_SUFFIX}*")
        if not path.name.endswith(("-wal", "-shm"))
    )
    for old in copies[1:-2]:
        _remove_copy(old)
    return kept


def remove_damaged_copies(db_path: Path) -> None:
    """Clearing the chat history must not leave the chats in a copy."""
    for path in db_path.parent.glob(f"{db_path.name}{_DAMAGED_SUFFIX}*"):
        try:
            path.unlink(missing_ok = True)
        except OSError as exc:
            logger.warning("Could not delete %s: %s", path, exc)


def _remove_copy(kept: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        _sibling(kept, suffix).unlink(missing_ok = True)


def _rebuild(damaged: sqlite3.Connection, db_path: Path, file: BinaryIO) -> None:
    fresh_path = _sibling(db_path, ".repairing")
    fresh_path.unlink(missing_ok = True)
    os.close(os.open(fresh_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        # _leaf_bounds reads the main file, so bring it up to date.
        damaged.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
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
                _copy_table(damaged, fresh, table, file)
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


def _copy_table(
    damaged: sqlite3.Connection, fresh: sqlite3.Connection, table: str, file: BinaryIO
) -> None:
    # hidden: 2 and 3 are generated columns, which take no value.
    info = [
        row
        for row in fresh.execute(f"PRAGMA table_xinfo({_quoted(table)})")
        if row[6] not in (2, 3)
    ]
    names = ", ".join(_quoted(row[1]) for row in info)
    try:
        fresh.execute(f"SELECT rowid FROM {_quoted(table)} LIMIT 0")
        key = ["rowid"]
        names = f"rowid, {names}"
    except sqlite3.OperationalError:
        key = [_quoted(row[1]) for row in sorted(info, key = lambda row: row[5]) if row[5]]
    marks = ", ".join("?" * (len(info) + (key == ["rowid"])))
    insert = f"INSERT OR IGNORE INTO {_quoted(table)} ({names}) VALUES ({marks})"
    batch = []
    for row in _readable_rows(damaged, table, names, key, file):
        batch.append(tuple(row))
        if len(batch) >= _BATCH_ROWS:
            fresh.executemany(insert, batch)
            batch.clear()
    fresh.executemany(insert, batch)


def _readable_rows(
    conn: sqlite3.Connection, table: str, names: str, key: list[str], file: BinaryIO
) -> Iterator[tuple]:
    """Reads each leaf range separately, so a dead page costs only its rows; a misread bound cannot lose one."""
    root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (table,)).fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    columns, marks = ", ".join(key), ", ".join("?" * len(key))
    # "rowid > bound" would first visit the page left of the bound, which may be the dead one.
    after = "rowid >= ? + 1" if key == ["rowid"] else f"({columns}) > ({marks})"

    source = f"FROM {_quoted(table)} NOT INDEXED"
    lower: Optional[tuple] = None
    skipped = False
    for upper in chain(_leaf_bounds(file, page_size, root, len(key), set()), (None,)):
        wheres = [after] * (lower is not None)
        wheres += [f"({columns}) <= ({marks})"] * (upper is not None)
        where = f"WHERE {' AND '.join(wheres)}" if wheres else ""
        query = f"{source} {where} ORDER BY {columns}"
        skipped |= yield from _readable_range(
            conn, names, columns, query, (*(lower or ()), *(upper or ()))
        )
        lower = upper
    if skipped:
        logger.warning("Skipped unreadable rows of %s", table)
        # A seek fails on a broken row in its way, which a scan from either end walks past.
        for direction in ("ASC", "DESC"):
            order = ", ".join(f"{column} {direction}" for column in key)
            yield from _readable_range(conn, names, columns, f"{source} ORDER BY {order}", ())


def _readable_range(
    conn: sqlite3.Connection, names: str, columns: str, query: str, bounds: tuple
) -> Generator[tuple, None, bool]:
    done, skipped = 0, False
    while True:
        try:
            for row in conn.execute(f"SELECT {names} {query} LIMIT -1 OFFSET {done}", bounds):
                done += 1
                yield row
            return skipped
        except sqlite3.DatabaseError:
            skipped = True
        # sqlite3 reads one row ahead, so the row the scan stopped at may itself be fine.
        one = f"{query} LIMIT 1 OFFSET {done}"
        try:
            if conn.execute(f"SELECT {columns} {one}", bounds).fetchone() is None:
                return skipped
        except sqlite3.DatabaseError:
            return skipped
        try:
            yield from conn.execute(f"SELECT {names} {one}", bounds).fetchall()
        except sqlite3.DatabaseError:
            pass
        done += 1


def _leaf_bounds(
    file: BinaryIO,
    page_size: int,
    page: int,
    key_columns: int,
    seen: set[int],
    depth: int = 0,
) -> Iterator[tuple]:
    """The keys in a b-tree's interior pages (https://www.sqlite.org/fileformat2.html#b_tree_pages)."""
    # A damaged pointer can be zero, or lead back up and loop without end.
    if page < 1 or depth > 20 or page in seen:
        return
    seen.add(page)
    file.seek((page - 1) * page_size)
    data = file.read(page_size)
    if len(data) < page_size or data[0] not in (2, 5):
        return
    for i in range(min(int.from_bytes(data[3:5], "big"), (page_size - 12) // 2)):
        cell = int.from_bytes(data[12 + 2 * i : 14 + 2 * i], "big")
        child = int.from_bytes(data[cell : cell + 4], "big")
        yield from _leaf_bounds(file, page_size, child, key_columns, seen, depth + 1)
        try:
            value, at = _varint(data, cell + 4)
            if data[0] == 5:
                yield (value,)
            else:
                yield _key_of(data[at : at + _local_bytes(value, page_size)], key_columns)
        except (IndexError, ValueError):
            continue
    last = int.from_bytes(data[8:12], "big")
    yield from _leaf_bounds(file, page_size, last, key_columns, seen, depth + 1)


def _local_bytes(payload: int, page_size: int) -> int:
    fits = (page_size - 12) * 64 // 255 - 23
    return payload if payload <= fits else (page_size - 12) * 32 // 255 - 23


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = 0
    for i in range(9):
        byte = data[at + i]
        if i == 8:
            value = value << 8 | byte
        else:
            value = value << 7 | byte & 0x7F
            if byte < 0x80:
                break
    return value - (1 << 64) if value >> 63 else value, at + i + 1


def _key_of(record: bytes, columns: int) -> tuple:
    at, header = _varint(record, 0)[0], _varint(record, 0)[1]
    key = []
    for _ in range(columns):
        kind, header = _varint(record, header)
        size = (0, 1, 2, 3, 4, 6, 8, 8, 0, 0)[kind] if kind < 10 else (kind - 12) // 2
        value = record[at : at + size]
        if kind in (0, 10, 11) or len(value) < size:
            raise ValueError("not a whole key")
        if kind in (8, 9):
            key.append(kind - 8)
        elif kind == 7:
            key.append(struct.unpack(">d", value)[0])
        elif kind < 7:
            key.append(int.from_bytes(value, "big", signed = True))
        else:
            key.append(value.decode() if kind % 2 else value)
        at += size
    return tuple(key)


def _restore_references(fresh: sqlite3.Connection, tables: list[str]) -> None:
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
            info = fresh.execute(f"PRAGMA table_info({_quoted(table)})").fetchall()
            required = {row[1] for row in info if row[3] or row[5]}
            for link in fresh.execute(f"PRAGMA foreign_key_list({_quoted(table)})").fetchall():
                parent, column, target = link[2:5]
                if parent not in tables:
                    continue
                target = target or next(
                    row[1]
                    for row in fresh.execute(f"PRAGMA table_info({_quoted(parent)})")
                    if row[5]
                )
                # An optional link is cleared, so a chat outlives its lost project.
                action = (
                    f"DELETE FROM {_quoted(table)}"
                    if column in required
                    else f"UPDATE {_quoted(table)} SET {_quoted(column)} = NULL"
                )
                changed |= (
                    fresh.execute(
                        f"{action} WHERE {_quoted(column)} IS NOT NULL AND {_quoted(column)} NOT IN "
                        f"(SELECT {_quoted(target)} FROM {_quoted(parent)})"
                    ).rowcount
                    > 0
                )
