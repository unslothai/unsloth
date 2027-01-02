# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import contextlib
import functools
import math
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from loggers import get_logger
from storage import db_repair
from utils.paths.storage_roots import studio_root

logger = get_logger(__name__)

DETAIL_STEP_S = 10
SUMMARY_STEP_S = 60
DETAIL_KEEP_S = 24 * 3600
SUMMARY_KEEP_S = 30 * 24 * 3600

_HOST = (
    "cpu",
    "cpu_temp",
    "cpu_power",
    "ram",
    "decode",
    "disk_read",
    "disk_write",
    "net_recv",
    "net_sent",
)
_HOST_PEAKS = ("cpu", "ram", "cpu_power")
_GPU = ("load", "vram", "temp", "power")
_BEST = frozenset({"decode"})


@dataclass(frozen = True)
class GpuReading:
    key: str
    load: Optional[float] = None
    vram: Optional[float] = None
    temp: Optional[float] = None
    power: Optional[float] = None


@dataclass(frozen = True)
class Reading:
    t: int
    cpu: Optional[float] = None
    cpu_temp: Optional[float] = None
    ram: Optional[float] = None
    decode: Optional[float] = None
    disk_read: Optional[float] = None
    disk_write: Optional[float] = None
    net_recv: Optional[float] = None
    net_sent: Optional[float] = None
    gpus: Sequence[GpuReading] = field(default_factory = tuple)
    cpu_power: Optional[float] = None


def history_path() -> Path:
    return studio_root() / "monitor_history.db"


def _columns(names: Sequence[str], peaks: Sequence[str]) -> str:
    return ", ".join([f"{n} REAL" for n in names] + [f"{n}_peak REAL" for n in peaks])


_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS readings (
    step INTEGER NOT NULL, t INTEGER NOT NULL, {_columns(_HOST, _HOST_PEAKS)},
    PRIMARY KEY (step, t)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS gpus (id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS gpu_readings (
    step INTEGER NOT NULL, t INTEGER NOT NULL, gpu INTEGER NOT NULL, {_columns(_GPU, _GPU)},
    PRIMARY KEY (step, t, gpu)
) WITHOUT ROWID;
"""


@contextlib.contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    path = history_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(path, timeout = 5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        with conn:
            # Old recorders wrote named columns. Leave missing watts NULL, including
            # in their minute summaries. Recheck under the write lock on first use.
            required = ("cpu_power", "cpu_power_peak")
            if not set(required).issubset(
                {row[1] for row in conn.execute("PRAGMA table_info(readings)")}
            ):
                conn.execute("BEGIN IMMEDIATE")
                present = {row[1] for row in conn.execute("PRAGMA table_info(readings)")}
                for name in required:
                    if name not in present:
                        conn.execute(f"ALTER TABLE readings ADD COLUMN {name} REAL")
            yield conn
    finally:
        conn.close()


_repair_lock = threading.Lock()


def _is_damaged(path: Path, check: str = "PRAGMA quick_check(1)") -> bool:
    try:
        with contextlib.closing(sqlite3.connect(path, timeout = 5.0)) as conn:
            return conn.execute(check).fetchone()[0] != "ok"
    except sqlite3.DatabaseError as exc:
        if db_repair.is_corruption_error(exc):
            return True
        raise


def _repair() -> None:
    path = history_path()
    with _repair_lock:
        if not path.exists() or not _is_damaged(path):
            return
        db_repair.request_check(path)
        db_repair.repair_if_damaged(path)
        db_repair.request_check(path)
        # A repair can fail for want of disk space, so only give up on a file that cannot be opened.
        if _is_damaged(path, "SELECT 'ok' FROM (SELECT COUNT(*) FROM sqlite_master)"):
            os.replace(path, path.with_name(f"{path.name}.damaged-unreadable"))
            path.with_name(f"{path.name}-journal").unlink(missing_ok = True)
            logger.warning("monitor history was unreadable; starting a new file")


def _repairs(action):
    @functools.wraps(action)
    def run(*args, **kwargs):
        try:
            return action(*args, **kwargs)
        except sqlite3.DatabaseError as exc:
            if not db_repair.is_corruption_error(exc):
                raise
        _repair()
        return action(*args, **kwargs)

    return run


def _folded(names: Sequence[str], peaks: Sequence[str]) -> str:
    folds = [f"{'MAX' if n in _BEST else 'AVG'}({n}) AS {n}" for n in names]
    return ", ".join(folds + [f"MAX(COALESCE({n}_peak, {n})) AS {n}_peak" for n in peaks])


def _insert(table: str, names: Sequence[str]) -> str:
    return f"INSERT OR REPLACE INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})"


def _summarize(conn: sqlite3.Connection, now: int) -> None:
    minute = now // SUMMARY_STEP_S * SUMMARY_STEP_S
    done = conn.execute("SELECT MAX(t) FROM readings WHERE step = ?", (SUMMARY_STEP_S,)).fetchone()[
        0
    ]
    # Redo the last summary: a restart can leave it half counted.
    since = 0 if done is None else min(done, minute - SUMMARY_STEP_S)
    window = (SUMMARY_STEP_S, SUMMARY_STEP_S, SUMMARY_STEP_S, DETAIL_STEP_S, since, minute)
    for table, names, peaks, extra in (
        ("readings", _HOST, _HOST_PEAKS, ""),
        ("gpu_readings", _GPU, _GPU, ", gpu"),
    ):
        columns = ", ".join([*names, *(f"{n}_peak" for n in peaks)])
        conn.execute(
            f"INSERT OR REPLACE INTO {table} (step, t{extra}, {columns}) "
            f"SELECT ?, t / ? * ? AS bucket{extra}, {_folded(names, peaks)} FROM {table} "
            f"WHERE step = ? AND t >= ? AND t < ? GROUP BY bucket{extra}",
            window,
        )


def _expire(conn: sqlite3.Connection, now: int) -> None:
    for table in ("readings", "gpu_readings"):
        for step, keep in ((DETAIL_STEP_S, DETAIL_KEEP_S), (SUMMARY_STEP_S, SUMMARY_KEEP_S)):
            conn.execute(f"DELETE FROM {table} WHERE step = ? AND t < ?", (step, now - keep))


@_repairs
def save(
    readings: Sequence[Reading],
    *,
    now: Optional[float] = None,
    expire: bool = True,
) -> None:
    if not readings:
        return
    at = int(time.time() if now is None else now)
    with _connect() as conn:
        keys = {gpu.key for reading in readings for gpu in reading.gpus}
        conn.executemany("INSERT OR IGNORE INTO gpus (key) VALUES (?)", [(key,) for key in keys])
        ids = {row["key"]: row["id"] for row in conn.execute("SELECT id, key FROM gpus")}
        conn.executemany(
            _insert("readings", ("step", "t", *_HOST)),
            [(DETAIL_STEP_S, r.t, *(getattr(r, n) for n in _HOST)) for r in readings],
        )
        conn.executemany(
            _insert("gpu_readings", ("step", "t", "gpu", *_GPU)),
            [
                (DETAIL_STEP_S, r.t, ids[gpu.key], *(getattr(gpu, n) for n in _GPU))
                for r in readings
                for gpu in r.gpus
            ],
        )
        _summarize(conn, at)
        if expire:
            _expire(conn, at)


def _rounded(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(value, digits)


@_repairs
def load(
    window_s: int,
    points: int,
    *,
    now: Optional[float] = None,
) -> dict[str, Any]:
    now = time.time() if now is None else now
    at = int(now)
    window_s = max(DETAIL_STEP_S, min(int(window_s), SUMMARY_KEEP_S))
    step = DETAIL_STEP_S if window_s <= DETAIL_KEEP_S else SUMMARY_STEP_S
    bucket = max(1, math.ceil(window_s / max(1, points) / step)) * step
    if not history_path().exists():
        return {"now": now, "bucket_s": bucket, "samples": []}
    scope = (bucket, bucket, step, at - window_s, at + bucket)
    with _connect() as conn:
        hosts = conn.execute(
            f"SELECT t / ? * ? AS bucket, {_folded(_HOST, _HOST_PEAKS)} FROM readings "
            "WHERE step = ? AND t >= ? AND t <= ? GROUP BY bucket ORDER BY bucket",
            scope,
        ).fetchall()
        gpus: dict[int, list[dict[str, Any]]] = {}
        for row in conn.execute(
            f"SELECT t / ? * ? AS bucket, gpus.key AS key, {_folded(_GPU, _GPU)} "
            "FROM gpu_readings JOIN gpus ON gpus.id = gpu "
            "WHERE step = ? AND t >= ? AND t <= ? GROUP BY bucket, gpu ORDER BY bucket, gpu",
            scope,
        ):
            values = {n: _rounded(row[n]) for n in _GPU}
            peaks = {n: _rounded(row[f"{n}_peak"]) for n in _GPU}
            gpus.setdefault(row["bucket"], []).append({"key": row["key"], **values, "peak": peaks})
    return {
        "now": now,
        "bucket_s": bucket,
        "samples": [
            {
                "t": row["bucket"],
                **{n: _rounded(row[n]) for n in _HOST},
                "peak": {n: _rounded(row[f"{n}_peak"]) for n in _HOST_PEAKS},
                "gpus": gpus.get(row["bucket"], []),
            }
            for row in hosts
        ],
    }


@_repairs
def _usage() -> dict[str, Any]:
    path = history_path()
    if not path.exists():
        return {"size_bytes": 0, "oldest_at": None}
    with _connect() as conn:
        oldest = [
            conn.execute("SELECT MIN(t) FROM readings WHERE step = ?", (step,)).fetchone()[0]
            for step in (DETAIL_STEP_S, SUMMARY_STEP_S)
        ]
    known = [t for t in oldest if t is not None]
    return {
        "size_bytes": path.stat().st_size if known else 0,
        "oldest_at": min(known, default = None),
    }


def usage() -> dict[str, Any]:
    try:
        return _usage()
    except sqlite3.DatabaseError as exc:
        if not db_repair.is_corruption_error(exc):
            raise
        file = history_path().stat()
        return {"size_bytes": file.st_size, "oldest_at": int(file.st_mtime)}


@_repairs
def _clear() -> None:
    if not history_path().exists():
        return
    with _connect() as conn:
        for table in ("readings", "gpu_readings", "gpus"):
            conn.execute(f"DELETE FROM {table}")
    conn = sqlite3.connect(history_path(), timeout = 5.0)
    try:
        conn.execute("VACUUM")
    finally:
        conn.close()


def clear() -> None:
    path = history_path()
    try:
        _clear()
    except sqlite3.DatabaseError as exc:
        if not db_repair.is_corruption_error(exc):
            raise
        path.unlink(missing_ok = True)
        path.with_name(f"{path.name}-journal").unlink(missing_ok = True)
    db_repair.remove_damaged_copies(path)
