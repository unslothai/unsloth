# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import asyncio
import atexit
import errno
import os
import sqlite3
import stat
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Iterator, Optional

from core.backup import (
    BackupBusy,
    BackupCancelled,
    BackupError,
    BackupNotFound,
    archive,
    contents,
    restore,
)
from loggers import get_logger
from utils import backup_settings
from utils.account_context import OWNER, account_thread, run_as
from utils.paths.storage_roots import studio_root

logger = get_logger(__name__)

_LOCK_NAME = ".backup.lock"
_CHECK_INTERVAL_SECONDS = 60
_BUSY = "A backup or restore is already running. Try again when it is done."

_lock = threading.Lock()
_idle = threading.Event()
_idle.set()
_cancelled = threading.Event()
_state: dict = {"state": "idle", "progress": None, "error": None}
_file_lock = None

_inspected: dict[tuple, "archive.Manifest | str"] = {}


def status() -> dict:
    with _lock:
        current = dict(_state)
    if current["state"] == "idle" and restore.startup_error:
        return {"state": "error", "progress": None, "error": restore.startup_error}
    return current


def _set_progress(fraction: float) -> None:
    _state["progress"] = fraction


def _acquire_file_lock():
    from filelock import FileLock, Timeout

    # A different thread releases this lock.
    lock = FileLock(str(studio_root() / _LOCK_NAME), timeout = 0, thread_local = False)
    try:
        lock.acquire()
    except Timeout:
        raise BackupBusy(_BUSY) from None
    return lock


def _claim(state: str) -> None:
    global _file_lock
    with _lock:
        if not _idle.is_set():
            raise BackupBusy(_BUSY)
        _file_lock = _acquire_file_lock()
        _idle.clear()
        _cancelled.clear()
        restore.startup_error = None
        _state.update(state = state, progress = 0.0, error = None)


def _release(error: Optional[str] = None) -> None:
    global _file_lock
    with _lock:
        _state.update(state = "error" if error else "idle", progress = None, error = error)
        if _file_lock is not None:
            _file_lock.release()
            _file_lock = None
        _idle.set()


def explain(exc: Exception, folder: Optional[Path] = None) -> str:
    if isinstance(exc, BackupError):
        return str(exc)
    if isinstance(exc, OSError):
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None)):
            return "The disk is full. Free some space and try again."
        if isinstance(exc, PermissionError):
            return f"Unsloth is not allowed to use {exc.filename or folder or 'a file it needs'}."
        return f"A file could not be read or written: {exc.filename or folder or exc.strerror}."
    if isinstance(exc, sqlite3.Error):
        return "Your data could not be read. Try again in a moment."
    return "Something went wrong. The log has the details."


def _run_backup(automatic: bool) -> None:
    folder, error = None, None
    try:
        settings = backup_settings.load()
        install_id = backup_settings.install_id()
        folder = backup_settings.folder_in_use(settings)
        archive.sweep_leftovers(studio_root(), folder, install_id)
        from utils.studio_version import get_studio_version

        later_backups, notes = 1, []
        if settings["enabled"]:
            # One more than it keeps, because the oldest goes only after a new one is made.
            made_before = len(_own_automatic(folder, install_id))
            later_backups = max(1, settings["keep"] + 1 - made_before)
        made = archive.create(
            root = studio_root(),
            folder = folder,
            account_ids = contents.managed_account_ids(),
            include_media = bool(settings["include_media"]),
            automatic = automatic,
            app_version = get_studio_version(),
            install_id = install_id,
            later_backups = later_backups,
            warn = notes.append,
            progress = _set_progress,
            cancelled = _cancelled.is_set,
        )
        now = time.time()
        done = {"last_backup_at": now, "last_error": notes[0] if notes else None}
        if automatic:
            done["last_automatic_at"] = now
        backup_settings.update(**done)
        logger.info("backup.finished", name = made.name, automatic = automatic)
        if automatic:
            prune(folder, settings["keep"], install_id, newest = made)
    except BackupCancelled:
        logger.info("backup.cancelled")
    except Exception as exc:  # noqa: BLE001
        error = explain(exc, folder)
        logger.warning("backup.failed", error = str(exc), exc_info = not isinstance(exc, BackupError))
        failed = {"last_error": error}
        if automatic:
            failed["last_attempt_at"] = time.time()
        try:
            backup_settings.update(**failed)
        except Exception as save_error:  # noqa: BLE001
            logger.warning("backup.error_not_saved", error = str(save_error))
    finally:
        _release(error)


def start_backup() -> None:
    _claim("backing_up")
    try:
        account_thread(
            target = _run_backup, account = OWNER, args = (False,), daemon = True, name = "backup"
        ).start()
    except BaseException:
        _release()
        raise


def run_if_due() -> bool:
    if not backup_settings.is_due(backup_settings.load()):
        return False
    try:
        _claim("backing_up")
    except BackupBusy:
        return False
    try:
        due = backup_settings.is_due(backup_settings.load())
    except BaseException:
        _release()
        raise
    if not due:
        _release()
        return False
    _run_backup(True)
    return True


def _inspect(path: Path, info: os.stat_result) -> "archive.Manifest | str":
    key = (str(path), info.st_size, info.st_mtime_ns)
    if key not in _inspected:
        try:
            found = replace(archive.inspect(path), entries = (), accounts = ())
        except BackupError as exc:
            found = str(exc)
        except OSError:
            return "This backup could not be opened."
        if len(_inspected) >= 500:
            _inspected.clear()
        _inspected[key] = found
    return _inspected[key]


def _regular_file(path: Path) -> Optional[os.stat_result]:
    try:
        info = path.lstat()
    except OSError:
        return None
    return info if stat.S_ISREG(info.st_mode) else None


def _files(folder: Path) -> Iterator[tuple[Path, os.stat_result]]:
    for path in folder.iterdir():
        if archive.is_backup_name(path.name) and (info := _regular_file(path)):
            yield path, info


def _age(manifest: "archive.Manifest") -> float:
    from datetime import datetime
    return datetime.fromisoformat(manifest.created_at).timestamp()


def list_backups() -> list[dict]:
    files = _files(backup_settings.folder_in_use())
    rows = []
    for path, info in files:
        found = _inspect(path, info)
        usable = not isinstance(found, str)
        rows.append(
            {
                "name": path.name,
                "size_bytes": info.st_size,
                "created_at": found.created_at if usable else backup_settings.iso(info.st_mtime),
                "automatic": usable and found.automatic,
                "app_version": found.app_version if usable else None,
                "includes_media": usable and found.includes_media,
                "restorable": usable,
                "problem": None if usable else found,
                "_age": _age(found) if usable else info.st_mtime,
            }
        )
    rows.sort(key = lambda row: (row.pop("_age"), row["name"]), reverse = True)
    return rows


def _own_automatic(folder: Path, install_id: str) -> list[tuple[float, Path]]:
    mine = []
    for path, info in _files(folder):
        found = _inspect(path, info) if archive.is_generated_name(path.name) else None
        if (
            isinstance(found, archive.Manifest)
            and found.automatic
            and found.install_id == install_id
        ):
            mine.append((_age(found), path))
    return mine


def prune(
    folder: Path,
    keep: int,
    install_id: str,
    *,
    newest: Optional[Path] = None,
) -> list[str]:
    mine = [(path == newest, age, path) for age, path in _own_automatic(folder, install_id)]
    removed = []
    for _, _, path in sorted(mine, reverse = True)[max(1, keep) :]:
        try:
            path.unlink()
            removed.append(path.name)
        except OSError as exc:
            logger.warning("backup.prune_failed", name = path.name, error = str(exc))
    return removed


def _existing(name: str) -> Path:
    if archive.is_backup_name(name):
        path = backup_settings.folder_in_use() / name
        if _regular_file(path):
            return path
    raise BackupNotFound("That backup no longer exists.")


def delete_backup(name: str) -> None:
    with _unless_checking():
        _existing(name).unlink(missing_ok = True)


def stage_restore(name: str) -> None:
    path = _existing(name)
    _claim("checking")
    try:
        restore.stage(path, progress = _set_progress, cancelled = _cancelled.is_set)
    finally:
        _release()


@contextmanager
def _unless_checking():
    with _lock:
        if _state["state"] == "checking":
            raise BackupBusy("A restore is being prepared. Try again when it is done.")
        lock = _acquire_file_lock() if _idle.is_set() else None
        try:
            yield
        finally:
            if lock is not None:
                lock.release()


def cancel_restore() -> bool:
    with _unless_checking():
        return restore.cancel_pending_restore()


def stop(timeout: float = 5.0) -> None:
    _cancelled.set()
    _idle.wait(timeout)


atexit.register(stop)


async def backup_loop() -> None:
    try:
        while True:
            await asyncio.sleep(_CHECK_INTERVAL_SECONDS)
            try:
                await asyncio.to_thread(run_as, OWNER, run_if_due)
            except Exception as exc:  # noqa: BLE001
                logger.warning("backup.schedule_failed", error = str(exc))
    finally:
        _cancelled.set()
