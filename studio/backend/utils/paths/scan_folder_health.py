# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import errno
import os
from typing import Optional

STATUS_OK = "ok"
STATUS_PERMISSION_DENIED = "permission_denied"
STATUS_MISSING = "missing"
STATUS_UNREADABLE = "unreadable"
STATUS_PARTIAL = "partial"
STATUS_SLOW = "slow"
STATUS_UNKNOWN = "unknown"


_PROBE_DEPTH = 2
_PROBE_OPEN_LIMIT = 64
# HF weights sit under snapshots/<commit>/; a refusal there looks healthy but empty.
_HF_SNAPSHOTS_DIR = "snapshots"
_HF_HOME_HUB_DIR = "hub"


def _probe_dir(path: str, *, depth: int, budget: list[int]) -> tuple[str, Optional[str]]:
    """budget is shared and spent per open; STATUS_UNKNOWN means the tail was never seen."""
    if budget[0] <= 0:
        return STATUS_UNKNOWN, None
    budget[0] -= 1
    subdirs: list[tuple[str, str]] = []
    truncated = False
    try:
        with os.scandir(path) as entries:
            if depth <= 0:
                next(entries, None)
                return STATUS_OK, None
            for entry in entries:
                if len(subdirs) >= budget[0]:
                    truncated = True
                    break
                try:
                    if entry.is_dir():
                        subdirs.append((entry.name, entry.path))
                except OSError as error:
                    return classify_scan_error(error), entry.path
    except OSError as error:
        return classify_scan_error(error), path
    for name, subdir in subdirs:
        child_depth = depth - 1
        if child_depth <= 0 and name == _HF_SNAPSHOTS_DIR:
            # Deeper only here: raising depth everywhere lets diffusers components burn the budget.
            child_depth = 1
        elif depth == _PROBE_DEPTH and name == _HF_HOME_HUB_DIR:
            child_depth = depth
        status, cause = _probe_dir(subdir, depth = child_depth, budget = budget)
        if status == STATUS_MISSING:
            continue
        if status != STATUS_OK:
            return status, cause or subdir
    return (STATUS_UNKNOWN, None) if truncated else (STATUS_OK, None)


def probe_folder(path: str, *, children: bool = False) -> tuple[str, Optional[str]]:
    if not children:
        return _probe_dir(path, depth = 0, budget = [1])
    return _probe_dir(path, depth = _PROBE_DEPTH, budget = [_PROBE_OPEN_LIMIT])


def probe_status(path: str, *, children: bool = False) -> str:
    return probe_folder(path, children = children)[0]


def is_readable_dir(path: str) -> bool:
    """os.access misses macOS TCC and Windows ACL refusals."""
    if not os.access(path, os.R_OK | os.X_OK):
        return False
    return probe_status(path) == STATUS_OK


# CPython folds Windows media failures like ERROR_NOT_READY onto EACCES.
_WINDOWS_PERMISSION = frozenset((5, 65, 1314))
_WINDOWS_MISSING = frozenset((2, 3, 15, 20, 21, 53, 55, 67, 161, 206, 267))


def classify_scan_error(error: OSError) -> str:
    winerror = getattr(error, "winerror", None)
    if winerror is not None:
        if winerror in _WINDOWS_PERMISSION:
            return STATUS_PERMISSION_DENIED
        return STATUS_MISSING if winerror in _WINDOWS_MISSING else STATUS_UNREADABLE
    if isinstance(error, PermissionError) or error.errno in (errno.EACCES, errno.EPERM):
        return STATUS_PERMISSION_DENIED
    if isinstance(error, FileNotFoundError) or error.errno in (errno.ENOENT, errno.ENOTDIR):
        return STATUS_MISSING
    return STATUS_UNREADABLE


_MAX_TRACKED = 256
_failed: dict[str, tuple[str, str]] = {}


def _record(path: str, status: str, cause: str) -> None:
    if len(_failed) >= _MAX_TRACKED:
        _failed.clear()
    _failed[path] = (status, cause)


def record_scan_failure(path: str, error: OSError) -> None:
    _record(path, classify_scan_error(error), path)


def record_scan_slow(path: str) -> None:
    _record(path, STATUS_SLOW, path)


def clear_scan_slow(path: str) -> None:
    entry = _failed.get(path)
    if entry is not None and entry[0] == STATUS_SLOW:
        _failed.pop(path, None)


def clear_scan_failure(path: str) -> None:
    if _failed:
        _failed.pop(path, None)


def note_scan_folder_scanned(path: str, *, found: bool) -> None:
    status, cause = probe_folder(path, children = True)
    if status == STATUS_UNKNOWN:
        # Out of budget proves nothing; only recheck the directory that refused last time.
        _recheck_cause(path)
        return
    if status == STATUS_OK:
        clear_scan_failure(path)
        return
    if found:
        status = STATUS_PARTIAL
    _record(path, status, cause or path)


def _recheck_cause(path: str) -> None:
    entry = _failed.get(path)
    if entry is None:
        return
    if probe_status(entry[1]) == STATUS_OK:
        _failed.pop(path, None)


def scan_folder_status(path: str) -> str:
    if not _failed:
        return STATUS_OK
    entry = _failed.get(path)
    return STATUS_OK if entry is None else entry[0]


def unread_scan_path(path: str) -> Optional[str]:
    """What the last scan could not read: ``path`` itself, a folder below it, or None."""
    entry = _failed.get(path)
    return None if entry is None else entry[1]


def refresh_failed_scan_folders(folders: list[dict]) -> None:
    if not _failed:
        return
    for folder in folders:
        path = str(folder.get("path", ""))
        entry = _failed.get(path)
        # Probing a slow folder could hang this request; its abandoned scan clears the mark.
        if entry is None or entry[0] == STATUS_SLOW:
            continue
        previous = entry[0]
        status, cause = probe_folder(path, children = True)
        if status == STATUS_UNKNOWN:
            _recheck_cause(path)
            continue
        if status == STATUS_OK:
            _failed.pop(path, None)
            continue
        if (
            previous == STATUS_PARTIAL
            and status == STATUS_PERMISSION_DENIED
            and cause is not None
            and cause != path
        ):
            # The probe cannot see that models were found.
            status = STATUS_PARTIAL
        _record(path, status, cause or path)


def annotate_scan_folders(folders: list[dict]) -> list[dict]:
    if not _failed:
        return [{**folder, "status": STATUS_OK} for folder in folders]
    return [
        {**folder, "status": scan_folder_status(str(folder.get("path", "")))} for folder in folders
    ]
