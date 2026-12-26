# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Folder listings and file stats that the steps of one scan share.

A listing judges each cached file many times, and every lookup is slow on Windows (virus scanner) and on
network drives. Inside a scan memo each folder is listed once and each file is looked up once; outside one
every call asks the disk, so nothing outlives a request.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Callable, Iterator, TypeVar

from utils.scan_memo import memoized, remembered

_T = TypeVar("_T")


def _unreadable() -> set:
    return memoized(("scan_unreadable",), set)


def note_unreadable(path) -> None:
    _unreadable().add(os.fspath(path))


def was_unreadable(folder_name: str) -> bool:
    """True when this scan failed to read something in a folder of that name: its answers may be wrong."""
    return any(folder_name in Path(path).parts for path in tuple(_unreadable()))


def _once(kind: str, path, compute: Callable[[], _T]) -> _T:
    """Keeps an OSError too, so a dead link is not asked about again."""

    def attempt() -> tuple:
        try:
            return compute(), None
        except OSError as exc:
            if not isinstance(exc, (FileNotFoundError, NotADirectoryError)):
                note_unreadable(path)
            return None, exc

    value, error = memoized((kind, os.fspath(path)), attempt)
    if error is not None:
        raise error.with_traceback(None)
    return value


def scan_stat(path) -> os.stat_result:
    return _once("scan_stat", path, lambda: os.stat(path))


def scan_resolve(path: Path) -> Path:
    """For folders: resolving walks every part of the path."""
    return _once("scan_resolve", path, path.resolve)


def _is_kind(path: Path, kind: Callable[[int], bool], name: str) -> bool:
    try:
        return kind(scan_stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        # pathlib decides which other errors mean "no"; the versions differ.
        return getattr(path, name)()


class ScanEntry:
    """A listed name. The listing already says file, folder or link; only a link's target needs a lookup."""

    __slots__ = ("path", "name", "_entry")

    def __init__(self, entry: os.DirEntry) -> None:
        self.path = Path(entry.path)
        self.name = entry.name
        self._entry = entry

    def is_symlink(self) -> bool:
        return self._entry.is_symlink()

    def is_file(self) -> bool:
        return self._is(stat.S_ISREG, "is_file")

    def is_dir(self) -> bool:
        return self._is(stat.S_ISDIR, "is_dir")

    def is_broken_link(self) -> bool:
        return self.is_symlink() and not _is_kind(self.path, bool, "exists")

    def _is(self, kind: Callable[[int], bool], name: str) -> bool:
        try:
            # A Windows junction (named by Python 3.12+) lists as a folder even when its target is gone.
            if not self._entry.is_symlink() and not getattr(self._entry, "is_junction", bool)():
                return getattr(self._entry, name)()
        except OSError:
            pass
        return _is_kind(self.path, kind, name)

    def stat(self) -> os.stat_result:
        """Not DirEntry.stat(): on Windows that has no inode and can lag behind a file being written."""
        return scan_stat(self.path)


def folder_entries(folder) -> list[ScanEntry]:
    def read() -> list[ScanEntry]:
        with os.scandir(folder) as entries:
            return [ScanEntry(entry) for entry in entries]

    return _once("scan_folder", folder, read)


def tree_entries(folder) -> Iterator[ScanEntry]:
    """Everything below a folder in the order of rglob("*"): linked folders are named, not entered."""

    def listed(path) -> list[ScanEntry]:
        try:
            return folder_entries(path)
        except OSError:
            return []

    yield from listed(folder)
    pending = [folder]
    while pending:
        for entry in listed(pending.pop()):
            try:
                enter = not entry.is_symlink() and entry.is_dir()
            except OSError:
                continue
            if enter:
                yield from listed(entry.path)
                pending.append(entry.path)


def relative_name(path: Path, folder: Path) -> str:
    """path.relative_to(folder).as_posix(), which took a third of a listing's time."""
    text, start = str(path), f"{folder}{os.sep}"
    if text.startswith(start):
        return text[len(start) :].replace(os.sep, "/")
    return path.relative_to(folder).as_posix()


def is_unlisted(path: Path) -> bool:
    """True when this scan already listed the folder and the listing does not name it in any case."""
    folder = os.fspath(path.parent)
    entries, _error = remembered(("scan_folder", folder)) or (None, None)
    # "~": a Windows short name is never listed.
    if entries is None or path.name in ("", "..") or "~" in path.name or not path.name.isascii():
        return False
    names = memoized(("scan_names", folder), lambda: {entry.name.lower() for entry in entries})
    return path.name.lower() not in names


def scan_is_file(path: Path) -> bool:
    return not is_unlisted(path) and _is_kind(path, stat.S_ISREG, "is_file")


def scan_is_dir(path: Path) -> bool:
    return _is_kind(path, stat.S_ISDIR, "is_dir")


def scan_exists(path: Path) -> bool:
    return not is_unlisted(path) and _is_kind(path, bool, "exists")
