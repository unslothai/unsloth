# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One listing per folder and one lookup per file within a scan memo; outside one every call asks the disk."""

from __future__ import annotations

import io
import os
import stat
from pathlib import Path
from typing import Callable, Iterator, Optional, TypeVar

from utils.scan_memo import memoized, read_from_disk, remembered

_T = TypeVar("_T")


def _unreadable() -> set:
    return memoized(("scan_unreadable",), set)


def note_unreadable(path) -> None:
    _unreadable().add(os.fspath(path))


def was_unreadable(folder_name: str) -> bool:
    return any(folder_name in Path(path).parts for path in tuple(_unreadable()))


def _once(kind: str, path, compute: Callable[[], _T]) -> _T:
    def attempt() -> tuple:
        try:
            return compute(), None
        except OSError as exc:
            return None, exc

    value, error = read_from_disk((kind, os.fspath(path)), attempt)
    if error is not None:
        if not isinstance(error, (FileNotFoundError, NotADirectoryError)):
            note_unreadable(path)
        raise error.with_traceback(None)
    return value


def scan_stat(path) -> os.stat_result:
    return _once("scan_stat", path, lambda: os.stat(path))


def scan_resolve(path: Path) -> Path:
    return _once("scan_resolve", path, path.resolve)


# Larger files are read again instead of held in memory for the whole scan.
_KEPT_FILE_BYTES = 1 << 20


def scan_bytes(path, limit: int = -1) -> bytes:
    """A small file (config.json, refs/main) once per scan; at most ``limit`` bytes of it."""

    def read() -> Optional[bytes]:
        with open(path, "rb") as handle:
            data = handle.read(_KEPT_FILE_BYTES + 1)
        return data if len(data) <= _KEPT_FILE_BYTES else None

    data = read_from_disk(("scan_bytes", os.fspath(path)), read)
    if data is None:
        with open(path, "rb") as handle:
            return handle.read(limit)
    return data if limit < 0 else data[:limit]


def scan_text(path) -> str:
    """``Path.read_text`` in UTF-8."""
    return io.StringIO(scan_bytes(path).decode("utf-8"), newline = None).read()


def _is_kind(path: Path, kind: Callable[[int], bool], name: str) -> bool:
    try:
        return kind(scan_stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        return getattr(path, name)()


class ScanEntry:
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
            # A Windows junction lists as a folder even when its target is gone.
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
    text, start = str(path), f"{folder}{os.sep}"
    if text.startswith(start):
        return text[len(start) :].replace(os.sep, "/")
    return path.relative_to(folder).as_posix()


def is_unlisted(path: Path) -> bool:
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
