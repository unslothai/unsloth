# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import os
import re
import shutil
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any, Hashable, Iterable, Optional

from utils.process_lifetime import pid_is_running

# At most 9 digits: pid_is_running raises on an impossible pid.
_DIR_RE = re.compile(r"sdcpp_loras_(\d{1,9})_")
_MIN_FREE_BYTES = 5 * 1024**3
# Reentrant: a finalizer can run on the thread that holds it.
_live_lock = threading.RLock()
_live_dirs: set[str] = set()


def file_identity(path: Any) -> Optional[tuple[int, ...]]:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _dir_identity(path: str) -> Optional[tuple[int, ...]]:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_uid


def _remove_dir(path: str) -> None:
    shutil.rmtree(path, ignore_errors = True)
    with _live_lock:
        _live_dirs.discard(path)


def _sweep_locked(root: str) -> None:
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        match = _DIR_RE.match(name)
        path = os.path.join(root, name)
        if match is None or path in _live_dirs:
            continue
        pid = int(match[1])
        # In a container our own pid may name a leftover from an earlier start.
        if pid != os.getpid() and pid_is_running(pid):
            continue
        owner = _dir_identity(path)
        if owner is not None and (os.name != "posix" or owner[2] == os.geteuid()):
            shutil.rmtree(path, ignore_errors = True)


def sweep_leftovers() -> None:
    with contextlib.suppress(OSError), _live_lock:
        _sweep_locked(tempfile.gettempdir())


def _worth_keeping(folder: str) -> bool:
    try:
        if shutil.disk_usage(folder).free < _MIN_FREE_BYTES:
            return False
    except OSError:
        return False
    if not sys.platform.startswith("linux"):
        return True
    from .diffusion_small_host import _RAM_FILESYSTEMS, _fs_type

    kind = _fs_type(Path(folder))
    return kind is not None and kind not in _RAM_FILESYSTEMS


class KeptLoraCopies:
    """Kept outside the folder the engine scans: sd-server lists every file below it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._dir: Optional[str] = None
        self._dir_id: Optional[tuple[int, ...]] = None
        self._files: dict[Hashable, tuple[Hashable, str, tuple[int, ...]]] = {}

    def begin(self, sources: Iterable[Hashable]) -> None:
        """Start a request for ``sources``: every other kept file goes before a new one is written."""
        with self._lock:
            if self._dir is None:
                return
            wanted = set(sources) if _worth_keeping(self._dir) else set()
            self._files = {k: v for k, v in self._files.items() if k in wanted}
            self._prune_locked()

    def link(self, source: Hashable, made_for: Hashable, dst: Any) -> bool:
        with self._lock:
            entry = self._files.get(source)
            if entry is None:
                return False
            if entry[0] == made_for and self._dir_is_ours_locked():
                identity = file_identity(entry[1])
                # Without ctime: every link and unlink moves it.
                if identity is not None and identity[:-1] == entry[2]:
                    try:
                        os.link(entry[1], dst)
                        return True
                    except OSError:
                        pass
            del self._files[source]
            self._prune_locked()
            return False

    def keep(self, source: Hashable, made_for: Hashable, copy: Any) -> None:
        with self._lock:
            if self._closed or not _worth_keeping(tempfile.gettempdir()):
                return
            try:
                if not self._dir_is_ours_locked():
                    self._open_locked()
                kept = os.path.join(self._dir, os.urandom(8).hex())
                os.link(copy, kept)
            except OSError:
                return
            identity = file_identity(kept)
            if identity is not None:
                self._files[source] = (made_for, kept, identity[:-1])

    def close(self) -> None:
        """Safe to repeat: Windows refuses while the engine still has a file open."""
        with self._lock:
            self._closed = True
            self._files = {}
            if self._dir is not None:
                _remove_dir(self._dir)

    def _open_locked(self) -> None:
        self._files = {}
        with _live_lock:
            root = tempfile.gettempdir()
            _sweep_locked(root)
            self._dir = tempfile.mkdtemp(prefix = f"sdcpp_loras_{os.getpid()}_", dir = root)
            _live_dirs.add(self._dir)
        self._dir_id = _dir_identity(self._dir)
        weakref.finalize(self, _remove_dir, self._dir)

    def _dir_is_ours_locked(self) -> bool:
        # A temp-folder cleaner may have removed it, and anyone may have remade that name.
        return self._dir is not None and _dir_identity(self._dir) == self._dir_id

    def _prune_locked(self) -> None:
        if not self._dir_is_ours_locked():
            return
        named = {entry[1] for entry in self._files.values()}
        try:
            for name in os.listdir(self._dir):
                path = os.path.join(self._dir, name)
                if path not in named:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
        except OSError:
            pass
