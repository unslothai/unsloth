# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Standard library only: Studio loads this file alone."""

import json
import os
import re
import shutil
import tempfile
import time

SOURCE_FILE = "unsloth_fp8_source.json"  # must match _fp8_adapter.FP8_SOURCE_FILE
IN_USE_FILE = ".in_use"
PARTIAL = ".partial-"
TEXT_ONLY = "text"
_DAY = 24 * 60 * 60
_HELD = {}


def cache_path():
    chosen = os.environ.get("UNSLOTH_FP8_CACHE_DIR", "").strip()
    own = "unsloth-fp8-%d" % os.getuid() if hasattr(os, "getuid") else "unsloth-fp8"
    if chosen:
        return os.path.join(os.path.abspath(os.path.expanduser(chosen)), own)
    if hasattr(os, "getuid"):
        return os.path.join(tempfile.gettempdir(), own)
    # No owner check on Windows and TEMP can be shared; LocalAppData is ACL'd to this account.
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local"
    )
    return os.path.join(base, "unsloth", "fp8-cache")


def _lock(handle, exclusive):
    try:
        import fcntl
    except ImportError:
        return (
            True  # Windows: a folder with an open file cannot be renamed, which `remove` relies on
        )
    try:
        fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    except OSError:
        return not exclusive  # no locks on this file system: copies load, none is removed
    return True


def hold(folder):
    """Mark `folder` as used by this process until it ends; False when another process is removing it."""
    path = os.path.join(folder, IN_USE_FILE)
    if folder in _HELD:
        try:
            if os.path.samestat(os.fstat(_HELD[folder].fileno()), os.stat(path)):
                return True
        except OSError:
            pass
        _HELD.pop(folder).close()
    try:
        handle = open(path, "a+b")  # NFS shares a lock only on a file open for reading
    except OSError:
        return os.path.isdir(folder)  # a read-only copy: nobody can remove it either
    try:
        kept = _lock(handle, False) and os.path.samestat(os.fstat(handle.fileno()), os.stat(path))
    except OSError:
        kept = False
    if not kept:
        handle.close()
        return False
    _HELD[folder] = handle
    return True


def publish(partial, folder):
    """Give a finished conversion its name, in use from the first moment; a copy that is already there stays."""
    if os.name != "nt":  # there an open file blocks the rename
        hold(partial)
    lock = _HELD.pop(partial, None)
    try:
        os.rename(partial, folder)
    except OSError:
        if lock is not None:
            lock.close()
        if not os.path.isdir(folder):
            raise
    else:
        if lock is not None:
            _HELD[folder] = lock


def _last_used(folder):
    newest = 0
    for entry in os.scandir(folder):
        if not entry.name.endswith((".bin", ".safetensors")):
            continue  # reading the record to find old copies is no use of them
        info = entry.stat(follow_symlinks = False)
        newest = max(newest, info.st_mtime, info.st_atime)
    return newest


def remove(folder, even_unmarked = False):
    """Remove one copy unless a process uses it. Unmarked copies are kept 2 days past last use (atime updates daily)."""
    path = os.path.join(folder, IN_USE_FILE)
    try:
        if (
            not even_unmarked
            and not os.path.exists(path)
            and time.time() - _last_used(folder) < 2 * _DAY
        ):
            return False
        with open(path, "ab") as handle:
            if not _lock(handle, True) or not os.path.samestat(
                os.fstat(handle.fileno()), os.stat(path)
            ):
                return False
            if os.name == "nt":
                handle.close()
            # Renamed first: a load that starts now finds no copy instead of half of one.
            going = tempfile.mkdtemp(
                prefix = os.path.basename(folder) + PARTIAL, dir = os.path.dirname(folder)
            )
            try:
                os.rename(folder, os.path.join(going, "copy"))
            except OSError:
                os.rmdir(going)
                return False
        shutil.rmtree(going, ignore_errors = True)
    except OSError:
        return False
    return True


def _is_partial(name):
    return re.search(r"\.partial-[^.-]*$", name) is not None  # a model may be named so too


def _folders(root):
    for parent in (root, os.path.join(root, TEXT_ONLY)):
        try:
            entries = list(os.scandir(parent))
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks = False) and not (
                parent == root and entry.name == TEXT_ONLY
            ):
                yield entry


def remove_stale_partials(root):
    left = 0
    for entry in _folders(root):
        if not _is_partial(entry.name):
            continue
        try:
            newest = max(
                [os.stat(entry.path).st_mtime]
                + [
                    os.lstat(os.path.join(parent, name)).st_mtime
                    for parent, _, names in os.walk(entry.path)
                    for name in names
                ]
            )
        except OSError:
            continue
        if time.time() - newest > _DAY:
            shutil.rmtree(entry.path, ignore_errors = True)
        left += os.path.isdir(entry.path)
    return left


def _source(folder):
    try:
        with open(os.path.join(folder, SOURCE_FILE), encoding = "utf-8") as f:
            record = json.load(f)
        return record["model_name"], record.get("revision")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def remove_replaced(folder, prefix):
    """`prefix`: the names of the model's copies up to the digest of the weights."""
    if os.environ.get("UNSLOTH_FP8_KEEP_OLD_COPIES", "0") == "1":
        return []
    parent, source, gone = os.path.dirname(folder), _source(folder), []
    root = os.path.dirname(parent) if os.path.basename(parent) == TEXT_ONLY else parent
    remove_stale_partials(root)
    if source is None:
        return gone
    for entry in _folders(root):
        if (
            os.path.dirname(entry.path) == parent
            and entry.name != os.path.basename(folder)
            and not _is_partial(entry.name)
            and entry.name.startswith(prefix)
            and _source(entry.path) == source
            and remove(entry.path)
        ):
            gone.append(entry.path)
    return gone


def clear(root):
    left = [
        entry.name
        for entry in _folders(root)
        if not _is_partial(entry.name) and not remove(entry.path, even_unmarked = True)
    ]
    return left + ["an unfinished conversion"] * bool(remove_stale_partials(root))
