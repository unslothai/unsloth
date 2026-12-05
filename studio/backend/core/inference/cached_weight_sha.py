# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Checks a cached .pt or .bin against the Hub LFS sha256; unanswerable cases (offline, no LFS
record, error) stay unverified so safetensors load first; never raises."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

ENV_DISABLE = "UNSLOTH_REUSE_CACHED_PICKLE_WEIGHTS"
_CHUNK = 8 * 1024 * 1024
ENV_READ_AHEAD = "UNSLOTH_WEIGHT_SHA256_READ_AHEAD"
_READ_AHEAD_CHUNKS = 4
# Below this the thread's 4 x 8 MiB buffers cost more than the overlap saves (1 MiB: 0.66 vs 9.7 ms)
_READ_AHEAD_MIN_BYTES = 64 * 1024 * 1024
# Hub misses retry after _MISS_TTL_S, branch answers after _MUTABLE_TTL_S; commit-id answers never expire.
_MISS_TTL_S = 60.0
_MUTABLE_TTL_S = 300.0
_FILE_NAME = "weight_sha256.json"
_MAX_ENTRIES = 512

_lock = threading.Lock()
_hub: dict = {}
_local: dict = {}
_persisted: Optional[dict] = None


def reuse_enabled() -> bool:
    return (os.environ.get(ENV_DISABLE) or "").strip().lower() not in ("0", "false", "no", "off")


def _offline() -> bool:
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001 - no hub library: nothing to compare against
        return True


def hub_sha256s(
    repo_id: Optional[str],
    filenames: Iterable[str],
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> dict:
    """``{filename: sha256}`` for the LFS files of ``repo_id`` among ``filenames``, one Hub call for the uncached
    ones. A file the Hub stores without an LFS record, or any failure, is simply absent from the answer."""
    names = [str(n) for n in dict.fromkeys(filenames) if n]
    if not repo_id or not names or _offline():
        return {}
    now = time.monotonic()
    pinned = (
        bool(revision)
        and len(str(revision)) == 40
        and all(c in "0123456789abcdef" for c in str(revision))
    )
    out: dict = {}
    wanted: list = []
    with _lock:
        for name in names:
            hit = _hub.get((repo_id, revision, name))
            if (
                hit is None
                or (hit[0] is None and now - hit[1] > _MISS_TTL_S)
                or (not pinned and now - hit[1] > _MUTABLE_TTL_S)
            ):
                wanted.append(name)
            elif hit[0]:
                out[name] = hit[0]
    if not wanted:
        return out
    answered: dict = {}
    try:
        from huggingface_hub import HfApi
        for entry in HfApi().get_paths_info(
            repo_id, wanted, revision = revision, token = token or None
        ):
            lfs = getattr(entry, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            path = getattr(entry, "path", None)
            if path and isinstance(sha, str) and len(sha) == 64:
                answered[path] = sha.lower()
    except Exception:  # noqa: BLE001 - offline, gated, rate limited: unverified, retried later
        with _lock:
            for name in wanted:
                _hub[(repo_id, revision, name)] = (None, now)
        return out
    with _lock:
        for name in wanted:
            sha = answered.get(name)
            # A listed non-LFS file is answered for good (""), a missing one retried after the TTL.
            _hub[(repo_id, revision, name)] = (sha or None, now)
            if sha:
                out[name] = sha
    return out


def _store_path() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import cache_root
        return cache_root() / _FILE_NAME
    except Exception:  # noqa: BLE001 - outside the Studio backend: memory only
        return None


def _load_persisted() -> dict:
    global _persisted
    if _persisted is None:
        _persisted = {}
        path = _store_path()
        try:
            if path is not None and path.is_file():
                data = json.loads(path.read_text(encoding = "utf-8"))
                if isinstance(data, dict):
                    # [size, mtime_ns, sha] or [size, mtime_ns, sha, inode, device]
                    _persisted = {
                        k: v for k, v in data.items() if isinstance(v, list) and len(v) in (3, 5)
                    }
        except Exception:  # noqa: BLE001 - a bad record file is an empty one
            _persisted = {}
    return _persisted


def _save_persisted(data: dict) -> None:
    path = _store_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        keep = dict(list(data.items())[-_MAX_ENTRIES:])
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(keep), encoding = "utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - the digest is still remembered in memory
        pass


def read_ahead_enabled() -> bool:
    return (os.environ.get(ENV_READ_AHEAD) or "").strip().lower() not in ("0", "false", "no", "off")


def _digest_serial(real: str) -> Optional[str]:
    digest = hashlib.sha256()
    try:
        with open(real, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _digest_file(real: str) -> Optional[str]:
    """sha256 of ``real``; reads overlap hashing on a thread because both release the GIL."""
    try:
        small = os.path.getsize(real) < _READ_AHEAD_MIN_BYTES
    except OSError:
        return None
    if small or not read_ahead_enabled():
        return _digest_serial(real)
    import queue

    try:
        handle = open(real, "rb", buffering = 0)
    except OSError:
        return None
    try:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        free: queue.Queue = queue.Queue()
        full: queue.Queue = queue.Queue()
        for _ in range(_READ_AHEAD_CHUNKS):
            free.put(bytearray(_CHUNK))
        stop = threading.Event()

        def _reader() -> None:
            try:
                while not stop.is_set():
                    buf = free.get()
                    if buf is None:
                        return
                    view = memoryview(buf)
                    got = 0
                    while got < _CHUNK:
                        n = handle.readinto(view[got:])
                        if not n:
                            break
                        got += n
                    full.put((buf, got))
                    if got < _CHUNK:
                        full.put(None)
                        return
            except BaseException as exc:  # noqa: BLE001 - handed to the hashing thread
                full.put(exc)

        worker = threading.Thread(target = _reader, name = "weight-sha256-read", daemon = True)
        try:
            worker.start()
        except RuntimeError:
            return _digest_serial(real)
        digest = hashlib.sha256()
        try:
            while True:
                item = full.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    return None
                buf, got = item
                if got:
                    digest.update(memoryview(buf)[:got])
                free.put(buf)
        finally:
            stop.set()
            free.put(None)
            worker.join()
        return digest.hexdigest()
    except OSError:
        return None
    finally:
        handle.close()


def _identity(real: str) -> tuple:
    """(size, mtime_ns, inode, device); on Windows os.stat fills inode / device from the file index and volume."""
    st = os.stat(real)
    return int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev)


def _record(real: str, ident: tuple, sha: str) -> None:
    with _lock:
        _local[(real, ident[0], ident[1])] = sha
        data = _load_persisted()
        data.pop(real, None)
        data[real] = [ident[0], ident[1], sha, ident[2], ident[3]]
        _save_persisted(data)


def file_sha256(path: str) -> Optional[str]:
    """The sha256 of ``path``'s bytes (symlinks followed), from the record when the size and mtime still match."""
    try:
        real = os.path.realpath(path)
        ident = _identity(real)
    except OSError:
        return None
    key = (real, ident[0], ident[1])
    with _lock:
        hit = _local.get(key)
        if hit is not None:
            return hit
        rec = _load_persisted().get(real)
        try:
            if rec and int(rec[0]) == key[1] and int(rec[1]) == key[2]:
                _local[key] = str(rec[2])
                return str(rec[2])
        except (TypeError, ValueError):
            pass
    sha = _digest_file(real)
    if sha is None:
        return None
    _record(real, ident, sha)
    return sha


def file_matches_sha256(path: str, expected: str) -> bool:
    """True only when ``path``'s bytes hash to ``expected``. A record answers only when its size, mtime_ns,
    inode and device all still match and its digest is ``expected``; anything else (no, corrupt or other
    record, a file that changed while hashing) hashes again. Never raises."""
    expected = str(expected or "").lower()
    if len(expected) != 64:
        return False
    try:
        real = os.path.realpath(path)
        ident = _identity(real)
    except OSError:
        return False
    with _lock:
        rec = _load_persisted().get(real)
        try:
            if (
                rec is not None
                and len(rec) == 5
                and str(rec[2]) == expected
                and (int(rec[0]), int(rec[1]), int(rec[3]), int(rec[4])) == ident
            ):
                return True
        except (TypeError, ValueError):
            pass
    sha = _digest_file(real)
    try:
        if sha is None or _identity(real) != ident:
            return False
    except OSError:
        return False
    _record(real, ident, sha)
    return sha == expected


def cached_copy_matches_hub(
    repo_id: Optional[str],
    filename: Optional[str],
    path: Optional[str],
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    expected: Optional[str] = None,
) -> bool:
    """True only when the Hub records an sha256 for ``repo_id/filename`` and ``path`` hashes to it."""
    if not reuse_enabled() or not repo_id or not filename or not path:
        return False
    try:
        sha = expected or hub_sha256s(repo_id, [filename], revision = revision, token = token).get(
            filename
        )
        if not sha:
            return False
        # Hash the bytes, not the blob name: Xet/etag blob names are not the file's sha256.
        return file_sha256(path) == sha
    except Exception:  # noqa: BLE001 - unverified
        return False
