# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Optional


_SAME_POOL_SLACK = 1 << 30
_TTL_S = 30.0
_FIRST_WAIT_S = 0.5


def _readonly_linux_root(root: str) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        return bool(os.statvfs(root).f_flag & os.ST_RDONLY)
    except OSError:
        return False


def _writable_volume(root: str) -> str:
    for candidate in (os.path.expanduser("~"), "/var/home", "/var"):
        if not os.path.isdir(candidate):
            continue
        try:
            cand_st = os.statvfs(candidate)
        except OSError:
            continue
        if not (cand_st.f_flag & os.ST_RDONLY) and cand_st.f_blocks > 0:
            return candidate
    return root


def system_disk_path() -> str:
    root = os.path.abspath(os.sep)
    return _writable_volume(root) if _readonly_linux_root(root) else root


def system_disk_usage():
    import psutil

    root = os.path.abspath(os.sep)
    if not _readonly_linux_root(root):
        return psutil.disk_usage(root)
    return _cached_usage(None, lambda: psutil.disk_usage(_writable_volume(root)))


def _hub_cache() -> Optional[Path]:
    try:
        from utils.hf_cache_settings import get_hf_cache_paths
        return get_hf_cache_paths().hub_cache
    except Exception:  # noqa: BLE001 - a settings read must not fail the system poll
        return None


def _device(path: Path) -> int:
    return os.stat(path).st_dev


def _locate(path: Path) -> tuple[Path, int]:
    for candidate in (path, *path.parents):
        try:
            return candidate, _device(candidate)
        except NotADirectoryError:
            continue
        except FileNotFoundError:
            # Windows raises this for untraversable parents too.
            from utils.hf_cache_settings import _absence_is_real
            if not _absence_is_real(candidate):
                raise
    raise FileNotFoundError(path)


def models_disk_usage(cache: Optional[Path] = None) -> Optional[dict]:
    cache = _hub_cache() if cache is None else cache
    if cache is None:
        return None
    try:
        target, device = _locate(Path(os.path.realpath(cache)))
        root = Path(system_disk_path())
        if device == _device(root):
            return None
        usage = shutil.disk_usage(target)
        system = shutil.disk_usage(root)
    except (OSError, ValueError):
        return None
    # APFS/btrfs volumes can differ in st_dev yet share /'s pool.
    if usage.total == system.total and abs(usage.free - system.free) < _SAME_POOL_SLACK:
        return None
    seen = usage.used + usage.free
    return {
        "total_gb": round(usage.total / 1e9, 2),
        "free_gb": round(usage.free / 1e9, 2),
        "percent_used": round(usage.used / seen * 100, 1) if seen else 0,
    }


_lock = threading.Lock()
_readings: dict = {}
_probes: dict = {}


def _cache_key() -> str:
    try:
        from utils.hf_cache_settings import configured_cache_key
        return configured_cache_key()
    except Exception:  # noqa: BLE001 - a settings read must not fail the system poll
        return "default"


def _probe(key, read) -> None:
    try:
        reading = read()
        with _lock:
            _readings[key] = (time.monotonic(), reading)
    except (OSError, ValueError):
        pass
    finally:
        with _lock:
            _probes.pop(key, None)


def expire_models_disk_reading() -> None:
    with _lock:
        for key, (_at, reading) in list(_readings.items()):
            _readings[key] = (None, reading)


def cached_models_disk_usage() -> Optional[dict]:
    return _cached_usage(_cache_key(), models_disk_usage)


def _cached_usage(key, read):
    """Probe off-thread: NFS/SMB statvfs can hang."""
    with _lock:
        at, reading = _readings.get(key, (None, None))
        if key in _probes or (at is not None and time.monotonic() - at < _TTL_S):
            return reading
        probe = threading.Thread(target = _probe, args = (key, read), daemon = True)
        _probes[key] = probe
    probe.start()
    probe.join(_FIRST_WAIT_S)
    with _lock:
        return _readings.get(key, (None, None))[1]
