# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""audio.cpp release freshness. Fails open on missing data, so a misleading update is never offered."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import structlog

from utils.prebuilt import freshness_flow as _flow

logger = structlog.get_logger(__name__)

_release_memo: dict[str, tuple[float, Optional[str]]] = {}
# Failures are cached so status polls skip the fetch deadline.
_release_failed_at: dict[str, tuple[float, float]] = {}
_OWNER = "audio.cpp"
_assets_memo: dict[str, tuple[float, dict[str, int]]] = {}
_assets_failed_at: dict[str, float] = {}

_VERSION = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?(?:-\S*)?")
_UNSLOTH_SERIAL = re.compile(r"-unsloth\.(\d+)$")


def _cache_dir() -> Path:
    """Lazy import so tests can stub storage_roots."""
    try:
        from utils.paths.storage_roots import cache_root
        return cache_root() / "audio_cpp_freshness"
    except Exception:
        return Path.home() / ".unsloth" / "studio" / "cache" / "audio_cpp_freshness"


def _save_disk_cache(repo: str, latest_tag: Optional[str]) -> None:
    _flow.save_disk_cache(
        repo, latest_tag, _cache_dir(), log_message = "audio.cpp freshness cache write failed"
    )


def _fetch_latest_release_tag(repo: str, timeout: float = 5.0) -> Optional[str]:
    return _flow.fetch_latest_release_tag(
        repo, timeout, log_message = "audio.cpp freshness fetch failed", owner = _OWNER
    )


def latest_published_release(repo: str, *, force_refresh: bool = False) -> Optional[str]:
    return _flow.latest_published_release(
        repo,
        force_refresh = force_refresh,
        memo = _release_memo,
        failed_at = _release_failed_at,
        cache_dir = lambda: _cache_dir(),
        fetch = lambda r: _fetch_latest_release_tag(r),
        save = lambda r, tag: _save_disk_cache(r, tag),
    )


def cached_latest_release(repo: str) -> Optional[str]:
    """Never touches the network: an async handler reads this."""
    if not repo:
        return None
    cached = _release_memo.get(repo)
    if cached:
        return cached[1]
    disk = _flow.load_disk_cache(repo, _cache_dir())
    return disk[1] if disk else None


def _fetch_latest_release_assets(repo: str, timeout: float = 5.0) -> Optional[dict[str, int]]:
    return _flow.fetch_latest_release_assets(
        repo, timeout, log_message = "audio.cpp freshness asset fetch failed", owner = _OWNER
    )


def latest_release_assets(repo: str, *, force_refresh: bool = False) -> Optional[dict[str, int]]:
    failed = _assets_failed_at.get(repo)
    if (
        not force_refresh
        and failed is not None
        and time.monotonic() - failed < _flow.RELEASE_FAILURE_CACHE_TTL_SECONDS
    ):
        cached = _assets_memo.get(repo)
        return cached[1] if cached else None
    fetched = []

    def _fetch(r: str) -> Optional[dict[str, int]]:
        assets = _fetch_latest_release_assets(r)
        fetched.append(assets)
        return assets

    assets = _flow.latest_release_assets(
        repo, force_refresh = force_refresh, memo = _assets_memo, fetch = _fetch
    )
    if fetched and fetched[-1] is None:
        _assets_failed_at[repo] = time.monotonic()
    elif fetched:
        _assets_failed_at.pop(repo, None)
    return assets


def parse_release_version(tag: object) -> Optional[tuple]:
    """Keep in step with release_version_key in install_audio_cpp_prebuilt.py."""
    if not isinstance(tag, str):
        return None
    s = tag.strip()
    m = _VERSION.fullmatch(s)
    if not m:
        return None
    serial = _UNSLOTH_SERIAL.search(s)
    return (
        int(m.group(1)),
        int(m.group(2)),
        int(m.group(3) or 0),
        int(serial.group(1)) if serial else 0,
    )


def is_behind(installed: Optional[str], latest: Optional[str]) -> bool:
    if not installed or not latest:
        return False
    installed, latest = installed.strip(), latest.strip()
    if installed == latest:
        return False
    installed_key, latest_key = parse_release_version(installed), parse_release_version(latest)
    if installed_key is None or latest_key is None:
        return False
    return latest_key > installed_key


def is_withdrawn(record: dict, installed: Optional[str], latest: Optional[str]) -> bool:
    """Whether the installed release was taken back; the caller checks UNSLOTH_AUDIO_CPP_TAG first."""
    return _flow.is_withdrawn(record, installed, latest)


def latest_is_confirmed(repo: str) -> bool:
    return repo not in _release_failed_at


def sizes_known(repo: str) -> bool:
    return repo in _assets_memo


def reset_caches(*, drop_disk: bool = False) -> None:
    """Use drop_disk after installs, or offline refresh replays the stale cache."""
    _flow.reset_caches(
        (_release_memo, _release_failed_at, _assets_memo, _assets_failed_at),
        drop_disk = drop_disk,
        cache_dir = lambda: _cache_dir(),
        owner = _OWNER,
    )
