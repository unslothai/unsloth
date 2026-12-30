# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import structlog

from utils.prebuilt import freshness_flow as _flow
from utils.prebuilt import single_flight

logger = structlog.get_logger(__name__)

STALENESS_THRESHOLD_DAYS = 3

_INSTALL_MARKER_NAME = "UNSLOTH_PREBUILT_INFO.json"

_marker_cache: dict[str, tuple] = {}
_release_memo: dict[str, tuple[float, Optional[str]]] = {}
_release_failed_at: dict[str, tuple[float, float]] = {}
PIN_VARS = ("UNSLOTH_LLAMA_RELEASE_TAG", "UNSLOTH_LLAMA_TAG", "LLAMA_SERVER_PATH")
_OWNER = "llama.cpp"
_assets_memo: dict[str, tuple[float, dict[str, int]]] = {}


def _cache_dir() -> Path:
    """Lazy import so tests can stub storage_roots."""
    try:
        from utils.paths.storage_roots import cache_root
        return cache_root() / "llama_cpp_freshness"
    except Exception:
        return Path.home() / ".unsloth" / "studio" / "cache" / "llama_cpp_freshness"


def read_install_marker(binary_path: Optional[str]) -> Optional[dict]:
    return _flow.read_install_marker(
        binary_path,
        marker_name = _INSTALL_MARKER_NAME,
        cache = _marker_cache,
        log_message = "failed to parse install marker",
    )


def _save_disk_cache(repo: str, latest_tag: Optional[str]) -> None:
    _flow.save_disk_cache(
        repo, latest_tag, _cache_dir(), log_message = "freshness cache write failed"
    )


def _fetch_latest_release_tag(repo: str, timeout: float = 5.0) -> Optional[str]:
    """Picks by publish time, not /releases/latest."""
    gen = single_flight.generation(_assets_memo)
    newest = _flow._newest_published_release_in_pass(
        repo, timeout, log_message = "freshness fetch failed", owner = _OWNER
    )
    if newest is None:
        return None
    if single_flight.generation(_assets_memo) == gen:
        _assets_memo[repo] = (time.time(), _flow.release_asset_sizes(newest))
    return newest["tag_name"]


def latest_published_release(
    repo: str,
    *,
    force_refresh: bool = False,
    not_before: float = 0.0,
) -> Optional[str]:
    return _flow.latest_published_release(
        repo,
        force_refresh = force_refresh,
        not_before = not_before,
        memo = _release_memo,
        failed_at = _release_failed_at,
        cache_dir = lambda: _cache_dir(),
        fetch = lambda r: _fetch_latest_release_tag(r),
        save = lambda r, tag: _save_disk_cache(r, tag),
    )


def _fetch_latest_release_assets(repo: str, timeout: float = 5.0) -> Optional[dict[str, int]]:
    return _flow.fetch_latest_release_assets(
        repo, timeout, log_message = "freshness asset fetch failed", owner = _OWNER
    )


def latest_release_assets(
    repo: str,
    *,
    force_refresh: bool = False,
    max_age: Optional[float] = None,
) -> Optional[dict[str, int]]:
    return _flow.latest_release_assets(
        repo,
        force_refresh = force_refresh,
        memo = _assets_memo,
        fetch = lambda r: _fetch_latest_release_assets(r),
        max_age = max_age,
    )


def update_download_size_bytes(
    marker: Optional[dict],
    latest_tag: Optional[str],
    repo: Optional[str],
    *,
    force_refresh: bool = False,
) -> Optional[int]:
    if not marker or not latest_tag or not repo:
        return None
    installed_asset = marker.get("asset")
    if not isinstance(installed_asset, str):
        return None
    # "windows" must precede "win" in the alternation.
    m = re.search(r"-((?:linux|ubuntu|windows|win|macos|darwin)-.*)$", installed_asset)
    if not m:
        return None
    suffix = m.group(1)
    # Upstream ubuntu/win assets live in the marker's binary_repo.
    repos = [repo]
    binary_repo = marker.get("binary_repo")
    if isinstance(binary_repo, str) and binary_repo and binary_repo != repo:
        repos.append(binary_repo)
    want = f"app-{latest_tag}-{suffix}"
    for r in repos:
        assets = latest_release_assets(r, force_refresh = force_refresh)
        if not assets:
            continue
        if want in assets:
            return assets[want]
        for name, size in assets.items():
            if name.endswith(suffix):
                return size
    return None


def parse_base_build(tag: object) -> Optional[int]:
    if not isinstance(tag, str):
        return None
    m = re.match(r"b(\d+)", tag.strip())
    return int(m.group(1)) if m else None


def is_behind(installed: Optional[str], latest: Optional[str]) -> bool:
    """The base-build guard stops a lagging GitHub answer reading as an update or downgrade."""
    if not installed or not latest:
        return False
    installed, latest = installed.strip(), latest.strip()
    if installed == latest:
        return False
    ib, lb = parse_base_build(installed), parse_base_build(latest)
    if ib is None or lb is None:
        return True
    if lb != ib:
        return lb > ib
    # At the same base, offer a mix but never a bare base over an installed mix.
    return latest != f"b{lb}"


def check_prebuilt_freshness(
    binary_path: Optional[str],
    *,
    threshold_days: int = STALENESS_THRESHOLD_DAYS,
    now: Optional[datetime] = None,
) -> dict:
    """Fails open: behind and stale stay False on missing data."""
    # Compare full release_tag, not the display tag, else a false downgrade shows.
    return _flow.check_freshness(
        binary_path,
        threshold_days = threshold_days,
        now = now,
        read_marker = lambda p: read_install_marker(p),
        latest_release = lambda repo, since: latest_published_release(repo, not_before = since),
        behind = lambda installed, latest: is_behind(installed, latest),
        display_tag = lambda marker: marker.get("tag") or marker.get("release_tag"),
        compare_tag = lambda marker: marker.get("release_tag") or marker.get("tag"),
        pin_vars = PIN_VARS,
    )


def format_stale_warning(info: dict) -> str:
    return _flow.format_stale_warning(info, component = "Unsloth optimized llama.cpp")


def format_withdrawn_warning(info: dict) -> str:
    return _flow.format_withdrawn_warning(info, component = "Unsloth optimized llama.cpp")


def latest_is_confirmed(repo: str) -> bool:
    return repo not in _release_failed_at


def sizes_known(repo: str) -> bool:
    return repo in _assets_memo


def reset_caches(*, drop_disk: bool = False) -> None:
    """drop_disk is needed post-install, else a failed refresh replays the stale disk value."""
    _flow.reset_caches(
        (_marker_cache, _release_memo, _release_failed_at, _assets_memo),
        drop_disk = drop_disk,
        cache_dir = lambda: _cache_dir(),
        owner = _OWNER,
    )
