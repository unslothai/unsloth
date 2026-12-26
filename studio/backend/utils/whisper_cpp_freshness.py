# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import structlog

from utils.prebuilt import freshness_flow as _flow
from utils.prebuilt.whisper_layout import lookup_marker

logger = structlog.get_logger(__name__)

STALENESS_THRESHOLD_DAYS = 3

_INSTALL_MARKER_NAME = "UNSLOTH_WHISPER_PREBUILT_INFO.json"

_marker_cache: dict[str, Optional[dict]] = {}
_release_memo: dict[str, tuple[float, Optional[str]]] = {}
_release_failed_at: dict[str, tuple[float, float]] = {}
PIN_VARS = ("UNSLOTH_WHISPER_RELEASE_TAG", "WHISPER_SERVER_PATH")
_OWNER = "whisper.cpp"
_assets_memo: dict[str, tuple[float, dict[str, int]]] = {}


def _cache_dir() -> Path:
    """Lazy import so tests can stub storage_roots."""
    try:
        from utils.paths.storage_roots import cache_root
        return cache_root() / "whisper_cpp_freshness"
    except Exception:
        return Path.home() / ".unsloth" / "studio" / "cache" / "whisper_cpp_freshness"


def read_install_marker(binary_path: Optional[str]) -> Optional[dict]:
    if not binary_path:
        return None
    cached = _marker_cache.get(binary_path)
    if cached is not None or binary_path in _marker_cache:
        return cached
    marker = lookup_marker(binary_path).marker
    _marker_cache[binary_path] = marker
    return marker


def _save_disk_cache(repo: str, latest_tag: Optional[str]) -> None:
    _flow.save_disk_cache(
        repo, latest_tag, _cache_dir(), log_message = "whisper freshness cache write failed"
    )


def _fetch_latest_release_tag(repo: str, timeout: float = 5.0) -> Optional[str]:
    """Newest by publish time, not GitHub's /releases/latest pointer (see freshness_flow)."""
    return _flow.fetch_latest_release_tag(
        repo, timeout, log_message = "whisper freshness fetch failed", owner = _OWNER
    )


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
        repo, timeout, log_message = "whisper freshness asset fetch failed", owner = _OWNER
    )


def latest_release_assets(repo: str, *, force_refresh: bool = False) -> Optional[dict[str, int]]:
    return _flow.latest_release_assets(
        repo,
        force_refresh = force_refresh,
        memo = _assets_memo,
        fetch = lambda r: _fetch_latest_release_assets(r),
    )


def _asset_platform_suffix(asset: str, installed_tag: Optional[str]) -> Optional[str]:
    if isinstance(installed_tag, str) and installed_tag:
        tag = installed_tag if installed_tag.startswith("v") else f"v{installed_tag}"
        prefix = f"whisper-{tag}-"
        if asset.startswith(prefix):
            return asset[len(prefix) :]
    m = re.search(r"-((?:linux|macos|windows)-.*)$", asset)
    return m.group(1) if m else None


def update_download_size_bytes(
    marker: Optional[dict],
    latest_tag: Optional[str],
    repo: Optional[str],
    *,
    force_refresh: bool = False,
) -> Optional[int]:
    """Only the publish repo is consulted, because the fork builds every slice itself."""
    if not marker or not latest_tag or not repo:
        return None
    installed_asset = marker.get("asset")
    if not isinstance(installed_asset, str) or not installed_asset:
        return None
    suffix = _asset_platform_suffix(installed_asset, marker.get("release_tag"))
    if not suffix:
        return None
    assets = latest_release_assets(repo, force_refresh = force_refresh)
    if not assets:
        return None
    latest_v = latest_tag if latest_tag.startswith("v") else f"v{latest_tag}"
    want = f"whisper-{latest_v}-{suffix}"
    if want in assets:
        return assets[want]
    for name, size in assets.items():
        if name.endswith(suffix):
            return size
    return None


def parse_release_version(tag: object) -> Optional[tuple]:
    """Key is (upstream_major, upstream_minor, upstream_patch, unsloth_serial); None if unparseable."""
    if not isinstance(tag, str):
        return None
    s = tag.strip()
    if not s:
        return None
    if s[0] in ("v", "V"):
        s = s[1:]
    serial = 0
    m = re.search(r"-unsloth\.(\d+)$", s)
    if m:
        serial = int(m.group(1))
        s = s[: m.start()]
    parts = s.split(".")
    nums: list[int] = []
    for part in parts:
        if not part.isdigit():
            return None
        nums.append(int(part))
    if not nums:
        return None
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2], serial)


def is_behind(installed: Optional[str], latest: Optional[str]) -> bool:
    """A lower version is never behind (downgrade guard); differing unparseable tags are."""
    if not installed or not latest:
        return False
    installed, latest = installed.strip(), latest.strip()
    if installed == latest:
        return False
    installed_key, latest_key = parse_release_version(installed), parse_release_version(latest)
    if installed_key is not None and latest_key is not None:
        return latest_key > installed_key
    return True


def check_prebuilt_freshness(
    binary_path: Optional[str],
    *,
    threshold_days: int = STALENESS_THRESHOLD_DAYS,
    now: Optional[datetime] = None,
) -> dict:
    return _flow.check_freshness(
        binary_path,
        threshold_days = threshold_days,
        now = now,
        read_marker = lambda p: read_install_marker(p),
        latest_release = lambda repo, since: latest_published_release(repo, not_before = since),
        behind = lambda installed, latest: is_behind(installed, latest),
        display_tag = lambda marker: marker.get("release_tag"),
        compare_tag = lambda marker: marker.get("release_tag"),
        pin_vars = PIN_VARS,
    )


def sizes_known(repo: str) -> bool:
    return repo in _assets_memo


def reset_caches(*, drop_disk: bool = False) -> None:
    """drop_disk also deletes the disk cache, else an offline post-install refresh can replay it."""
    _flow.reset_caches(
        (_marker_cache, _release_memo, _release_failed_at, _assets_memo),
        drop_disk = drop_disk,
        cache_dir = lambda: _cache_dir(),
        owner = _OWNER,
    )
