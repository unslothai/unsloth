# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""No network at import or from /api/health."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, distribution
from itertools import count
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from utils.docker_data import lost_with_container, volume_is_mounted
from utils.portable import is_portable, portable_build

PACKAGE_NAME = "unsloth"
PYPI_JSON_URL = "https://pypi.org/pypi/unsloth/json"
PYPI_TIMEOUT_SECONDS = 3
PYPI_RESPONSE_MAX_BYTES = 5 * 1024 * 1024
PYPI_SUCCESS_TTL_SECONDS = 12 * 60 * 60
PYPI_FAILURE_TTL_SECONDS = 60 * 60
RELEASE_NOTES_URL = "https://unsloth.ai/docs/new/changelog"
DISABLE_ENV_VAR = "UNSLOTH_DISABLE_UPDATE_CHECK"
FAKE_UPDATE_ENV_VAR = "UNSLOTH_STUDIO_FAKE_UPDATE"

LOCAL_INSTALL_SOURCES = {"editable", "local_path", "vcs", "local_repo"}
DOCKER_IMAGE_FILE = Path("/etc/unsloth-studio-image")
DOCKER_UPDATER = "unsloth-studio-update"


@dataclass(frozen = True)
class LatestVersionResult:
    latest_version: str | None
    checked_at: str
    reason: str | None = None
    error: str | None = None


@dataclass
class _LatestVersionCacheEntry:
    result: LatestVersionResult
    expires_at: float


_cache_condition = threading.Condition()
_latest_version_cache: _LatestVersionCacheEntry | None = None
_latest_version_fetching = False


_INSTALL_SOURCE_METADATA_FILES = (
    "RECORD",
    "direct_url.json",
    "installed-files.txt",
    "SOURCES.txt",
)
_install_source_memo: tuple[tuple[Any, ...], str] | None = None


def reset_install_source_cache() -> None:
    """Clear the in-process install-source memo. Intended for tests."""
    global _install_source_memo
    _install_source_memo = None


def _install_source_memo_key(dist: Any) -> tuple[Any, ...] | None:
    """Dist-info path plus a stat signature of its metadata files, or None when not memoizable."""
    dist_path = getattr(dist, "_path", None)
    if dist_path is None:
        return None
    key: list[Any] = [str(dist_path)]
    for name in _INSTALL_SOURCE_METADATA_FILES:
        try:
            st = os.stat(os.path.join(dist_path, name))
        except FileNotFoundError:
            key.append(None)
            continue
        except OSError:
            return None
        key.append((st.st_mtime_ns, st.st_size, getattr(st, "st_ino", 0)))
    return tuple(key)


def detect_install_source() -> str:
    """Coarse source, no local paths; PEP 610 local/vcs metadata wins; legacy installs are local only outside site-packages/dist-packages and in a Git checkout."""
    if is_portable():
        return "portable"
    if _docker_image():
        return "docker"
    try:
        dist = distribution(PACKAGE_NAME)
    except PackageNotFoundError:
        return "local_repo" if _path_has_git_parent(_repo_root_from_this_file()) else "unknown"

    # Only the file scan below is memoized; direct_url.json is cheap and read every call.
    try:
        direct_url = dist.read_text("direct_url.json")
    except Exception:
        return "unknown"
    if direct_url:
        return _source_from_direct_url(direct_url)
    return _source_from_package_paths(dist)


def _source_from_package_paths(dist: Any) -> str:
    global _install_source_memo
    # Scanning packaged files costs ~0.2 s per request; reuse it until the keyed metadata changes.
    key = _install_source_memo_key(dist)
    memo = _install_source_memo
    if key is not None and memo is not None and memo[0] == key:
        return memo[1]

    memoizable = True
    source = "pypi"
    for package_path in _distribution_package_paths(dist):
        if not _path_is_under_python_package_dir(package_path):
            # Depends on a Git checkout existing on disk, which the memo key does not cover.
            memoizable = False
            if _path_has_git_parent(package_path):
                source = "local_repo"
                break

    # Re-stat so metadata rewritten mid-scan is not pinned to the key taken before it.
    if key is not None and memoizable and _install_source_memo_key(dist) == key:
        _install_source_memo = (key, source)
    return source


def update_checks_disabled() -> bool:
    return os.environ.get(DISABLE_ENV_VAR) == "1"


def get_studio_install_source_status(current_version: str) -> dict[str, Any]:
    """Return install-source metadata without remote update checks."""
    install_source = detect_install_source()
    reason = None
    if install_source in LOCAL_INSTALL_SOURCES:
        reason = "local_source"
    elif install_source == "unknown":
        reason = "unknown_source"

    status = _status_response(
        current_version = current_version,
        latest_version = None,
        install_source = install_source,
        reason = reason,
    )
    if install_source == "docker":
        status["docker_image"] = _docker_image()
        status["docker_updater"] = shutil.which(DOCKER_UPDATER) is not None
        status.update(_docker_ephemeral_data())
    return status


def _project_folders() -> list[Path]:
    from utils.paths.storage_roots import shared_project_workspaces_root
    from utils.account_context import is_owner_context
    from utils.project_workspace_settings import owner_project_workspaces_roots

    roots = [shared_project_workspaces_root()]
    try:
        # The owner's own choice of folder is not for other accounts to see.
        roots.extend(owner_project_workspaces_roots() if is_owner_context() else ())
    except Exception:  # noqa: BLE001
        pass
    return [root for i, root in enumerate(roots) if not any(map(root.is_relative_to, roots[:i]))]


def _docker_ephemeral_data() -> dict[str, Any]:
    from hub.services.models.local_inventory import run_custom_folder_bounded_sync
    from utils.paths import studio_root

    home = studio_root()
    lost = lost_with_container(str(home))

    def outside(folder: Path) -> "str | None":
        if not lost or not folder.is_dir() or folder.resolve().is_relative_to(home.resolve()):
            return None
        return str(folder) if lost_with_container(str(folder)) else None

    return {
        "docker_ephemeral_home": str(home) if lost else None,
        # A container of an image from before these moved into the home still has them outside.
        "docker_ephemeral_projects": list(filter(None, map(outside, _project_folders()))),
        "docker_ephemeral_skills": outside(Path.home() / ".agents" / "skills"),
        "docker_model_volumes": run_custom_folder_bounded_sync(
            "docker-model-volumes", docker_model_volumes
        )
        or [],
    }


def docker_model_volumes() -> list[str]:
    from utils.account_context import is_owner_context
    from utils.hf_cache_settings import get_hf_cache_paths, known_hf_hub_caches
    from utils.paths import studio_root

    home = studio_root().resolve()
    home_lost = lost_with_container(str(home))
    active = get_hf_cache_paths().hub_cache
    hubs = [active]
    if is_owner_context():
        for hub in known_hf_hub_caches():
            try:
                if hub != active and any(hub.glob("models--*")):
                    hubs.append(hub)
            except OSError:
                continue
    lost = [
        hub
        for hub in hubs
        if lost_with_container(str(hub)) and not (home_lost and hub.resolve().is_relative_to(home))
    ]
    names = (f"unsloth-models-{n}" if n > 1 else "unsloth-models" for n in count(1))
    free = (name for name in names if not volume_is_mounted(name))
    return [f"{name}:{hub}" for hub, name in zip(lost, free)]


def _docker_image() -> str | None:
    try:
        return DOCKER_IMAGE_FILE.read_text(encoding = "utf-8").strip() or None
    except (OSError, UnicodeDecodeError):
        return None


def _is_version(value: str) -> bool:
    try:
        Version(value)
    except InvalidVersion:
        return False
    return True


def get_studio_update_status(current_version: str) -> dict[str, Any]:
    """Return public, read-only update status for the web UI."""
    install_source = detect_install_source()
    disabled = update_checks_disabled()

    # Dev-only: fakes a version so the PyPI-only popup can be reviewed from a checkout.
    forced_version = os.environ.get(FAKE_UPDATE_ENV_VAR, "").strip()
    if forced_version and not disabled and _is_version(forced_version):
        return _status_response(
            current_version = current_version,
            latest_version = forced_version,
            install_source = "pypi",
            update_available = True,
            can_show_web_notification = True,
        )

    if disabled:
        return _status_response(
            current_version = current_version,
            latest_version = None,
            install_source = install_source,
            reason = "disabled",
        )

    if install_source == "portable":
        return _portable_update_status()

    if install_source in LOCAL_INSTALL_SOURCES:
        return _status_response(
            current_version = current_version,
            latest_version = None,
            install_source = install_source,
            reason = "local_source",
        )

    if install_source != "pypi":
        return _status_response(
            current_version = current_version,
            latest_version = None,
            install_source = install_source,
            reason = "unknown_source",
        )

    current = _parse_current_version(current_version)
    if current is None:
        return _status_response(
            current_version = current_version,
            latest_version = None,
            install_source = install_source,
            reason = "invalid_current_version" if current_version != "dev" else "dev_build",
        )
    latest_result = get_latest_pypi_version()
    if latest_result.latest_version is None:
        return _status_response(
            current_version = current_version,
            latest_version = None,
            install_source = install_source,
            reason = latest_result.reason or "offline",
            error = latest_result.error,
            checked_at = latest_result.checked_at,
        )

    try:
        latest = Version(latest_result.latest_version)
    except InvalidVersion:
        return _status_response(
            current_version = current_version,
            latest_version = latest_result.latest_version,
            install_source = install_source,
            reason = "invalid_latest_version",
            error = "PyPI returned an invalid version.",
            checked_at = latest_result.checked_at,
        )

    if latest > current:
        return _status_response(
            current_version = current_version,
            latest_version = latest_result.latest_version,
            install_source = install_source,
            update_available = True,
            can_show_web_notification = True,
            checked_at = latest_result.checked_at,
        )

    return _status_response(
        current_version = current_version,
        latest_version = latest_result.latest_version,
        install_source = install_source,
        reason = "current_not_older",
        checked_at = latest_result.checked_at,
    )


def _portable_update_status() -> dict[str, Any]:
    """Compares release tags: a portable build is replaced as a whole, not through PyPI."""
    from utils.portable_update import is_newer, latest_release

    current = portable_build().version
    release, error = latest_release()
    latest = release["version"] if release else None
    newer = bool(latest) and is_newer(latest, current)
    return _status_response(
        current_version = current,
        latest_version = latest,
        install_source = "portable",
        reason = None if newer else "current_not_older" if latest else "offline",
        error = error,
        update_available = newer,
        can_show_web_notification = newer,
        checked_at = _utc_now_iso(),
    )


def get_latest_pypi_version() -> LatestVersionResult:
    """Return the latest PyPI version using a small in-process TTL cache."""
    global _latest_version_cache, _latest_version_fetching

    while True:
        now = time.monotonic()
        with _cache_condition:
            if _latest_version_cache and _latest_version_cache.expires_at > now:
                return _latest_version_cache.result
            if not _latest_version_fetching:
                _latest_version_fetching = True
                break
            _cache_condition.wait(timeout = PYPI_TIMEOUT_SECONDS + 1)

    try:
        result = _fetch_latest_pypi_version()
    except Exception:
        result = LatestVersionResult(
            latest_version = None,
            checked_at = _utc_now_iso(),
            reason = "offline",
            error = "Could not check PyPI update metadata.",
        )

    ttl = PYPI_SUCCESS_TTL_SECONDS if result.latest_version else PYPI_FAILURE_TTL_SECONDS
    with _cache_condition:
        _latest_version_cache = _LatestVersionCacheEntry(
            result = result,
            expires_at = time.monotonic() + ttl,
        )
        _latest_version_fetching = False
        _cache_condition.notify_all()
    return result


def _fetch_latest_pypi_version() -> LatestVersionResult:
    checked_at = _utc_now_iso()
    request = urllib.request.Request(
        PYPI_JSON_URL,
        headers = {"User-Agent": "unsloth-studio-update-check"},
    )

    try:
        with urllib.request.urlopen(request, timeout = PYPI_TIMEOUT_SECONDS) as response:
            body = response.read(PYPI_RESPONSE_MAX_BYTES + 1)
        if len(body) > PYPI_RESPONSE_MAX_BYTES:
            return LatestVersionResult(
                latest_version = None,
                checked_at = checked_at,
                reason = "malformed_response",
                error = "PyPI returned oversized update metadata.",
            )
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError:
        return LatestVersionResult(
            latest_version = None,
            checked_at = checked_at,
            reason = "malformed_response",
            error = "PyPI returned malformed update metadata.",
        )
    except OSError:
        return LatestVersionResult(
            latest_version = None,
            checked_at = checked_at,
            reason = "offline",
            error = "Could not reach PyPI for update metadata.",
        )

    latest = payload.get("info", {}).get("version") if isinstance(payload, dict) else None
    if not isinstance(latest, str) or not latest.strip():
        return LatestVersionResult(
            latest_version = None,
            checked_at = checked_at,
            reason = "malformed_response",
            error = "PyPI update metadata did not include a version.",
        )

    return LatestVersionResult(latest_version = latest.strip(), checked_at = checked_at)


def _status_response(
    *,
    current_version: str,
    latest_version: str | None,
    install_source: str,
    reason: str | None = None,
    error: str | None = None,
    update_available: bool = False,
    can_show_web_notification: bool = False,
    checked_at: str | None = None,
) -> dict[str, Any]:
    return {
        "current_version": current_version,
        "latest_version": latest_version,
        "update_available": update_available,
        "install_source": install_source,
        "can_show_web_notification": can_show_web_notification,
        "release_notes_url": RELEASE_NOTES_URL,
        "checked_at": checked_at or _utc_now_iso(),
        "reason": reason,
        "error": error,
    }


def _source_from_direct_url(direct_url: str) -> str:
    try:
        payload = json.loads(direct_url)
    except json.JSONDecodeError:
        return "unknown"

    if not isinstance(payload, dict):
        return "unknown"

    dir_info = payload.get("dir_info")
    if isinstance(dir_info, dict) and dir_info.get("editable") is True:
        return "editable"

    if isinstance(payload.get("vcs_info"), dict):
        return "vcs"

    url = payload.get("url")
    if isinstance(url, str) and url.startswith("file:"):
        return "local_path"

    return "unknown"


def _distribution_package_paths(dist: Any) -> list[Path]:
    paths: list[Path] = []
    files = getattr(dist, "files", None) or []
    for file in files:
        text = str(file)
        if not text.startswith(("unsloth/", "unsloth_cli/", "studio/")):
            continue
        try:
            paths.append(Path(dist.locate_file(file)).resolve())
        except OSError:
            continue
    return paths


def _path_is_under_python_package_dir(path: Path) -> bool:
    return any(part in {"site-packages", "dist-packages"} for part in path.parts)


def _path_has_git_parent(path: Path) -> bool:
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return True
    return False


def _repo_root_from_this_file() -> Path:
    # update_status.py -> utils -> backend -> studio -> repo root
    try:
        return Path(__file__).resolve().parents[3]
    except IndexError:
        return Path(__file__).resolve().parent


def _parse_current_version(current_version: str) -> Version | None:
    if current_version == "dev":
        return None
    try:
        return Version(current_version)
    except InvalidVersion:
        return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond = 0).isoformat().replace("+00:00", "Z")
