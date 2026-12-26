# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from core.backup import BackupError
from utils.account_context import OWNER, run_as
from utils.paths.path_utils import is_network_or_device_path, is_path_within
from utils.paths import relocations
from utils.paths.storage_roots import studio_root

SETTING_KEY = "backup"
INTERVAL_HOURS = (24, 72, 168)
MIN_KEEP, MAX_KEEP = 1, 50
RETRY_SECONDS = 3600

_DEFAULTS = {
    "enabled": False,
    "interval_hours": 24,
    "keep": 7,
    "folder": None,
    "folder_mount": None,
    "include_media": False,
    "install_id": None,
    "last_backup_at": None,
    "last_automatic_at": None,
    "last_attempt_at": None,
    "last_error": None,
}


def default_folder() -> Path:
    return studio_root() / "backups"


def load() -> dict:
    from storage.studio_db import get_app_setting

    stored = run_as(OWNER, get_app_setting, SETTING_KEY, None)
    stored = stored if isinstance(stored, dict) else {}
    return {key: stored.get(key, fallback) for key, fallback in _DEFAULTS.items()}


def update(**changes) -> dict:
    from storage.studio_db import compare_and_set_app_setting, get_app_setting
    while True:
        previous = run_as(OWNER, get_app_setting, SETTING_KEY, None)
        stored = previous if isinstance(previous, dict) else {}
        merged = {**_DEFAULTS, **stored, **changes}
        if run_as(OWNER, compare_and_set_app_setting, SETTING_KEY, previous, merged):
            return merged


def install_id() -> str:
    found = load()["install_id"]
    if isinstance(found, str) and found:
        return found
    return update(install_id = uuid.uuid4().hex)["install_id"]


def folder_in_use(settings: dict) -> Path:
    """Creates only the default: remaking a chosen folder would write under an unplugged drive."""
    if not settings["folder"]:
        folder = default_folder()
        folder.mkdir(mode = 0o700, parents = True, exist_ok = True)
        return folder
    folder, mount = Path(settings["folder"]), settings["folder_mount"]
    if not folder.is_dir() or (mount and not os.path.ismount(mount)):
        raise BackupError(
            f"The backup folder {folder} is not available. Reconnect its drive or choose another "
            "folder."
        )
    _check_location(folder)
    return folder


def _check_location(folder: Path) -> None:
    for key in relocations.MOVABLE:
        for path in (relocations.chosen(key), relocations.moving_from(key)):
            if path is not None and is_path_within(folder, path, allow_root = True):
                raise BackupError("Choose a backup folder outside the Library and media folders.")


def _checked_folder(value: str) -> Path:
    text = value.strip()
    if is_network_or_device_path(text):
        raise BackupError("Choose a folder on this computer, not a network address.")
    try:
        folder = Path(text).expanduser()
        if not text or not folder.is_absolute():
            raise BackupError("Enter the full path of a folder.")
        folder = folder.resolve(strict = True)
    except (OSError, RuntimeError, ValueError):
        raise BackupError("That folder does not exist.") from None
    if not folder.is_dir():
        raise BackupError("That path is a file, not a folder.")
    if is_network_or_device_path(folder):
        raise BackupError("Choose a folder on this computer, not a network address.")
    if is_path_within(folder, studio_root(), allow_root = True):
        raise BackupError("Choose a folder outside the ones Unsloth keeps its own files in.")
    _check_location(folder)
    probe = folder / f".unsloth-write-test-{uuid.uuid4().hex}"
    try:
        probe.touch()
        probe.unlink()
    except OSError:
        raise BackupError("Unsloth cannot write to that folder.") from None
    return folder


def save(changes: dict) -> dict:
    if changes.get("interval_hours", INTERVAL_HOURS[0]) not in INTERVAL_HOURS:
        raise BackupError("Choose every day, every 3 days or every week.")
    if not MIN_KEEP <= changes.get("keep", MIN_KEEP) <= MAX_KEEP:
        raise BackupError(f"Keep between {MIN_KEEP} and {MAX_KEEP} backups.")
    if "folder" in changes:
        chosen = changes["folder"]
        folder = None
        if chosen is not None and Path(chosen.strip()) != default_folder():
            folder = _checked_folder(chosen)
        changes = {
            **changes,
            "folder": str(folder) if folder else None,
            "folder_mount": relocations.mount_point(folder) if folder else None,
        }
    return update(**changes)


def next_backup_at(settings: dict, now: Optional[float] = None) -> Optional[float]:
    if not settings["enabled"]:
        return None
    now = time.time() if now is None else now
    last, tried = settings["last_automatic_at"], settings["last_attempt_at"]
    # A time in the future is from a clock that was wrong, and would hold backups off until then.
    due = now if last is None or last > now else last + settings["interval_hours"] * 3600
    if tried is not None and tried <= now and (last is None or tried > last):
        due = max(due, tried + RETRY_SECONDS)
    return due


def is_due(settings: dict, now: Optional[float] = None) -> bool:
    now = time.time() if now is None else now
    due = next_backup_at(settings, now)
    return due is not None and due <= now


def iso(moment: Optional[float]) -> Optional[str]:
    if moment is None:
        return None
    return datetime.fromtimestamp(moment, timezone.utc).isoformat(timespec = "seconds")


def public(settings: dict) -> dict:
    return {
        "enabled": settings["enabled"],
        "interval_hours": settings["interval_hours"],
        "keep": settings["keep"],
        "folder": settings["folder"] or str(default_folder()),
        "default_folder": str(default_folder()),
        "include_media": settings["include_media"],
        "last_backup_at": iso(settings["last_backup_at"]),
        "last_error": settings["last_error"],
        "next_backup_at": iso(next_backup_at(settings)),
    }
