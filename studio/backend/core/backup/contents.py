# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from core.backup import BackupError
from loggers import get_logger

logger = get_logger(__name__)

# An allowlist, so auth/ or a file added later never gets in by accident.
FILES = ("studio.db", "AGENTS.md", "skill-overrides.json")
FOLDERS = (
    "rag",
    "library",
    "characters",
    "personas",
    "transcripts",
    "file_history",
    "chat-originals",
    "appearance",
    "skills",
    "assets/datasets",
)
MEDIA_FOLDERS = ("images", "videos", "audio")
DATABASES = ("studio.db", "rag/rag.db", "file_history/index.sqlite")
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")

EXCLUDED = {
    "auth": "signs people in, and holds the key saved credentials are encrypted with",
    "mcp-oauth-tokens": "signs in to connected services",
    "security": "approvals given on this computer",
    "outputs": "training outputs, large",
    "exports": "exported models, large",
    "runs": "training logs",
    "loras": "models, can be downloaded again",
    "controlnets": "models, can be downloaded again",
    "embeddings": "models, can be downloaded again",
    "upscale_models": "models, can be downloaded again",
    "cache": "rebuilt when needed",
    "compiled_cache": "rebuilt when needed",
    "search_thumbs": "rebuilt when needed",
    "data-designer": "rebuilt when needed",
    "logs": "not user data",
    "run": "state of the running process",
    "sandbox": "working files of tools, can be any size",
    "orphaned-projects": "describes project folders, which are not in a backup",
    "tool-output-records": "describes sandbox files, which are not in a backup",
    "bin": "installed programs",
    "share": "installed programs",
    "python": "installed programs",
    "unsloth_studio": "installed programs",
    "llama.cpp": "installed programs",
    "audio.cpp": "installed programs",
    "engines": "installed programs",
    "backups": "the backups themselves",
    "project folders": "live outside the studio root and can be any size",
}

ACCOUNTS = "accounts"
_ACCOUNT_ID = re.compile(r"[0-9A-Za-z_-]{1,64}")
_CLUTTER = {".DS_Store", "Thumbs.db", "desktop.ini"}
_WINDOWS_RESERVED = re.compile(
    r'[<>:"|?*\x00-\x1f]|[. ]$|^(con|prn|aux|nul|com\d|lpt\d)(\.|$)', re.IGNORECASE
)


@dataclass(frozen = True)
class Source:
    name: str
    path: Path
    size: int
    mtime_ns: int
    database: bool = False


def item_names(include_media: bool) -> tuple[str, ...]:
    return FILES + FOLDERS + (MEDIA_FOLDERS if include_media else ())


def account_prefix(account_id: Optional[str]) -> str:
    return f"{ACCOUNTS}/{account_id}/" if account_id else ""


def is_account_id(value: object) -> bool:
    return isinstance(value, str) and _ACCOUNT_ID.fullmatch(value) is not None and value != "owner"


def is_plain_name(name: str) -> bool:
    if not name or "\\" in name or "\x00" in name:
        return False
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if os.name == "nt" and any(_WINDOWS_RESERVED.search(part) for part in parts):
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def split_account(name: str) -> tuple[Optional[str], str]:
    if name.startswith(f"{ACCOUNTS}/"):
        _, account_id, rest = (*name.split("/", 2), "")[:3]
        return account_id, rest
    return None, name


def is_allowed(name: str, include_media: bool) -> bool:
    if not is_plain_name(name):
        return False
    account_id, inner = split_account(name)
    if account_id is not None and not is_account_id(account_id):
        return False
    if any(inner == f"{db}{suffix}" for db in DATABASES for suffix in SQLITE_SIDECARS):
        return False
    if inner in FILES:
        return True
    folders = FOLDERS + (MEDIA_FOLDERS if include_media else ())
    return any(inner.startswith(f"{folder}/") for folder in folders)


def managed_account_ids() -> list[str]:
    from auth import storage
    return [a["account_id"] for a in storage.list_accounts() if is_account_id(a["account_id"])]


def owner_folders(include_media: bool) -> dict[str, Path]:
    from utils.account_context import OWNER, run_as
    from utils.paths import relocations
    from utils.paths.storage_roots import studio_root

    kinds = {"library": "uploads"}
    if include_media:
        kinds.update({name: name for name in MEDIA_FOLDERS})

    def _now(kind: str) -> Optional[Path]:
        if relocations.moving_from(kind) is not None:
            raise BackupError("Your files are being moved to another folder. Try again after that.")
        if not relocations.chosen_available(kind):
            raise BackupError(
                f"The folder {relocations.chosen(kind)} is not available. Reconnect its drive "
                "and try again."
            )
        return relocations.chosen(kind)

    return {name: run_as(OWNER, _now, kind) or studio_root() / name for name, kind in kinds.items()}


def _is_clutter(name: str) -> bool:
    if name in _CLUTTER or name.startswith("._"):
        return True
    return name.startswith(".") and name.endswith((".lock", ".tmp", ".part"))


def _walk(folder: Path, name: str) -> Iterator[Source]:
    """Regular files only; a link could point anywhere, so it is not followed."""
    try:
        entries = sorted(os.scandir(folder), key = lambda entry: entry.name)
    except (FileNotFoundError, NotADirectoryError):
        return
    for entry in entries:
        child = f"{name}/{entry.name}"
        try:
            info = entry.stat(follow_symlinks = False)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(info.st_mode):
            if not child.endswith("file_history/objects/tmp") and not _is_junction(entry):
                yield from _walk(Path(entry.path), child)
        elif stat.S_ISREG(info.st_mode) and not _is_clutter(entry.name):
            inner = split_account(child)[1]
            if any(inner == f"{db}{suffix}" for db in DATABASES for suffix in SQLITE_SIDECARS):
                continue
            if not is_plain_name(child):
                logger.warning("backup.file_skipped", name = repr(child))
                continue
            yield Source(
                child, Path(entry.path), info.st_size, info.st_mtime_ns, inner in DATABASES
            )


def _is_junction(entry: os.DirEntry) -> bool:
    check = getattr(entry, "is_junction", None)
    return bool(check and check())


def _inside(path: Path, folder: Path) -> bool:
    from utils.paths.path_utils import is_path_within
    return is_path_within(path, folder)


def collect(root: Path, account_ids: list[str], include_media: bool) -> list[Source]:
    """Databases first: a file added after its database was copied is only an extra."""
    moved = owner_folders(include_media)
    found: list[Source] = []
    for account_id in (None, *account_ids):
        prefix = account_prefix(account_id)
        workspace = root / prefix if prefix else root
        for name in item_names(include_media):
            path = workspace / name
            if account_id is None:
                path = moved.get(name, path)
            elif not _inside(path, workspace):
                continue
            if name not in FILES:
                found.extend(_walk(path, prefix + name))
                continue
            try:
                info = os.stat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                found.append(
                    Source(prefix + name, path, info.st_size, info.st_mtime_ns, name in DATABASES)
                )
    return sorted(found, key = lambda source: not source.database)
