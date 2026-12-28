# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import unquote

from core.backup import BackupError
from loggers import get_logger
from utils.account_context import OWNER, AccountContext, run_as

logger = get_logger(__name__)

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
# Only what Library lists of it. A restore adds files here and never swaps the folder.
CHAT_FILES = "sandbox"
DATABASES = ("studio.db", "rag/rag.db", "file_history/index.sqlite")
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")
_SIDECARS = {db + suffix for db in DATABASES for suffix in SQLITE_SIDECARS}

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
    executable: bool = False


def is_executable(inner: str, mode: int) -> bool:
    return (
        bool(mode & stat.S_IXUSR)
        and inner.startswith(("skills/", f"{CHAT_FILES}/"))
        and not inner.endswith("/SKILL.md")
    )


def item_names(include_media: bool) -> tuple[str, ...]:
    return FILES + FOLDERS + (MEDIA_FOLDERS if include_media else ())


def account_prefix(account_id: Optional[str]) -> str:
    return f"{ACCOUNTS}/{account_id}/" if account_id else ""


def account_context(account_id: Optional[str]) -> AccountContext:
    return AccountContext(account_id, account_id) if account_id else OWNER


def is_account_id(value: object) -> bool:
    return isinstance(value, str) and _ACCOUNT_ID.fullmatch(value) is not None and value != "owner"


def is_plain_name(name: str, *, elsewhere: bool = False) -> bool:
    if not name or "\\" in name or "\x00" in name:
        return False
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if not elsewhere and os.name == "nt" and any(_WINDOWS_RESERVED.search(p) for p in parts):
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


def is_chat_file(name: str) -> bool:
    return split_account(name)[1].startswith(f"{CHAT_FILES}/")


def is_allowed(name: str, include_media: bool) -> bool:
    # A chat's file with a name only another system takes is left out, not the whole backup.
    if not is_plain_name(name, elsewhere = is_chat_file(name)):
        return False
    account_id, inner = split_account(name)
    if account_id is not None and not is_account_id(account_id):
        return False
    if inner in _SIDECARS:
        return False
    if inner in FILES:
        return True
    folders = (*FOLDERS, CHAT_FILES, *(MEDIA_FOLDERS if include_media else ()))
    return any(inner.startswith(f"{folder}/") for folder in folders)


def managed_account_ids() -> list[str]:
    from auth import storage
    return [a["account_id"] for a in storage.list_accounts() if is_account_id(a["account_id"])]


def owner_folders(include_media: bool) -> dict[str, Path]:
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
            if inner in _SIDECARS:
                continue
            if not is_plain_name(child):
                logger.warning("backup.file_skipped", name = repr(child))
                continue
            yield Source(
                child,
                Path(entry.path),
                info.st_size,
                info.st_mtime_ns,
                inner in DATABASES,
                is_executable(inner, info.st_mode),
            )


def _is_junction(entry: os.DirEntry) -> bool:
    check = getattr(entry, "is_junction", None)
    return bool(check and check())


def _chat_files(prefix: str, include_media: bool) -> Iterator[Source]:
    from core import library
    from core.inference.tools import managed_workdir

    # The script of a tool at work.
    left_out = ["studio_exec_????????.py"]
    if not include_media:
        left_out += [library.chat_copy_name(kind, "?" * 8) for kind in ("image", "video")]
    for item in library._sandbox_items():
        _, chat, relative = item["id"].split(":", 2)
        # An item without a chat is a project's.
        if item["threadId"] is None or any(fnmatchcase(relative, name) for name in left_out):
            continue
        inner = f"{CHAT_FILES}/{chat}/{relative}"
        path = Path(os.path.realpath(managed_workdir(unquote(chat))), relative)
        try:
            info = path.lstat()
        except OSError:
            continue
        if is_plain_name(inner):
            yield Source(
                prefix + inner,
                path,
                info.st_size,
                info.st_mtime_ns,
                executable = is_executable(inner, info.st_mode),
            )


def chat_files(root: Path, account_ids: list[str], include_media: bool) -> Iterator[Source]:
    for account_id in (None, *account_ids):
        prefix = account_prefix(account_id)
        if (root / prefix / "studio.db").is_file():
            found = _chat_files(prefix, include_media)
            yield from run_as(account_context(account_id), list, found)


def sources(root: Path, account_ids: list[str], include_media: bool) -> Iterator[Source]:
    from utils.paths.path_utils import is_path_within

    moved = owner_folders(include_media)
    names = item_names(include_media)
    for account_id in (None, *account_ids):
        prefix = account_prefix(account_id)
        workspace = root / prefix
        for name in names:
            path = workspace / name
            if account_id is None:
                path = moved.get(name, path)
            elif not is_path_within(path, workspace):
                continue
            if name not in FILES:
                yield from _walk(path, prefix + name)
                continue
            try:
                info = os.stat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                yield Source(prefix + name, path, info.st_size, info.st_mtime_ns, name in DATABASES)
