# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import os
import re
import stat
import time
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path
from typing import Callable, Iterator, Optional

from core.backup import BackupError
from loggers import get_logger
from utils.account_context import OWNER, AccountContext, run_as

logger = get_logger(__name__)

PRONUNCIATIONS = "pronunciations.json"
VOICE_DICTIONARY = "audio/voices/" + PRONUNCIATIONS
FILES = ("studio.db", "AGENTS.md", "skill-overrides.json", PRONUNCIATIONS)
AGENT_JOBS = "claw/jobs"
# Kept in the agent's project folder; its next start takes a restored copy from here.
AGENT_MEMORY = "claw/memory"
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
    AGENT_JOBS,
    AGENT_MEMORY,
)
MEDIA_FOLDERS = ("images", "videos", "audio")
# A restore adds files here and never swaps the folder.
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
# The saved search index is tied to its rag.db's inode, so a copy is never used; Studio builds it again.
_SKIPPED_FOLDERS = {"rag/rag_ann", "file_history/objects/tmp"}
_PACKAGES = {"node_modules", "__pycache__"}
_SIGN_IN_FILE = re.compile(
    r"(auth|client_secret.*|cookies?|(application_default_)?credentials?|secrets?|token)\.json"
    r"|(service[-_]account.*|serviceaccount([-_]?key)?)\.json"
    r"|(cookies?|credentials?|secrets?|token)(\.(txt|toml|ya?ml))?"
    r"|id_(rsa|dsa|ecdsa|ed25519)(_sk)?|_?netrc|.*\.(env|p12|pfx|ppk|jks|keystore)",
    re.IGNORECASE,
)


@dataclass(frozen = True)
class Source:
    name: str
    path: Path
    size: int
    mtime_ns: int
    database: bool = False
    executable: bool = False
    fingerprint: Optional[str] = None
    chat_workdir: Optional[tuple[str, str]] = None
    data: Optional[bytes] = None


def is_skill(name: str) -> bool:
    return split_account(name)[1].startswith("skills/")


def is_agent_job(name: str) -> bool:
    return split_account(name)[1].startswith(f"{AGENT_JOBS}/")


def is_agent_memory(name: str) -> bool:
    return split_account(name)[1].startswith(f"{AGENT_MEMORY}/")


def _agent_memory() -> Iterator[Source]:
    """Read here: a command in the sandbox could put a link at the name, or rules that nobody allowed."""
    from core.claw import workspace

    try:
        files = run_as(OWNER, workspace.memory_files)
    except Exception as exc:  # noqa: BLE001 -- an agent that cannot be read costs only its own files
        logger.warning("backup.agent_memory_skipped", error = str(exc))
        return
    for name, text in files.items():
        data = text.encode("utf-8")
        yield Source(f"{AGENT_MEMORY}/{name}", Path(name), len(data), time.time_ns(), data = data)


def may_change(name: str) -> bool:
    """Files that a backup takes as it finds them: a job of the agent can end at any time and write its own.
    Its goal changes only when the owner changes, makes or deletes a job, and must fit the saved database."""
    if is_skill(name) or is_agent_memory(name):
        return True
    return is_agent_job(name) and not name.endswith("/JOB.md")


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


def shared_skills(root: Path) -> Optional[Path]:
    from core.inference.skills import owner_skills_root
    try:
        folder = owner_skills_root()
        return None if folder.resolve() == (root / "skills").resolve() else folder
    except (OSError, RuntimeError):
        return None


def left_out(entry: os.DirEntry) -> bool:
    name = entry.name
    if entry.is_symlink() or name.startswith(".") or name in _PACKAGES:
        return True
    if _WINDOWS_RESERVED.search(name):
        return True
    if not entry.is_file():
        venv, skill = (os.path.join(entry.path, file) for file in ("pyvenv.cfg", "SKILL.md"))
        return os.path.exists(venv) and not os.path.exists(skill)
    suffix = os.path.splitext(name)[1].lower()
    if suffix == ".zip":
        from core.backup.archive import is_generated_name
        return is_generated_name(name)
    if suffix not in (".pem", ".key"):
        return _SIGN_IN_FILE.fullmatch(name) is not None
    # A .pem can hold certificates only, and a Keynote file is a ZIP named .key.
    try:
        with open(entry.path, "rb") as handle:
            if suffix == ".key":
                return handle.read(2) != b"PK"
            return any(b"PRIVATE KEY" in line for line in handle)
    except OSError:
        return True


def _is_clutter(name: str) -> bool:
    if name in _CLUTTER or name.startswith("._"):
        return True
    return name.startswith(".") and name.endswith((".lock", ".tmp", ".part"))


def _walk(
    folder: Path,
    name: str,
    *,
    skill: bool = False,
) -> Iterator[Source]:
    try:
        entries = sorted(os.scandir(folder), key = lambda entry: entry.name)
        if skill:
            # Keep SKILL.md on case-insensitive destinations.
            entries.sort(key = lambda entry: entry.name == "SKILL.md")
            entries = {e.name.casefold(): e for e in entries if not left_out(e)}.values()
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        if not skill:
            raise
        logger.warning("backup.skill_skipped", name = repr(name), error = str(exc))
        return
    for entry in entries:
        child = f"{name}/{entry.name}"
        # Deleted jobs, and files that are being written.
        if entry.name.startswith(".") and is_agent_job(child):
            continue
        try:
            info = entry.stat(follow_symlinks = False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if not skill:
                raise
            logger.warning("backup.skill_skipped", name = repr(child), error = str(exc))
            continue
        if stat.S_ISDIR(info.st_mode):
            if split_account(child)[1] not in _SKIPPED_FOLDERS and not is_junction(entry):
                yield from _walk(Path(entry.path), child, skill = skill)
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


def is_junction(entry: os.DirEntry | Path) -> bool:
    check = getattr(entry, "is_junction", None)
    return bool(check and check())


def chat_file_filter(include_media: bool) -> Callable[[Path, str], bool]:
    from core import library
    from core.backup.archive import is_generated_name
    from core.inference.tools import _snapshot_skips_dir

    @cache
    def installed(root: Path, folder: Path) -> bool:
        return folder != root and (
            folder.name == "site-packages"
            or _snapshot_skips_dir(str(folder.parent), folder.name)
            or installed(root, folder.parent)
        )

    left_out = ["studio_exec_????????.py"]
    if not include_media:
        left_out += [library.chat_copy_name(kind, "?" * 8) for kind in ("image", "video")]

    def include(folder: Path, relative: str) -> bool:
        own = re.sub(r"^workspace-[0-9a-f]{12}/", "", relative)
        return (
            not is_generated_name(os.path.basename(relative))
            and not any(fnmatchcase(own, name) for name in left_out)
            and is_plain_name(relative)
            and not installed(folder, (folder / relative).parent)
        )

    return include


def _chat_files(prefix: str, include_media: bool) -> Iterator[Source]:
    from core import library
    from core.inference import tools

    include = chat_file_filter(include_media)
    folders = {}
    managed = {}
    for item in library._sandbox_items():
        _, chat, relative = item["id"].split(":", 2)
        if item["threadId"] is None:
            continue
        inner = f"{CHAT_FILES}/{chat}/{relative}"
        if not is_plain_name(inner):
            continue
        try:
            if chat not in folders:
                thread = item["threadId"]
                workdir = os.path.realpath(tools.managed_workdir(thread))
                folders[chat] = Path(workdir)
                if tools._contained_in_root(
                    workdir, tools.sandbox_root()
                ) and tools._owned_by_session(workdir, thread):
                    managed[chat] = (thread, workdir)
            path = folders[chat] / relative
            if not include(folders[chat], relative):
                continue
            info = path.lstat()
        except OSError:
            continue
        yield Source(
            prefix + inner,
            path,
            info.st_size,
            info.st_mtime_ns,
            executable = is_executable(inner, info.st_mode),
            fingerprint = library._fingerprint(info),
            chat_workdir = managed.get(chat),
        )


def chat_files(root: Path, account_ids: list[str], include_media: bool) -> Iterator[Source]:
    for account_id in (None, *account_ids):
        prefix = account_prefix(account_id)
        if (root / prefix / "studio.db").is_file():
            found = _chat_files(prefix, include_media)
            yield from run_as(account_context(account_id), list, found)


def voice_dictionary(audio: Optional[Path]) -> Optional[Path]:
    if audio is None:
        return None
    path = audio / "voices" / PRONUNCIATIONS
    if not path.is_file() or any(_is_link(p) for p in (audio, path.parent, path)):
        return None
    return path


def _is_link(path: Path) -> bool:
    return path.is_symlink() or is_junction(path)


def sources(
    root: Path,
    account_ids: list[str],
    include_media: bool,
    *,
    include_skills: bool = True,
) -> Iterator[Source]:
    from utils.paths import relocations
    from utils.paths.path_utils import is_path_within

    moved = owner_folders(include_media)
    if include_skills and (skills := shared_skills(root)) is not None:
        moved["skills"] = skills
    names = item_names(include_media)
    if not include_skills:
        names = tuple(name for name in names if name != "skills")
    for account_id in (None, *account_ids):
        prefix = account_prefix(account_id)
        workspace = root / prefix
        for name in names:
            if name == AGENT_MEMORY:
                if account_id is None:
                    yield from _agent_memory()
                continue
            path = workspace / name
            if name == PRONUNCIATIONS and _is_link(path):
                continue
            if name == PRONUNCIATIONS and not include_media and not path.is_file():
                audio = workspace / "audio"
                if account_id is None and run_as(OWNER, relocations.chosen, "audio"):
                    try:
                        audio = run_as(OWNER, relocations.location_dir, "audio", audio)
                    except relocations.LocationUnavailable:
                        continue
                path = voice_dictionary(audio)
                if path is None:
                    continue
            if account_id is None:
                path = moved.get(name, path)
            elif not is_path_within(path, workspace):
                continue
            if name not in FILES:
                files = _walk(path, prefix + name, skill = name == "skills")
                if name == "audio" and (workspace / PRONUNCIATIONS).is_file():
                    legacy = prefix + VOICE_DICTIONARY
                    files = (source for source in files if source.name != legacy)
                yield from files
                continue
            try:
                info = os.stat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                yield Source(prefix + name, path, info.st_size, info.st_mtime_ns, name in DATABASES)
