# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import time
import uuid
import zipfile
import zlib
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

from core.backup import BackupCancelled, BackupError, contents
from loggers import get_logger
from storage import sqlite_gate

logger = get_logger(__name__)

FORMAT = "unsloth-backup"
FORMAT_VERSION = 1
MANIFEST = "manifest.json"
WORK_FOLDER = ".backup-work"

_NAME = re.compile(r"unsloth-backup-[A-Za-z0-9 ()_-]{1,80}\.zip")
_OWN_NAME = re.compile(r"unsloth-backup-\d{8}-\d{6}\.zip")

_CHUNK = 1024 * 1024
_MAX_MANIFEST_BYTES = 256 * 1024 * 1024
_SPARE_BYTES = 100 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STORED_SUFFIXES = frozenset(
    ".png .jpg .jpeg .webp .gif .mp4 .webm .mov .mp3 .m4a .ogg .opus .flac .zip .gz .zst .7z .xz"
    " .docx .xlsx .pptx .epub .parquet".split()
)
DAMAGED = "This backup is damaged and cannot be used."
_FOREIGN = "This file is not an Unsloth backup."

Progress = Callable[[float], None]


@dataclass(frozen = True)
class Entry:
    name: str
    size: int
    sha256: str
    mtime_ns: int


@dataclass(frozen = True)
class Manifest:
    created_at: str
    app_version: str
    automatic: bool
    includes_media: bool
    install_id: str
    accounts: tuple[str, ...]
    entries: tuple[Entry, ...] = field(repr = False)

    @property
    def total_bytes(self) -> int:
        return sum(entry.size for entry in self.entries)


def is_backup_name(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def is_generated_name(name: str) -> bool:
    return _OWN_NAME.fullmatch(name) is not None


def gigabytes(size: int) -> str:
    return f"{size / 1024**3:.1f} GB" if size >= 1024**3 / 10 else f"{max(1, size // 1024**2)} MB"


def require_free_space(needs: Iterable[tuple[Path, int]]) -> None:
    totals: dict[int, tuple[Path, int]] = {}
    for folder, size in needs:
        device = os.stat(folder).st_dev
        totals[device] = (folder, totals.get(device, (folder, 0))[1] + size)
    for folder, size in totals.values():
        try:
            free = shutil.disk_usage(folder).free
        except OSError:
            continue
        if free < size + _SPARE_BYTES:
            raise BackupError(
                f"Not enough free disk space. This needs about {gigabytes(size + _SPARE_BYTES)}, "
                f"and {gigabytes(free)} is free."
            )


def copy_database(source: Path, target: Path) -> None:
    uri = f"{source.resolve().as_uri()}?mode=rw"
    with closing(sqlite_gate.connect(uri, uri = True, timeout = 30.0)) as live:
        with closing(sqlite_gate.connect(target)) as copy:
            live.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")


def _partial_name(name: str, install_id: str) -> str:
    return f".{name}.{install_id[:12]}.partial"


def sweep_leftovers(root: Path, folder: Path, install_id: str) -> None:
    shutil.rmtree(root / WORK_FOLDER, ignore_errors = True)
    try:
        for path in folder.glob(f".unsloth-backup-*.{install_id[:12]}.partial"):
            path.unlink(missing_ok = True)
    except OSError as exc:
        logger.warning("backup.sweep_failed", error = str(exc))


def _free_name(folder: Path) -> str:
    moment = int(time.time())
    while True:
        name = time.strftime("unsloth-backup-%Y%m%d-%H%M%S.zip", time.localtime(moment))
        if not os.path.lexists(folder / name):
            return name
        moment += 1


def _zip_info(source: contents.Source) -> zipfile.ZipInfo:
    moment = time.localtime(source.mtime_ns / 1e9)[:6]
    info = zipfile.ZipInfo(
        source.name, min(max(moment, (1980, 1, 1, 0, 0, 0)), (2107, 12, 31, 23, 59, 58))
    )
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    stored = "/objects/" in source.name or Path(source.name).suffix.lower() in _STORED_SUFFIXES
    info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    info._compresslevel = None if stored else 1
    return info


def create(
    *,
    root: Path,
    folder: Path,
    account_ids: list[str],
    include_media: bool,
    automatic: bool,
    app_version: str,
    install_id: str,
    progress: Progress = lambda _fraction: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    sources = contents.collect(root, account_ids, include_media)
    total = sum(source.size for source in sources) or 1
    largest_copy = max((s.size for s in sources if s.database), default = 0)
    require_free_space([(folder, total), (root, largest_copy)])

    name = _free_name(folder)
    partial = folder / _partial_name(name, install_id)
    work = root / WORK_FOLDER / uuid.uuid4().hex
    entries: list[dict] = []
    done = 0

    def _step(size: int) -> None:
        nonlocal done
        if cancelled():
            raise BackupCancelled
        done += size
        progress(min(done / total, 0.99))

    try:
        work.mkdir(parents = True, mode = 0o700)
        handle = os.open(
            partial, os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o600
        )
        with os.fdopen(handle, "w+b") as output:
            with zipfile.ZipFile(output, "w", allowZip64 = True) as archive:
                for source in sources:
                    _step(0)
                    path = source.path
                    if source.database:
                        path = work / uuid.uuid4().hex
                        copy_database(source.path, path)
                    try:
                        handle_in = open(path, "rb")
                    except FileNotFoundError:
                        continue
                    with handle_in, archive.open(_zip_info(source), "w", force_zip64 = True) as out:
                        digest, size = hashlib.sha256(), 0
                        while chunk := handle_in.read(_CHUNK):
                            out.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
                            _step(len(chunk))
                    entries.append(
                        {
                            "path": source.name,
                            "size": size,
                            "sha256": digest.hexdigest(),
                            "mtime_ns": source.mtime_ns,
                        }
                    )
                    if source.database:
                        path.unlink()
                # The SQLite snapshot and Library files are copied at different times.
                library = [
                    s for s in sources if contents.split_account(s.name)[1].startswith("library/")
                ]
                if library != contents.collect(root, account_ids, False, library_only = True):
                    raise BackupError(
                        "The Library changed during backup. Try again when it is idle."
                    )
                manifest = {
                    "format": FORMAT,
                    "format_version": FORMAT_VERSION,
                    "app_version": app_version,
                    "created_at": datetime.now(timezone.utc).isoformat(timespec = "seconds"),
                    "automatic": automatic,
                    "includes_media": include_media,
                    "install_id": install_id,
                    "accounts": account_ids,
                    "files": entries,
                }
                archive.writestr(
                    MANIFEST, json.dumps(manifest), zipfile.ZIP_DEFLATED, compresslevel = 6
                )
            output.flush()
            os.fsync(output.fileno())
        _step(0)
        final = folder / name
        if os.path.lexists(final):
            final = folder / _free_name(folder)
        os.rename(partial, final)
        return final
    finally:
        try:
            partial.unlink(missing_ok = True)
        except OSError as exc:
            logger.warning("backup.partial_left", error = str(exc))
        shutil.rmtree(work, ignore_errors = True)


def _parse_manifest(raw: object) -> Manifest:
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise BackupError(_FOREIGN)
    version = raw.get("format_version")
    if type(version) is not int or version < 1:
        raise BackupError(DAMAGED)
    if version > FORMAT_VERSION:
        raise BackupError(
            "This backup was made by a newer version of Unsloth. Update Unsloth, then try again."
        )
    files, accounts = raw.get("files"), raw.get("accounts")
    if not isinstance(files, list) or not isinstance(accounts, list):
        raise BackupError(DAMAGED)
    entries = []
    for item in files:
        if not isinstance(item, dict):
            raise BackupError(DAMAGED)
        name, size, digest = item.get("path"), item.get("size"), item.get("sha256")
        mtime_ns = item.get("mtime_ns")
        if (
            not isinstance(name, str)
            or type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or not _SHA256.fullmatch(digest)
            or type(mtime_ns) is not int
        ):
            raise BackupError(DAMAGED)
        entries.append(Entry(name, size, digest, mtime_ns))
    strings = {key: raw.get(key) for key in ("created_at", "app_version", "install_id")}
    if not all(isinstance(value, str) for value in strings.values()):
        raise BackupError(DAMAGED)
    try:
        if datetime.fromisoformat(strings["created_at"]).tzinfo is None:
            raise ValueError
    except ValueError:
        raise BackupError(DAMAGED) from None
    if not all(contents.is_account_id(account) for account in accounts):
        raise BackupError(DAMAGED)
    return Manifest(
        automatic = raw.get("automatic") is True,
        includes_media = raw.get("includes_media") is True,
        accounts = tuple(accounts),
        entries = tuple(entries),
        **strings,
    )


def _checked_members(archive: zipfile.ZipFile) -> tuple[Manifest, dict[str, zipfile.ZipInfo]]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        kind = stat.S_IFMT(info.external_attr >> 16)
        # orig_filename: zipfile cuts a name at a NUL and turns "\" into "/" on Windows.
        if (
            info.filename in members
            or info.filename != info.orig_filename
            or kind not in (0, stat.S_IFREG)
            or info.flag_bits & 0x1
        ):
            raise BackupError(DAMAGED)
        members[info.filename] = info
    listing = members.pop(MANIFEST, None)
    if listing is None:
        raise BackupError(_FOREIGN)
    if listing.file_size > _MAX_MANIFEST_BYTES:
        raise BackupError(DAMAGED)
    try:
        with archive.open(listing) as handle:
            raw = json.loads(handle.read(_MAX_MANIFEST_BYTES + 1))
    except (ValueError, RecursionError):
        raise BackupError(DAMAGED) from None
    manifest = _parse_manifest(raw)
    if len(manifest.entries) != len(members):
        raise BackupError(DAMAGED)
    accounts = set(manifest.accounts)
    for entry in manifest.entries:
        info = members.get(entry.name)
        if info is None or info.file_size != entry.size:
            raise BackupError(DAMAGED)
        if not contents.is_allowed(entry.name, manifest.includes_media):
            raise BackupError(
                "This backup holds files that do not belong in one, so it was not used."
            )
        if contents.split_account(entry.name)[0] not in (None, *accounts):
            raise BackupError(DAMAGED)
    if "studio.db" not in members:
        raise BackupError(DAMAGED)
    return manifest, members


class _Opened:
    def __init__(self, path: Path):
        self._path = path

    def __enter__(self) -> zipfile.ZipFile:
        try:
            self._archive = zipfile.ZipFile(self._path)
        except (zipfile.BadZipFile, ValueError, NotImplementedError):
            raise BackupError(DAMAGED) from None
        except OSError as exc:
            raise BackupError("This backup could not be opened.") from exc
        return self._archive

    def __exit__(self, _kind, error, _trace) -> bool:
        self._archive.close()
        if isinstance(error, (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError)):
            raise BackupError(DAMAGED) from error
        return False


def inspect(path: Path) -> Manifest:
    with _Opened(path) as archive:
        return _checked_members(archive)[0]


def extract(
    path: Path,
    target: Path,
    *,
    known_accounts: Iterable[str],
    progress: Progress = lambda _fraction: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Manifest:
    known = {None, *known_accounts}
    with _Opened(path) as archive:
        manifest, members = _checked_members(archive)
        required = sum(
            entry.size
            for entry in manifest.entries
            if contents.split_account(entry.name)[0] in known
        )
        require_free_space([(target, required)])
        total, done = manifest.total_bytes or 1, 0
        for entry in manifest.entries:
            account_id, _ = contents.split_account(entry.name)
            place = target / entry.name if account_id in known else None
            output = None
            if place is not None:
                try:
                    place.parent.mkdir(parents = True, exist_ok = True)
                    # Exclusive: two names can be one file on a disk that ignores case.
                    output = open(place, "xb")
                except (FileExistsError, NotADirectoryError, IsADirectoryError):
                    raise BackupError(
                        "This backup holds two files whose names are the same on this computer."
                    ) from None
            try:
                digest, size = hashlib.sha256(), 0
                with archive.open(members[entry.name]) as handle:
                    while chunk := handle.read(_CHUNK):
                        if cancelled():
                            raise BackupCancelled
                        size += len(chunk)
                        if size > entry.size:
                            raise BackupError(DAMAGED)
                        digest.update(chunk)
                        if output is not None:
                            output.write(chunk)
                        done += len(chunk)
                        progress(min(done / total, 0.99))
                if size != entry.size or digest.hexdigest() != entry.sha256:
                    raise BackupError(DAMAGED)
                if output is not None:
                    output.flush()
                    os.fsync(output.fileno())
            finally:
                if output is not None:
                    output.close()
            if place is not None:
                try:
                    os.utime(place, ns = (entry.mtime_ns, entry.mtime_ns))
                except (OSError, OverflowError):
                    pass
    return manifest


def check_database(path: Path) -> None:
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri = True)) as conn:
            verdict = conn.execute("PRAGMA quick_check(1)").fetchone()
    except sqlite3.Error as exc:
        raise BackupError(DAMAGED) from exc
    if verdict is None or verdict[0] != "ok":
        raise BackupError(DAMAGED)
