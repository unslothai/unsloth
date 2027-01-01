# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import errno
import hashlib
import io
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
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Optional

from core.backup import BackupCancelled, BackupError, contents
from loggers import get_logger
from storage import sqlite_gate, usage_cap_db

logger = get_logger(__name__)

FORMAT = "unsloth-backup"
FORMAT_VERSION = 4
MANIFEST = "manifest.json"
WORK_FOLDER = ".backup-work"
# Restoring an older token limit or its counter would undo a cap already reached.
LOCAL_TABLES = (
    "credential_secrets",
    "llm_providers",
    "mcp_servers",
    "mcp_saved_tools",
    *usage_cap_db.TABLES,
)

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
_CHANGED = "Files changed during backup. Try again when idle."
_FOREIGN = "This file is not an Unsloth backup."
_NO_ROOM = "The files chat made did not fit on the disk and were left out."
_FULL = (errno.ENOSPC, errno.EFBIG, getattr(errno, "EDQUOT", errno.ENOSPC))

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
    chat_files_skipped: bool = False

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


def drop_local_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA secure_delete=ON")
    for table in LOCAL_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS main.{table}")


def chat_labels(conn: sqlite3.Connection) -> dict[str, str]:
    columns = conn.execute("PRAGMA table_info(library_entries)")
    if "fingerprint" not in {row[1] for row in columns}:
        return {}
    return dict(
        conn.execute(
            "SELECT item_id, fingerprint FROM library_entries "
            "WHERE item_id LIKE 'sandbox:%' AND fingerprint IS NOT NULL"
        )
    )


def copy_database(
    source: contents.Source,
    target: Path,
    missing: set[str],
    fingerprints: Optional[dict[str, Optional[str]]] = None,
    chat_workdirs: Optional[dict] = None,
) -> None:
    uri = f"{source.path.resolve().as_uri()}?mode=rw"
    with closing(sqlite_gate.connect(uri, uri = True, timeout = 30.0)) as live:
        with closing(sqlite_gate.connect(target)) as copy, copy:
            live.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")
            account, name = contents.split_account(source.name)
            if name == "studio.db":
                drop_local_tables(copy)
                if fingerprints:
                    prefix = contents.account_prefix(account)
                    stale = []
                    for item, saved in chat_labels(copy).items():
                        actual = fingerprints.get(prefix + item.replace(":", "/", 2))
                        if actual is not None and actual != saved:
                            stale.append((item,))
                    if stale:
                        copy.executemany("DELETE FROM library_entries WHERE item_id = ?", stale)
                if copy.execute("PRAGMA table_info(app_settings)").fetchone():
                    copy.execute("DELETE FROM app_settings WHERE key='network_settings'")
            elif name == "file_history/index.sqlite":
                # Only the backup copy records which absolute history paths belonged to
                # managed chats. Keep accounts separate, including identical thread IDs.
                copy.execute("DROP TABLE IF EXISTS backup_chat_workdirs")
                if chat_workdirs and copy.execute("PRAGMA table_info(chat_workdirs)").fetchone():
                    copy.execute("CREATE TABLE backup_chat_workdirs(chat_id TEXT, workdir TEXT)")
                    copy.executemany(
                        "INSERT INTO backup_chat_workdirs SELECT chat_id, workdir FROM chat_workdirs "
                        "WHERE chat_id = ? AND workdir = ?",
                        chat_workdirs.get(account, ()),
                    )
                prefix = contents.account_prefix(account) + "file_history/objects/"
                missing.update(
                    f"{prefix}{digest[:2]}/{digest[2:]}"
                    for (digest,) in copy.execute("SELECT hash FROM blobs")
                )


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
    moment = time.localtime(min(max(source.mtime_ns / 1e9, 0), 2**32))[:6]
    info = zipfile.ZipInfo(
        source.name, min(max(moment, (1980, 1, 1, 0, 0, 0)), (2107, 12, 31, 23, 59, 58))
    )
    info.external_attr = (stat.S_IFREG | (0o700 if source.executable else 0o600)) << 16
    stored = "/objects/" in source.name or Path(source.name).suffix.lower() in _STORED_SUFFIXES
    info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    info._compresslevel = None if stored else 1
    return info


class _Output(io.FileIO):
    """Unbuffered, so after an error nothing is left that would still be written."""

    def write(self, data: bytes) -> int:
        rest = memoryview(data)
        while rest:
            written = super().write(rest)
            if not written:
                raise OSError(errno.EIO, "Could not write the backup")
            rest = rest[written:]
        return len(data)


class _ChatFile:
    def __init__(self, source: contents.Source):
        from core.library import _fingerprint, _open_regular

        self._file, self._left = _open_regular(str(source.path)), source.size
        try:
            if _fingerprint(os.fstat(self._file.fileno())) == source.fingerprint:
                return
        except OSError as exc:
            self._file.close()
            raise LookupError(str(exc)) from exc
        self._file.close()
        raise LookupError("File replaced during backup")

    def __enter__(self) -> "_ChatFile":
        return self

    def __exit__(self, *_exc) -> None:
        self._file.close()

    def read(self, size: int) -> bytes:
        try:
            chunk = self._file.read(min(size, self._left))
        except OSError as exc:
            raise LookupError(str(exc)) from exc
        if not chunk and self._left:
            raise LookupError("File shortened during backup")
        self._left -= len(chunk)
        return chunk


@dataclass
class _Transfer:
    total: int
    progress: Progress
    cancelled: Callable[[], bool]
    done: int = 0

    def checkpoint(self) -> None:
        if self.cancelled():
            raise BackupCancelled
        self.progress(min(self.done / self.total, 0.99))

    def copy(
        self,
        source: BinaryIO,
        target: Optional[BinaryIO],
        limit: Optional[int] = None,
    ) -> tuple[int, str]:
        digest, size = hashlib.sha256(), 0
        while chunk := source.read(_CHUNK):
            if self.cancelled():
                raise BackupCancelled
            size += len(chunk)
            if limit is not None and size > limit:
                raise BackupError(DAMAGED)
            digest.update(chunk)
            if target is not None:
                target.write(chunk)
            self.done += len(chunk)
            self.progress(min(self.done / self.total, 0.99))
        return size, digest.hexdigest()


def create(
    *,
    root: Path,
    folder: Path,
    account_ids: list[str],
    include_media: bool,
    automatic: bool,
    app_version: str,
    install_id: str,
    later_backups: int = 1,
    warn: Callable[[str], None] = lambda _text: None,
    progress: Progress = lambda _fraction: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    chat_files = list(contents.chat_files(root, account_ids, include_media))
    fingerprints = {s.name: s.fingerprint for s in chat_files}
    chat_workdirs = {}
    for source in chat_files:
        if source.chat_workdir:
            account, _ = contents.split_account(source.name)
            chat_workdirs.setdefault(account, set()).add(source.chat_workdir)
    sources = sorted(
        contents.sources(root, account_ids, include_media), key = lambda s: not s.database
    )
    total = sum(source.size for source in sources) or 1
    extra = sum(source.size for source in chat_files)
    largest_copy = max((s.size for s in sources if s.database), default = 0)
    require_free_space([(folder, total), (root, largest_copy)])

    name = _free_name(folder)
    partial = folder / f".{name}.{install_id[:12]}.partial"
    work = root / WORK_FOLDER / uuid.uuid4().hex
    entries: list[dict] = []
    dictionaries = {
        contents.account_prefix(account) + contents.PRONUNCIATIONS
        for account in (None, *account_ids)
    }
    version = 1
    missing: set[str] = set()
    transfer = _Transfer(total + extra, progress, cancelled)

    try:
        work.mkdir(parents = True, mode = 0o700)
        handle = os.open(
            partial, os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o600
        )
        with _Output(handle, "w+b") as output:
            with zipfile.ZipFile(output, "w", allowZip64 = True) as archive:
                for source in sources:
                    transfer.checkpoint()
                    path = source.path
                    if source.database:
                        path = work / uuid.uuid4().hex
                        copy_database(source, path, missing, fingerprints, chat_workdirs)
                    try:
                        handle_in = (
                            open(path, "rb") if source.data is None else io.BytesIO(source.data)
                        )
                    except OSError as exc:
                        if contents.may_change(source.name):
                            logger.warning(
                                "backup.file_skipped", name = repr(source.name), error = str(exc)
                            )
                            continue
                        if isinstance(exc, FileNotFoundError):
                            raise BackupError(_CHANGED) from exc
                        raise
                    with handle_in, archive.open(_zip_info(source), "w", force_zip64 = True) as out:
                        size, digest = transfer.copy(handle_in, out)
                    missing.discard(source.name)
                    if source.name in dictionaries:
                        version = max(version, 3)
                    elif contents.is_agent_job(source.name) or contents.is_agent_memory(
                        source.name
                    ):
                        version = 4
                    entries.append(
                        {
                            "path": source.name,
                            "size": size,
                            "sha256": digest,
                            "mtime_ns": source.mtime_ns,
                        }
                    )
                    if source.database:
                        path.unlink()
                if missing:
                    raise BackupError("The file history changed during backup. Try again.")
                before = (s for s in sources if not s.database and not contents.may_change(s.name))
                current = contents.sources(root, account_ids, include_media, include_skills = False)
                after = (s for s in current if not s.database and not contents.may_change(s.name))
                if any(a != b for a, b in zip_longest(before, after)):
                    raise BackupError(_CHANGED)
                end, count = archive.start_dir, len(entries)
                try:
                    if chat_files:
                        later = total + (later_backups - 1) * end
                        require_free_space([(folder, extra + later), (root, largest_copy)])
                    for source in chat_files:
                        transfer.checkpoint()
                        info = _zip_info(source)
                        try:
                            with _ChatFile(source) as file:
                                with archive.open(info, "w", force_zip64 = True) as out:
                                    size, digest = transfer.copy(file, out)
                        except LookupError:
                            if archive.NameToInfo.pop(source.name, None):
                                archive.filelist.pop()
                                archive.start_dir = info.header_offset
                                output.truncate(archive.start_dir)
                            logger.warning("backup.file_skipped", name = repr(source.name))
                            continue
                        entries.append(
                            {
                                "path": source.name,
                                "size": size,
                                "sha256": digest,
                                "mtime_ns": source.mtime_ns,
                            }
                        )
                except (BackupError, OSError) as exc:
                    if isinstance(exc, OSError) and exc.errno not in _FULL:
                        raise
                    logger.warning("backup.chat_files_left_out", error = str(exc))
                    warn(_NO_ROOM)
                    output.truncate(end)
                    archive.start_dir = end
                    del archive.filelist[count:], entries[count:]
                if len(entries) > count:
                    version = max(version, 2)
                manifest = {
                    "format": FORMAT,
                    "format_version": version,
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
        transfer.checkpoint()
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
    accounts = {None, *manifest.accounts}
    for entry in manifest.entries:
        info = members.get(entry.name)
        if info is None or info.file_size != entry.size:
            raise BackupError(DAMAGED)
        if not contents.is_allowed(entry.name, manifest.includes_media):
            raise BackupError(
                "This backup holds files that do not belong in one, so it was not used."
            )
        if contents.split_account(entry.name)[0] not in accounts:
            raise BackupError(DAMAGED)
    if "studio.db" not in members:
        raise BackupError(DAMAGED)
    return manifest, members


@contextmanager
def _opened(path: Path):
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, ValueError, NotImplementedError):
        raise BackupError(DAMAGED) from None
    except OSError as exc:
        raise BackupError("This backup could not be opened.") from exc
    with archive:
        try:
            yield archive, *_checked_members(archive)
        except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
            raise BackupError(DAMAGED) from exc


def inspect(path: Path) -> Manifest:
    with _opened(path) as (_, manifest, _):
        return manifest


def extract(
    path: Path,
    target: Path,
    *,
    known_accounts: Iterable[str],
    progress: Progress = lambda _fraction: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Manifest:
    known = {None, *known_accounts}
    skipped = False
    with _opened(path) as (archive, manifest, members):
        required = sum(
            entry.size
            for entry in manifest.entries
            if contents.split_account(entry.name)[0] in known
        )
        require_free_space([(target, required)])
        transfer = _Transfer(manifest.total_bytes or 1, progress, cancelled)
        for entry in manifest.entries:
            account_id, inner = contents.split_account(entry.name)
            member = members[entry.name]
            place = target / entry.name if account_id in known else None
            destination = nullcontext()
            if place is not None:
                try:
                    if not contents.is_plain_name(entry.name):
                        raise OSError("This computer does not take this name.")
                    place.parent.mkdir(parents = True, exist_ok = True)
                    destination = open(place, "xb")
                except OSError as exc:
                    if contents.is_chat_file(entry.name):
                        logger.warning("restore.chat_file_left_out", error = str(exc))
                        skipped = True
                        place = None
                    elif isinstance(exc, (FileExistsError, NotADirectoryError, IsADirectoryError)):
                        raise BackupError(
                            "This backup holds two files whose names are the same on this computer."
                        ) from None
                    else:
                        raise
            with destination as output:
                with archive.open(member) as handle:
                    if transfer.copy(handle, output, entry.size) != (entry.size, entry.sha256):
                        raise BackupError(DAMAGED)
                if output is not None:
                    output.flush()
                    if os.name == "posix" and contents.is_executable(
                        inner, member.external_attr >> 16
                    ):
                        os.fchmod(output.fileno(), 0o700)
                    os.fsync(output.fileno())
            if place is not None:
                try:
                    os.utime(place, ns = (entry.mtime_ns, entry.mtime_ns))
                except (OSError, OverflowError):
                    pass
    return replace(manifest, chat_files_skipped = skipped)


def check_database(path: Path) -> None:
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri = True)) as conn:
            verdict = conn.execute("PRAGMA quick_check(1)").fetchone()
    except sqlite3.Error as exc:
        raise BackupError(DAMAGED) from exc
    if verdict is None or verdict[0] != "ok":
        raise BackupError(DAMAGED)
