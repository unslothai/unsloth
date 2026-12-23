# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Restart recovery for model moves. Only private, owner-scoped journals are replayed."""

from __future__ import annotations

import errno
import hashlib
import os
import secrets
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from filelock import FileLock, Timeout
from hub.services.models import move_storage as storage
from loggers import get_logger
from pydantic import BaseModel
from utils.paths.path_utils import MOVE_STAGING_PREFIX
from utils.paths.storage_roots import account_path

if TYPE_CHECKING:
    from hub.services.models.move_plan import MovePlan

logger = get_logger(__name__)


def journal_root() -> Path:
    return account_path(".model-moves")


def _require(condition: bool) -> None:
    if not condition:
        raise OSError("Model move state is ambiguous. Keep both copies for inspection.")


def _private_root() -> Path:
    root = journal_root()
    root.mkdir(mode = 0o700, parents = True, exist_ok = True)
    info = root.lstat()
    _require(stat.S_ISDIR(info.st_mode))
    if os.name != "nt":
        _require(info.st_uid == os.geteuid() and not info.st_mode & 0o077)
    return root


def sync_dir(path: Path) -> None:
    if os.name == "nt":
        return  # Windows does not expose directory fsync through os.open.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(fd)


def flush_staging(root: Path) -> None:
    # Pay the cost of flushing large copies outside the model load gates.
    for folder, _, files in os.walk(root, topdown = False, onerror = storage._raise_walk_error):
        for name in files:
            path = Path(folder) / name
            if stat.S_ISREG(path.lstat().st_mode):
                with path.open("rb+" if os.name == "nt" else "rb") as handle:
                    os.fsync(handle.fileno())
        sync_dir(Path(folder))


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def fingerprint(root: Path) -> str:
    """Stable across a rename. Detect replaced files and changes inside a tree."""
    digest = hashlib.sha256()

    def add(path: Path):
        st = path.lstat()
        fields = (
            str(path.relative_to(root)),
            st.st_dev,
            st.st_ino,
            st.st_size,
            st.st_mtime_ns,
            st.st_mode,
        )
        digest.update(ascii(fields).encode())

    add(root)
    if not storage._is_reparse_link(root) and root.is_dir():
        for folder, dirs, files in os.walk(root, onerror = storage._raise_walk_error):
            dirs.sort()
            # An absolute directory link can become dangling while the source
            # is parked. os.walk then lists it as a file. Hash by name only.
            for name in sorted(dirs + files):
                add(Path(folder) / name)
            dirs[:] = [name for name in dirs if not storage._is_reparse_link(Path(folder) / name)]
    return digest.hexdigest()


def _exists(path: Path) -> bool:
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def rename_unused(src: Path, dst: Path) -> None:
    try:
        storage.rename_no_replace(src, dst)
    except FileExistsError:
        _require(False)
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
            _require(False)
        raise


class Entry(BaseModel):
    src: Path
    dst: Path
    action: Literal["move", "copy", "retire", "reuse"]
    original: str
    output: str
    backup: Path | None = None

    def has_alias(self) -> bool:
        # Windows readlink may return a substitute path with a device prefix.
        return self.src.is_symlink() and self.src.samefile(self.dst)

    def restore(self, aliases: bool) -> None:
        if self.action in ("copy", "reuse"):
            _require(fingerprint(self.src) == self.original)
            return
        alias = aliases and self.has_alias()
        if _exists(self.src) and not alias:
            _require(fingerprint(self.src) == self.original)
            if self.backup:
                _require(not _exists(self.backup))
            return
        saved = self.backup or self.dst
        _require(fingerprint(saved) == self.original)
        if alias:
            self.src.unlink()
        rename_unused(saved, self.src)


class Record(BaseModel):
    version: Literal[1]
    phase: Literal["copying", "publishing", "committed"]
    parents: dict[Path, tuple[int, int]]
    work: Path | None = None
    work_id: tuple[int, int] | None = None
    entries: list[Entry] = []
    aliases: bool = False
    rewrites: list[tuple[Path, str, str, bool]] = []
    tree_id: tuple[int, int] | None = None

    def verify_location(self, path: Path) -> None:
        for parent, expected in self.parents.items():
            _require(parent.is_absolute() and _identity(parent) == expected)
        if self.work:
            _require(
                self.work.parent in self.parents
                and self.work.name == f"{MOVE_STAGING_PREFIX}stage-{path.stem}"
            )
            if _exists(self.work):
                _require(
                    not storage._is_reparse_link(self.work) and _identity(self.work) == self.work_id
                )
        for i, entry in enumerate(self.entries):
            _require(
                entry.src.parent in self.parents
                and entry.dst.parent in self.parents
                and entry.src.name == entry.dst.name
                and entry.src != entry.dst
            )
            if entry.backup:
                _require(
                    entry.backup
                    == entry.src.with_name(f"{MOVE_STAGING_PREFIX}backup-{path.stem}-{i}")
                )

    def verify_aliases(self) -> None:
        if self.aliases:
            for entry in self.entries:
                if entry.action in ("move", "retire"):
                    _require(entry.has_alias())

    def sync_parents(self) -> None:
        for parent in self.parents:
            sync_dir(parent)

    def _restore_tree(self) -> None:
        # A directory rename preserves its inode, but rebasing a link changes its
        # metadata. Only reverse known substitutions inside the original tree.
        if not self.rewrites:
            return
        tree = next(e for e in self.entries if e.action == "move")
        if not _exists(tree.src) or storage._is_reparse_link(tree.src):
            _require(
                not storage._is_reparse_link(tree.dst) and _identity(tree.dst) == self.tree_id
            )
            for path, original, rebased, is_dir in self.rewrites:
                _require(path.parent.resolve().is_relative_to(tree.dst.resolve()))
                if not _exists(path) and is_dir:
                    os.symlink(original, path, target_is_directory = True)
                elif os.readlink(path) != original:
                    _require(os.readlink(path) == rebased)
                    storage._replace_symlink(path, original, is_dir)
            for parent in {path.parent for path, *_ in self.rewrites}:
                sync_dir(parent)
            if _exists(tree.src):
                _require(self.aliases and tree.has_alias())
                tree.src.unlink()
            rename_unused(tree.dst, tree.src)
        _require(not storage._is_reparse_link(tree.src) and _identity(tree.src) == self.tree_id)

    def rollback(self) -> None:
        self._restore_tree()
        for entry in self.entries:
            if self.rewrites and entry.action == "move":
                continue
            entry.restore(self.aliases)
        # No published copy is removed until the complete source is back.
        self.sync_parents()
        for entry in self.entries:
            if entry.action in ("retire", "reuse") or not _exists(entry.dst):
                continue
            if fingerprint(entry.dst) != entry.output:
                # A competing writer may have won publication.
                continue
            if entry.dst.is_dir():
                _require(self.work is not None and not storage._is_reparse_link(entry.dst))
                rename_unused(entry.dst, self.work / "discard")
            else:
                entry.dst.unlink()
        self.sync_parents()

    def verify_publication(self) -> None:
        self.verify_aliases()
        for entry in self.entries:
            _require(fingerprint(entry.dst) == entry.output)
            if entry.backup and _exists(entry.backup):
                _require(fingerprint(entry.backup) == entry.original)

    def finish(self) -> None:
        # Cleanup runs outside the gates and may be resumed in a later process.
        # A later edit, disconnected drive or replaced folder invalidates it.
        self.verify_publication()
        for entry in self.entries:
            if entry.backup and _exists(entry.backup):
                _remove(entry.backup)


def _remove(path: Path) -> None:
    if not storage._is_reparse_link(path) and path.is_dir():
        storage.remove_tree(path)
    else:
        try:
            path.unlink()
        except PermissionError:
            if os.name != "nt" or storage._is_reparse_link(path):
                raise
            os.chmod(path, stat.S_IMODE(path.lstat().st_mode) | stat.S_IWRITE)
            path.unlink()


def _lock(path: Path):
    return FileLock(str(path.with_suffix(".lock")), timeout = 0, thread_local = False)


def _write(path: Path, record: Record) -> None:
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("xb") as out:
            out.write(record.model_dump_json().encode())
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        temp.unlink(missing_ok = True)


class MoveJournal:
    def __init__(self):
        self.path = _private_root() / (secrets.token_hex(16) + ".json")
        self.lock = _lock(self.path)
        self.record: Record | None = None

    def begin(self, plan: MovePlan, copies: bool, aliases: bool) -> Path | None:
        self.lock.acquire()
        parent = plan.primary_destination.parent
        parents = {path.parent for path in plan.reserved_paths}
        _require(all(path.is_absolute() for path in parents))
        self.record = Record(
            version = 1,
            phase = "copying",
            aliases = aliases,
            parents = {path: _identity(path) for path in parents},
        )
        if copies:
            work = parent / f"{MOVE_STAGING_PREFIX}stage-{self.path.stem}"
            work.mkdir(mode = 0o700)
            self.record.work = work
            self.record.work_id = _identity(work)
            sync_dir(parent)
        sync_dir(self.path.parent.parent)
        _write(self.path, self.record)
        return self.record.work

    def prepare(
        self,
        plan: MovePlan,
        signatures: dict[Path, str],
        staged: dict[Path, Path],
        rewrites: list[tuple[Path, str, str, bool]],
    ) -> list[Entry]:
        rec = self.record
        rec.rewrites = rewrites
        if rewrites:
            rec.tree_id = _identity(plan.primary_source)
        for action, pairs in (
            ("copy", plan.companion_copies),
            ("move", plan.transfers),
            ("retire", plan.retired),
            ("reuse", plan.reused),
        ):
            for src, dst in pairs:
                backup = None
                if action == "retire" or (action == "move" and dst in staged):
                    backup = src.with_name(
                        f"{MOVE_STAGING_PREFIX}backup-{self.path.stem}-{len(rec.entries)}"
                    )
                original = signatures.get(src) or fingerprint(src)
                if dst in staged:
                    output = fingerprint(staged[dst])
                elif action == "move":
                    output = original
                else:
                    output = fingerprint(dst)
                rec.entries.append(
                    Entry(
                        src = src,
                        dst = dst,
                        action = action,
                        original = original,
                        output = output,
                        backup = backup,
                    )
                )
        rec.phase = "publishing"
        _write(self.path, rec)
        return rec.entries

    def commit(self) -> None:
        rec = self.record
        if rec.rewrites:
            tree = next(e for e in rec.entries if e.action == "move")
            tree.output = fingerprint(tree.dst)
        rec.verify_location(self.path)
        rec.verify_publication()
        rec.sync_parents()
        rec.phase = "committed"
        _write(self.path, rec)

    def close(self, *, complete: bool) -> None:
        try:
            if complete and self.record:
                _clear(self.path, self.record)
        finally:
            self.lock.release()
            if not self.path.exists():
                self.path.with_suffix(".lock").unlink(missing_ok = True)


def _clear(path: Path, rec: Record) -> None:
    if rec.work and _exists(rec.work):
        _require(not storage._is_reparse_link(rec.work) and _identity(rec.work) == rec.work_id)
        storage.remove_tree(rec.work)
    rec.sync_parents()
    path.with_suffix(".tmp").unlink(missing_ok = True)
    path.unlink(missing_ok = True)
    sync_dir(path.parent)


def recover_pending_moves() -> None:
    """Replay interrupted moves before the owner inventory is served. Skip live writers."""
    if not journal_root().exists():
        return
    for path in _private_root().glob("*.json"):
        try:
            with _lock(path):
                if not _exists(path):
                    continue
                _require(stat.S_ISREG(path.lstat().st_mode))
                rec = Record.model_validate_json(path.read_bytes())
                rec.verify_location(path)
                if rec.phase == "publishing":
                    rec.rollback()
                elif rec.phase == "committed":
                    rec.finish()
                _clear(path, rec)
            path.with_suffix(".lock").unlink(missing_ok = True)
        except Timeout:
            continue
        except Exception:
            logger.warning(
                "Interrupted model move %s needs manual inspection. Retaining its recovery journal.",
                path.stem,
            )
