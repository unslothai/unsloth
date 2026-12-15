# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reversible model publication and cleanup."""

from __future__ import annotations

import os
import secrets
import shutil
from contextlib import ExitStack
from pathlib import Path

from fastapi import HTTPException
from hub.services.models import move_cache
from hub.services.models import move_storage as storage
from hub.services.models.move_plan import MovePlan, _files_identical
from loggers import get_logger
from utils.paths.path_utils import MOVE_STAGING_PREFIX

logger = get_logger(__name__)


def _remove(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok = True)
    else:
        shutil.rmtree(path)


def _fingerprint(root: Path) -> dict:
    """Detect source changes during long copies, including added and removed files."""

    def signature(path):
        st = path.lstat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_mode

    entries = {root: signature(root)}
    if not root.is_symlink() and root.is_dir():
        for folder, dirs, files in os.walk(root, onerror = storage._raise_walk_error):
            for name in (*dirs, *files):
                path = Path(folder) / name
                entries[path] = signature(path)
    return entries


def _restore(src: Path, dst: Path) -> None:
    if os.path.lexists(dst):
        raise FileExistsError("Cannot overwrite a path created during rollback")
    os.rename(src, dst)


class MoveTransaction:
    """One publication boundary for cache repositories, model trees and file sets.

    Staged copies are disposable. Original data stays recoverable until every
    destination and requested alias is in place. Only then can cleanup delete it.
    """

    def __init__(self, plan: MovePlan, protected: set[str], leave_symlink: bool):
        self.plan = plan
        self.source = plan.primary_source
        self.protected = protected
        self.leave_symlink = leave_symlink
        self.parent = plan.primary_destination.parent
        self.staged: dict[Path, Path] = {}
        self.backups: list[Path] = []
        self.signatures: dict[Path, dict] = {}
        self.rewrites = []
        self.external_blobs = []
        self.original_repo = self.source
        self.committed = False

    def stage(self) -> None:
        plan = self.plan
        copies = list(plan.companion_copies)
        for src in plan.sources:
            self.signatures[src] = _fingerprint(src)
        if self.leave_symlink:
            storage._preflight_leave_symlink(
                self.source.parent, plan.primary_destination, is_dir = plan.kind != "files"
            )
        if plan.kind == "hf_cache":
            staged, _, self.original_repo, self.external_blobs = move_cache._stage_hf_repo_blocking(
                self.source, self.parent
            )
            self.staged[plan.primary_destination] = staged
        elif plan.kind == "dir":
            if plan.same_device:
                self.rewrites = storage._collect_dir_symlink_rewrites(
                    self.source, plan.primary_destination
                )
                storage._preflight_dir_symlink_rewrites(self.parent, self.rewrites)
            else:
                self.staged[plan.primary_destination] = storage._stage_dir_blocking(
                    self.source, self.parent
                )
        elif not plan.same_device:
            copies.extend(plan.transfers)
        if copies:
            for src, _ in copies:
                if src not in self.signatures:
                    self.signatures[src] = _fingerprint(src)
            for _, staged_file, dst in storage._stage_files_blocking(tuple(copies), self.parent):
                self.staged[dst] = staged_file

    def _validate(self) -> None:
        storage._reject_protected_or_invalid_target(self.source, self.parent, self.protected)
        for src, before in self.signatures.items():
            if _fingerprint(src) != before:
                raise HTTPException(
                    status_code = 409,
                    detail = "Model files changed during the move. Retry when writes have finished.",
                )
        for src, dst in (*self.plan.retired, *self.plan.reused):
            if not _files_identical(src, dst):
                raise HTTPException(
                    status_code = 409, detail = "A shared model file changed during the move."
                )

    def _park(self, src: Path, undo: ExitStack) -> None:
        backup = src.with_name(f"{MOVE_STAGING_PREFIX}backup-{secrets.token_hex(12)}")
        _restore(src, backup)
        undo.callback(_restore, backup, src)
        self.backups.append(backup)

    def _publish(self, src: Path, dst: Path, undo: ExitStack) -> None:
        staged = self.staged.get(dst)
        publish = (
            storage._publish_dir_no_replace if src.is_dir() else storage._publish_file_no_replace
        )
        publish(staged or src, dst)
        if staged:
            undo.callback(_remove, dst)
        else:
            undo.callback(_restore, dst, src)

    def commit(self) -> None:
        self._validate()
        with ExitStack() as undo:
            for src, dst in (*self.plan.companion_copies, *self.plan.transfers):
                self._publish(src, dst, undo)
            try:
                for path, original, rebased, is_dir in self.rewrites:
                    storage._replace_symlink(path, rebased, is_dir)
                    undo.callback(storage._replace_symlink, path, original, is_dir)
            except OSError as exc:
                raise HTTPException(
                    status_code = 400, detail = "Could not rebase model directory links."
                ) from exc
            try:
                for src, dst in (*self.plan.transfers, *self.plan.retired):
                    if dst in self.staged or (src, dst) in self.plan.retired:
                        self._park(src, undo)
                    if self.leave_symlink:
                        os.symlink(dst.resolve(), src, target_is_directory = dst.is_dir())
                        undo.callback(src.unlink, missing_ok = True)
                        if not src.samefile(dst):
                            raise OSError("Unusable compatibility link")
            except OSError as exc:
                raise HTTPException(
                    status_code = 409, detail = "Could not preserve the original paths. Move cancelled."
                ) from exc
            undo.pop_all()
            self.committed = True

    def cleanup(self) -> None:
        for path in self.backups if self.committed else self.staged.values():
            try:
                _remove(path)
            except OSError:
                logger.warning(
                    "Could not remove a temporary model move path. Manual cleanup may be needed."
                )
        if self.committed:
            if self.external_blobs:
                try:
                    move_cache.reclaim_unused_blobs(self.original_repo, self.external_blobs)
                except Exception:
                    logger.warning("Model moved successfully but cache cleanup was incomplete.")
            if not self.leave_symlink:
                storage._prune_empty_parents(self.source.parent, self.protected)
