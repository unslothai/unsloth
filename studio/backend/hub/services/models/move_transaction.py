# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reversible model publication and cleanup."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException
from hub.services.models import move_cache
from hub.services.models import move_storage as storage
from hub.services.models.move_journal import (
    MoveJournal,
    fingerprint,
    flush_staging,
    rename_unused,
    sync_dir,
)
from hub.services.models.move_plan import MovePlan, _files_identical
from loggers import get_logger

logger = get_logger(__name__)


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
        self.journal: MoveJournal | None = None
        self.safe_to_discard = True
        self.signatures: dict[Path, str] = {}
        self.rewrites = []
        self.external_blobs = []
        self.original_repo = self.source
        self.committed = False

    def stage(self) -> None:
        plan = self.plan
        copies = list(plan.companion_copies)
        for src in plan.sources:
            self.signatures[src] = fingerprint(src)
        if self.leave_symlink:
            storage._preflight_leave_symlink(
                self.source.parent, plan.primary_destination, is_dir = plan.kind != "files"
            )
        self.journal = MoveJournal()
        work = self.journal.begin(plan, bool(copies) or not plan.same_device, self.leave_symlink)
        if plan.kind == "hf_cache":
            staged, _, self.original_repo, self.external_blobs = move_cache._stage_hf_repo_blocking(
                self.source, self.parent, work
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
                    self.source, work
                )
        elif not plan.same_device:
            copies.extend(plan.transfers)
        if copies:
            for src, _ in copies:
                if src not in self.signatures:
                    self.signatures[src] = fingerprint(src)
            for _, staged_file, dst in storage._stage_files_blocking(tuple(copies), work):
                self.staged[dst] = staged_file

        if work:
            flush_staging(work)
        self.entries = self.journal.prepare(plan, self.signatures, self.staged, self.rewrites)

    def _validate(self) -> None:
        storage._reject_protected_or_invalid_target(self.source, self.parent, self.protected)
        self.journal.record.verify_location(self.journal.path)
        for _, dst in (*self.plan.companion_copies, *self.plan.transfers):
            if os.path.lexists(dst):
                raise HTTPException(
                    status_code = 409, detail = "A model component already exists at the destination."
                )
        for src, before in self.signatures.items():
            if fingerprint(src) != before:
                raise HTTPException(
                    status_code = 409,
                    detail = "Model files changed during the move. Retry when writes have finished.",
                )
        for src, dst in (*self.plan.retired, *self.plan.reused):
            if not _files_identical(src, dst):
                raise HTTPException(
                    status_code = 409, detail = "A shared model file changed during the move."
                )

    def _publish(self) -> None:
        for src, dst in (*self.plan.companion_copies, *self.plan.transfers):
            publish = (
                storage._publish_dir_no_replace
                if src.is_dir()
                else storage._publish_file_no_replace
            )
            publish(self.staged.get(dst, src), dst)
        try:
            for path, _, rebased, is_dir in self.rewrites:
                storage._replace_symlink(path, rebased, is_dir)
        except OSError as exc:
            raise HTTPException(
                status_code = 400, detail = "Could not rebase model directory links."
            ) from exc
        # Flush the new names before unlinking any original. A commit record
        # alone cannot order writes across the two model drives.
        for parent in {path.parent for path, *_ in self.rewrites}:
            sync_dir(parent)
        sync_dir(self.parent)
        for entry in self.entries:
            if entry.action not in ("move", "retire"):
                continue
            src, dst = entry.src, entry.dst
            if entry.backup:
                rename_unused(src, entry.backup)
            elif os.path.lexists(src):
                # A successful hard link leaves both names until the full set exists.
                if storage._is_reparse_link(src) or not src.samefile(dst):
                    raise FileExistsError("The original path was replaced during the move")
                src.unlink()
            if self.leave_symlink:
                try:
                    os.symlink(dst.resolve(), src, target_is_directory = dst.is_dir())
                    if not src.samefile(dst):
                        raise OSError("Unusable compatibility link")
                except OSError as exc:
                    raise HTTPException(
                        status_code = 409,
                        detail = "Could not preserve the original paths. Move cancelled.",
                    ) from exc

    def commit(self) -> None:
        self._validate()
        self.safe_to_discard = False
        try:
            self._publish()
            self.journal.commit()
        except BaseException:
            self.journal.record.rollback()
            self.safe_to_discard = True
            raise
        self.committed = True

    def cleanup(self) -> None:
        if not self.journal:
            return
        complete = self.safe_to_discard
        try:
            if self.committed:
                self.journal.record.finish()
                complete = True
        except OSError:
            logger.warning("Retaining model move backups for manual inspection.")
        finally:
            try:
                self.journal.close(complete = complete)
            except OSError:
                logger.warning("Model move cleanup deferred until next startup.")
        if self.committed and complete:
            if self.external_blobs:
                try:
                    move_cache.reclaim_unused_blobs(self.original_repo, self.external_blobs)
                except Exception:
                    logger.warning("Model moved successfully but cache cleanup was incomplete.")
            if not self.leave_symlink:
                storage._prune_empty_parents(self.source.parent, self.protected)
