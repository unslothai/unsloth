# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Take a model away with a rename, which is instant, and free the disk later in a worker thread."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import re
import shutil
import threading
import uuid

from loggers import get_logger

logger = get_logger(__name__)

# Two levels below the root, where neither the outputs nor the exports scan looks for models.
_HOLDING_NAME = ".deleting"
_BATCH_RE = re.compile(r"[0-9a-f]{16}")
_purge_lock = threading.Lock()


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


class DeferredDelete:
    def __init__(self, root: Path) -> None:
        """``root`` must be resolved and hold every path given to ``take``."""
        self._holding = root / _HOLDING_NAME
        self._batch = self._holding / uuid.uuid4().hex[:16]
        self._taken: list[tuple[Path, Path]] = []

    def take(self, path: Path) -> None:
        """``path`` is gone on return: deleted in place, as slow as that is, when it cannot be moved."""
        # Short names: Windows limits the length of the paths inside too.
        held = self._batch / str(len(self._taken))
        try:
            if self._holding.resolve() != self._holding:
                raise OSError(f"{self._holding} leads out of the model folder")
            self._batch.mkdir(parents = True, exist_ok = True)
            path.rename(held)
        except OSError as e:
            # Another drive, or a file that is open on Windows.
            logger.debug("Deleting %s in place: %s", path, e)
            for folder in (self._batch, self._holding):
                with contextlib.suppress(OSError):
                    folder.rmdir()
            _remove(path)
            return
        self._taken.append((path, held))

    def purge(self) -> None:
        """Blocking. On an error, what is left goes back to its old place and the error is raised."""
        with _purge_lock:
            try:
                for _path, held in self._taken:
                    if os.path.lexists(held):
                        _remove(held)
            except OSError:
                self._restore()
                raise
            finally:
                self._sweep()

    def _restore(self) -> None:
        for path, held in self._taken:
            if not os.path.lexists(held):
                continue
            try:
                path.parent.mkdir(parents = True, exist_ok = True)
                if os.path.lexists(path):
                    raise FileExistsError(f"{path} is in use again")
                held.rename(path)
            except OSError:
                logger.exception("Could not move %s back to %s", held, path)

    def _sweep(self) -> None:
        """Also frees what a Studio that was killed during a delete left behind."""
        try:
            if self._holding.resolve() != self._holding:
                return
            for batch in list(self._holding.iterdir()):
                if _BATCH_RE.fullmatch(batch.name) and not batch.is_symlink():
                    shutil.rmtree(batch, ignore_errors = True)
            self._holding.rmdir()
        except OSError:
            pass


def sweep_leftovers() -> None:
    """For the start of Studio: frees what one killed during a delete left in this account's folders."""
    from utils.paths.storage_roots import exports_root, outputs_root
    for root in (outputs_root(), exports_root()):
        DeferredDelete(root.resolve()).purge()
