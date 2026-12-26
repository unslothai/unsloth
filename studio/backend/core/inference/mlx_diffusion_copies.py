# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The converted transformers the MLX engine keeps on disk: which are in use, and how one is deleted."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Iterable, Optional

try:
    import fcntl
except ImportError:  # Windows, where the MLX engine never runs
    fcntl = None

from loggers import get_logger
from utils.cache_inventory import _is_junction

logger = get_logger(__name__)


def copies_root() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "mlx_diffusion"


def safe_name(text: str) -> str:
    out = re.sub(r"[^A-Za-z0-9._@-]+", "_", str(text).replace("\\", "/").replace("/", "--"))
    return "_" if out in ("", ".", "..") else out


def file_key(gguf_filename: str) -> str:
    return safe_name(re.sub(r"\.gguf$", "", str(gguf_filename), flags = re.IGNORECASE)).casefold()


def file_key_of(copy: Path) -> str:
    return re.sub(r"-d\d+-[^-]+$", "", copy.name).casefold()


def _is_link(path: Path) -> bool:
    return path.is_symlink() or _is_junction(path)


def _folders(path: Path) -> list[Path]:
    try:
        return sorted(p for p in path.iterdir() if p.is_dir() and not _is_link(p))
    except OSError:
        return []


def list_copies(root: Path, repo_ids: Optional[Iterable[str]] = None) -> list[Path]:
    """Every <repo>@<commit>/<file>-d<bits>-<dtype> folder below root, links left out."""
    if _is_link(root):
        return []
    wanted = None if repo_ids is None else {safe_name(r).casefold() for r in repo_ids}
    return [
        copy
        for repo in _folders(root)
        if wanted is None or repo.name.rpartition("@")[0].casefold() in wanted
        for copy in _folders(repo)
    ]


def _is_open_at(fd: int, path: Path) -> bool:
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except OSError:
        return False


class CopyLease:
    """Shared lock on a copy's folder for as long as a load or a loaded model may read it.

    remove_copy() needs the exclusive lock, so it skips the copy whichever Studio process holds this.
    """

    _fd: Optional[int] = None

    def __init__(self, copy: Path) -> None:
        # Retried when a delete takes the folder away between two of these steps.
        for _ in range(20):
            try:
                copy.mkdir(parents = True, exist_ok = True)
                if fcntl is None:
                    return
                fd = os.open(copy, os.O_RDONLY)
            except FileNotFoundError:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
            except OSError as exc:
                os.close(fd)
                # No locks on this disk, so remove_copy() refuses there too.
                logger.debug("mlx_diffusion.copy_lock_unavailable: %s", exc)
                return
            if _is_open_at(fd, copy):
                self._fd = fd
                return
            os.close(fd)
        copy.mkdir(parents = True, exist_ok = True)

    def __del__(self, _close = os.close) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            _close(fd)


def remove_copy(copy: Path) -> bool:
    """Delete one folder from list_copies(); False when it stays because a Studio process uses it."""
    fd = None
    try:
        if _is_link(copy):
            return False
        if fcntl is not None:
            fd = os.open(copy, os.O_RDONLY | os.O_NOFOLLOW)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not _is_open_at(fd, copy):
                return False
        # Links inside (the base model's text encoder and VAE) are unlinked, never followed.
        shutil.rmtree(copy)
    except FileNotFoundError:
        return True
    except OSError as exc:
        logger.debug("mlx_diffusion.copy_kept: %s", exc)
        return False
    finally:
        if fd is not None:
            os.close(fd)
    try:
        copy.parent.rmdir()
    except OSError:  # it holds other copies
        pass
    logger.info("mlx_diffusion.copy_removed: %s/%s", copy.parent.name, copy.name)
    return True
