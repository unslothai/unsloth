# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Optional

try:
    import fcntl
except ImportError:
    fcntl = None

from loggers import get_logger
from utils.cache_inventory import LinkLedger, _is_junction

logger = get_logger(__name__)

OUTPUT_FILENAME = "0.safetensors"
MARKER_FILENAME = "unsloth_mlx_convert.json"
_MAX_NAME = 200  # leaves room in a 255 byte folder name for the hash and the revision

_REPO_FOLDER = re.compile(r"[A-Za-z0-9._@~-]+@[A-Za-z0-9._~-]+")
_COPY_FOLDER = re.compile(r"[A-Za-z0-9._@~-]+-d\d+-(?:bf16|f16)")
_OWN_FILES = re.compile(
    r"\.DS_Store|(?:\._)?unsloth_text_encoder_q\d+-[0-9a-f]{12}\.safetensors(?:\.partial\.safetensors)?"
)
_OWN_LINKS = re.compile(r"(?:\._)?(?:text_encoder|tokenizer|vae)")
_OWN_TRANSFORMER_FILES = re.compile(
    rf"\.DS_Store|(?:\._)?(?:{re.escape(OUTPUT_FILENAME)}|{re.escape(MARKER_FILENAME)})"
    rf"|(?:\._)?\.(?:{re.escape(OUTPUT_FILENAME)}|{re.escape(MARKER_FILENAME)})\.\d+\.tmp"
)


def copies_root() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "mlx_diffusion"


def safe_name(text: str) -> str:
    """Two sources never share a name: one that loses characters here also carries a hash of the full text."""
    text = str(text).replace("\\", "/")
    out = re.sub(r"[^A-Za-z0-9._@-]+", "_", text.replace("/", "--"))
    if out in ("", ".", ".."):
        out = "_"
    if re.search(r"[^A-Za-z0-9._@/-]|--|-/|/-", text) or len(out) > _MAX_NAME or out == "_":
        full = unicodedata.normalize("NFC", text).casefold().encode("utf-8", "surrogatepass")
        out = f"{out[:_MAX_NAME]}~{hashlib.sha256(full).hexdigest()[:8]}"
    return out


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
    if _is_link(root):
        return []
    wanted = None if repo_ids is None else {safe_name(r).casefold() for r in repo_ids}
    return [
        copy
        for repo in _folders(root)
        if _REPO_FOLDER.fullmatch(repo.name)
        if wanted is None or repo.name.rpartition("@")[0].casefold() in wanted
        for copy in _folders(repo)
        if _COPY_FOLDER.fullmatch(copy.name)
    ]


def _own_files(copy: Path) -> list[Path]:
    """What Studio and macOS put into a copy, the marker first; a link stands for itself, never its target."""
    transformer = copy / "transformer"
    found = []
    for folder, files in ((copy, _OWN_FILES), (transformer, _OWN_TRANSFORMER_FILES)):
        if folder is transformer and _is_link(transformer):
            found.append(transformer)
            continue
        try:
            entries = sorted(folder.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            continue
        found += [
            path
            for path in entries
            if (files.fullmatch(path.name) and (path.is_symlink() or path.is_file()))
            or (
                folder is copy
                and _OWN_LINKS.fullmatch(path.name)
                and (_is_link(path) or path.name.startswith("._"))
            )
        ]
    return sorted(found, key = lambda path: path.name != MARKER_FILENAME)


def copy_bytes(copies: Iterable[Path]) -> int:
    ledger = LinkLedger()
    for copy in copies:
        try:
            files = _own_files(copy)
        except OSError:
            continue
        for path in files:
            try:
                if not _is_link(path):
                    ledger.add(os.stat(path, follow_symlinks = False))
            except OSError:
                pass
    return ledger.freeable_bytes()


def link_from_another_copy(path: Path) -> bool:
    """Give a copy the same named file of another copy as a hard link; the name must identify the content."""
    dtype = path.parent.name.rpartition("-")[2]
    for copy in list_copies(path.parent.parent.parent):
        found = copy / path.name
        if copy == path.parent or copy.name.rpartition("-")[2] != dtype:
            continue
        try:
            if found.is_file() and not _is_link(found):
                os.link(found, path)
                return True
        except (
            OSError
        ) as exc:  # deleted meanwhile, or no hard links here: the caller writes its own
            logger.debug("mlx_diffusion.copy_link_failed: %s", exc)
    return path.exists()


def _is_open_at(fd: int, path: Path) -> bool:
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except OSError:
        return False


class CopyLease:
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
    """Delete a copy's own files, marker first so a partial delete never looks complete; False if in use."""
    fd = None
    try:
        if _is_link(copy):
            return False
        if fcntl is not None:
            fd = os.open(copy, os.O_RDONLY | os.O_NOFOLLOW)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not _is_open_at(fd, copy):
                return False
        for path in _own_files(copy):
            path.unlink(missing_ok = True)
        for folder in (copy / "transformer", copy, copy.parent):
            try:
                folder.rmdir()
            except OSError:  # gone, or it holds files that are not Studio's
                pass
    except FileNotFoundError:
        return True
    except BlockingIOError:
        logger.debug("mlx_diffusion.copy_in_use: %s/%s", copy.parent.name, copy.name)
        return False
    finally:
        if fd is not None:
            os.close(fd)
    logger.info("mlx_diffusion.copy_removed: %s/%s", copy.parent.name, copy.name)
    return True
