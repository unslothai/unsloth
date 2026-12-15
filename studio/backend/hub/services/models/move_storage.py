# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Filesystem primitives for staging, publishing and rebasing model trees."""

from __future__ import annotations

import errno
import os
import secrets
import shutil
import stat
import tempfile
import threading
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from loggers import get_logger
from utils.paths.path_utils import MOVE_STAGING_PREFIX

logger = get_logger(__name__)
_move_publish_lock = threading.Lock()
_NO_HARDLINK_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EACCES,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EMLINK,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)


def copy_checked(src: Path, dst: Path) -> None:
    expected = src.stat().st_size
    shutil.copy2(src, dst)
    if dst.stat().st_size != expected:
        raise OSError(errno.EIO, "Incomplete model file copy")


def _identity(raw: str | os.PathLike) -> str:
    return os.path.normcase(os.path.realpath(os.path.expanduser(str(raw))))


def _reject_protected_or_invalid_target(
    src_target: Path, dst_parent: Path, protected: set[str]
) -> None:
    if src_target.is_symlink():
        raise HTTPException(
            status_code = 400,
            detail = "Cannot move a symbolic link alias; move the target model folder instead",
        )
    resolved = _identity(src_target)
    for root in protected:
        if resolved == root or root.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is a scanned folder itself and cannot be moved",
            )
    if _identity(src_target.parent) == _identity(dst_parent):
        raise HTTPException(status_code = 400, detail = "Model is already in that folder")
    if src_target.is_dir():
        dst_id = _identity(dst_parent)
        if dst_id == resolved or dst_id.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(status_code = 400, detail = "Cannot move a model into itself")


def _prune_empty_parents(start_parent: Path, protected: set[str]) -> None:
    try:
        parent = Path(os.path.realpath(start_parent))
    except OSError:
        return
    while _identity(parent) not in protected and parent != parent.parent:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _is_dir_if_present(path: Path) -> bool:
    # Path.is_dir() suppresses even permission and I/O errors on Python 3.14.
    try:
        return stat.S_ISDIR(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _publish_file_no_replace(src_file: Path, dst_file: Path) -> None:
    conflict_detail = f"A file named '{dst_file.name}' already exists in the destination"
    if src_file.is_symlink():
        with _move_publish_lock:
            if dst_file.exists() or dst_file.is_symlink():
                raise HTTPException(status_code = 409, detail = conflict_detail)
            os.rename(src_file, dst_file)
        return
    try:
        os.link(src_file, dst_file)
    except FileExistsError:
        raise HTTPException(status_code = 409, detail = conflict_detail)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            raise
        if exc.errno in _NO_HARDLINK_ERRNOS:
            with _move_publish_lock:
                if dst_file.exists() or dst_file.is_symlink():
                    raise HTTPException(status_code = 409, detail = conflict_detail)
                os.rename(src_file, dst_file)
            return
        raise
    try:
        src_file.unlink()
    except OSError:
        dst_file.unlink(missing_ok = True)
        raise


def _publish_dir_no_replace(src_dir: Path, dst_dir: Path) -> None:
    conflict_detail = f"A model folder named '{dst_dir.name}' already exists in the destination"
    with _move_publish_lock:
        if dst_dir.exists() or dst_dir.is_symlink():
            raise HTTPException(status_code = 409, detail = conflict_detail)
        try:
            os.rename(src_dir, dst_dir)
        except FileExistsError:
            raise HTTPException(status_code = 409, detail = conflict_detail)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
                raise HTTPException(status_code = 409, detail = conflict_detail)
            raise


def _rebased_symlink_target(
    src_link: Path, src_real: Path, dst_link: Path, dst_root: Path
) -> tuple[str, Path]:
    raw_target = os.readlink(src_link)
    link_parent_real = Path(os.path.realpath(src_link.parent))
    resolved = Path(
        os.path.normpath(
            raw_target
            if os.path.isabs(raw_target)
            else os.path.join(str(link_parent_real), raw_target)
        )
    )
    if resolved == src_real or resolved.is_relative_to(src_real):
        rel_inside = resolved.relative_to(src_real)
        new_dst_target = dst_root / rel_inside
        return os.path.relpath(new_dst_target, dst_link.parent), resolved
    if os.path.isabs(raw_target):
        return raw_target, resolved
    return str(resolved), resolved


def _copy_dir_rebasing_symlinks(
    src_dir: Path,
    dst_dir: Path,
    *,
    src_root: Optional[Path] = None,
    dst_root: Optional[Path] = None,
) -> None:
    src_real = src_root or src_dir.resolve()
    target_root = dst_root or dst_dir
    dst_dir.mkdir(mode = 0o700, parents = True, exist_ok = False)
    directory_metadata = []

    def _copy_symlink(src_entry: Path, dst_entry: Path) -> None:
        rebased_target, resolved = _rebased_symlink_target(
            src_entry, src_real, dst_entry, target_root
        )
        is_dir = False
        try:
            is_dir = resolved.is_dir() or src_entry.is_dir()
        except OSError:
            is_dir = False
        try:
            os.symlink(rebased_target, dst_entry, target_is_directory = is_dir)
        except OSError:
            if resolved.is_file():
                copy_checked(resolved, dst_entry)
            else:
                raise HTTPException(
                    status_code = 400,
                    detail = "Destination folder does not support symbolic links required by this model directory",
                )

    for root, dirs, files in os.walk(src_dir, onerror = _raise_walk_error, followlinks = False):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_dir)
        dst_root_dir = dst_dir / rel_root
        directory_metadata.append((root_path, dst_root_dir))

        next_dirs: list[str] = []
        for dname in dirs:
            src_sub = root_path / dname
            dst_sub = dst_root_dir / dname
            if src_sub.is_symlink():
                _copy_symlink(src_sub, dst_sub)
            else:
                dst_sub.mkdir(parents = True, exist_ok = True)
                next_dirs.append(dname)
        dirs[:] = next_dirs

        for fname in files:
            src_file = root_path / fname
            dst_file = dst_root_dir / fname
            if src_file.is_symlink():
                _copy_symlink(src_file, dst_file)
            else:
                copy_checked(src_file, dst_file)

    for source, dest in reversed(directory_metadata):
        shutil.copystat(source, dest)


def _collect_dir_symlink_rewrites(
    src_dir: Path, dst_dir: Path
) -> list[tuple[Path, str, str, bool]]:
    src_real = src_dir.resolve()
    rewrites: list[tuple[Path, str, str, bool]] = []
    for root, dirs, files in os.walk(src_dir, onerror = _raise_walk_error, followlinks = False):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_dir)
        dst_root_dir = dst_dir / rel_root
        next_dirs: list[str] = []
        for dname in dirs:
            src_sub = root_path / dname
            if src_sub.is_symlink():
                original_target = os.readlink(src_sub)
                rebased, resolved = _rebased_symlink_target(
                    src_sub, src_real, dst_root_dir / dname, dst_dir
                )
                if rebased != original_target:
                    is_dir = False
                    try:
                        is_dir = resolved.is_dir() or src_sub.is_dir()
                    except OSError:
                        is_dir = False
                    rewrites.append((dst_root_dir / dname, original_target, rebased, is_dir))
            else:
                next_dirs.append(dname)
        dirs[:] = next_dirs
        for fname in files:
            src_file = root_path / fname
            if src_file.is_symlink():
                original_target = os.readlink(src_file)
                rebased, resolved = _rebased_symlink_target(
                    src_file, src_real, dst_root_dir / fname, dst_dir
                )
                if rebased != original_target:
                    is_dir = False
                    try:
                        is_dir = resolved.is_dir() or src_file.is_dir()
                    except OSError:
                        is_dir = False
                    rewrites.append((dst_root_dir / fname, original_target, rebased, is_dir))
    return rewrites


def _preflight_dir_symlink_rewrites(
    probe_parent: Path, rewrites: list[tuple[Path, str, str, bool]]
) -> None:
    if not rewrites:
        return
    seen_kinds: dict[bool, str] = {}
    for _dst_link, _orig_target, rebased_target, is_dir in rewrites:
        seen_kinds.setdefault(is_dir, rebased_target)
    for is_dir, target_hint in seen_kinds.items():
        probe = probe_parent / f"{MOVE_STAGING_PREFIX}symlink-probe-{secrets.token_hex(6)}"
        try:
            os.symlink(target_hint, probe, target_is_directory = is_dir)
        except OSError:
            raise HTTPException(
                status_code = 400,
                detail = "Destination folder does not support symbolic links required by this model directory",
            )
        finally:
            probe.unlink(missing_ok = True)


def _replace_symlink(link_path: Path, target: str, is_dir: bool) -> None:
    tmp_link = link_path.parent / f"{MOVE_STAGING_PREFIX}link-{secrets.token_hex(6)}"
    try:
        os.symlink(target, tmp_link, target_is_directory = is_dir)
    except BaseException:
        tmp_link.unlink(missing_ok = True)
        raise
    try:
        os.replace(tmp_link, link_path)
    except OSError:
        if is_dir:
            try:
                original = os.readlink(link_path)
                link_path.unlink()
                try:
                    os.rename(tmp_link, link_path)
                except BaseException:
                    os.symlink(original, link_path, target_is_directory = True)
                    raise
                return
            except BaseException:
                tmp_link.unlink(missing_ok = True)
                raise
        tmp_link.unlink(missing_ok = True)
        raise


def _preflight_leave_symlink(source_parent: Path, target_hint: Path, *, is_dir: bool) -> None:
    probe = source_parent / f".unsloth-symlink-probe-{secrets.token_hex(6)}"
    try:
        os.symlink(target_hint, probe, target_is_directory = is_dir)
    except OSError:
        raise HTTPException(
            status_code = 400,
            detail = "Cannot create compatibility symlinks in the original folder on this system or filesystem; disable 'Leave a symlink' to move the model",
        )
    finally:
        probe.unlink(missing_ok = True)


def _stage_dir_blocking(src_target: Path, dst_parent: Path) -> Path:
    if not src_target.exists() and not src_target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    staging = dst_parent / f"{MOVE_STAGING_PREFIX}{src_target.name}-{secrets.token_hex(6)}"
    try:
        _copy_dir_rebasing_symlinks(src_target, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors = True)
        raise
    return staging


def _stage_files_blocking(
    pairs: tuple[tuple[Path, Path], ...], dst_parent: Path
) -> list[tuple[Path, Path, Path]]:
    staged: list[tuple[Path, Path, Path]] = []
    try:
        for src_file, dst_file in pairs:
            if not src_file.exists() and not src_file.is_symlink():
                raise HTTPException(status_code = 404, detail = "Model not found on device")
            # copy2 applies the source mode only after writing the payload.
            fd, temp_path = tempfile.mkstemp(prefix = MOVE_STAGING_PREFIX, dir = dst_parent)
            staging_file = Path(temp_path)
            staged.append((src_file, staging_file, dst_file))
            os.close(fd)
            copy_checked(src_file, staging_file)
    except BaseException:
        for _src_file, staging_file, _dst_file in staged:
            staging_file.unlink(missing_ok = True)
        raise
    return staged
