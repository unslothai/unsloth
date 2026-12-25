# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Filesystem primitives for staging, publishing and rebasing model trees."""

from __future__ import annotations

import ctypes
import errno
import functools
import os
import secrets
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from loggers import get_logger
from utils.paths.path_utils import MOVE_STAGING_PREFIX

logger = get_logger(__name__)
_NO_HARDLINK_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EACCES,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EMLINK,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)
# Windows maps ERROR_INVALID_FUNCTION (1), ERROR_NOT_SUPPORTED (50), and
# ERROR_TOO_MANY_LINKS (1142) / ERROR_PRIVILEGE_NOT_HELD (1314) via winerror.
_NO_HARDLINK_WINERRORS = frozenset({1, 50, 1142})
_NO_SYMLINK_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EACCES,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)
_NO_SYMLINK_WINERRORS = frozenset({1, 50, 1314})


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
    if _is_reparse_link(src_target):
        raise HTTPException(
            status_code = 400,
            detail = "Cannot move a symbolic link or junction alias; move the target model folder instead",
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


_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_RENAME_EXCL = 0x00000004
_NO_NOREPLACE_ERRNOS = frozenset(
    {
        errno.ENOSYS,
        errno.EOPNOTSUPP,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)


@functools.lru_cache(maxsize = 1)
def _posix_rename_no_replace_fn():
    try:
        libc = ctypes.CDLL(None, use_errno = True)
    except OSError:
        return None, None
    if sys.platform.startswith("linux"):
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_int
            return "linux", fn
    elif sys.platform == "darwin":
        fn = getattr(libc, "renamex_np", None)
        if fn is None:
            try:
                libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno = True)
                fn = getattr(libc, "renamex_np", None)
            except OSError:
                fn = None
        if fn is not None:
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            return "darwin", fn
    return None, None


def rename_no_replace(src: Path, dst: Path) -> None:
    """Atomically rename src to dst, failing with FileExistsError if dst already exists."""
    if os.name == "nt":
        # Windows MoveFileExW without MOVEFILE_REPLACE_EXISTING refuses to overwrite dst.
        os.rename(src, dst)
        return
    kind, fn = _posix_rename_no_replace_fn()
    if fn is None:
        raise OSError(
            errno.ENOSYS,
            "Atomic non-replacing rename is not supported on this platform",
            str(src),
            None,
            str(dst),
        )
    src_bytes = os.fsencode(src)
    dst_bytes = os.fsencode(dst)
    ctypes.set_errno(0)
    if kind == "linux":
        rc = fn(_AT_FDCWD, src_bytes, _AT_FDCWD, dst_bytes, _RENAME_NOREPLACE)
    else:
        rc = fn(src_bytes, dst_bytes, _RENAME_EXCL)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))


def _rename_no_replace_or_http(src: Path, dst: Path, conflict_detail: str) -> None:
    try:
        rename_no_replace(src, dst)
    except FileExistsError:
        raise HTTPException(status_code = 409, detail = conflict_detail)
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
            raise HTTPException(status_code = 409, detail = conflict_detail)
        if os.name != "nt" and exc.errno in _NO_NOREPLACE_ERRNOS:
            raise HTTPException(
                status_code = 400,
                detail = "Destination folder does not support atomic non-overwriting moves",
            ) from exc
        raise


def _publish_file_no_replace(src_file: Path, dst_file: Path) -> None:
    conflict_detail = f"A file named '{dst_file.name}' already exists in the destination"
    if _is_reparse_link(src_file):
        _rename_no_replace_or_http(src_file, dst_file, conflict_detail)
        return
    try:
        os.link(src_file, dst_file)
    except FileExistsError:
        raise HTTPException(status_code = 409, detail = conflict_detail)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            raise
        if (
            exc.errno in _NO_HARDLINK_ERRNOS
            or getattr(exc, "winerror", None) in _NO_HARDLINK_WINERRORS
        ):
            _rename_no_replace_or_http(src_file, dst_file, conflict_detail)
            return
        raise
    # Keep the original link until every file in the set has been published.


def _publish_dir_no_replace(src_dir: Path, dst_dir: Path) -> None:
    conflict_detail = f"A model folder named '{dst_dir.name}' already exists in the destination"
    _rename_no_replace_or_http(src_dir, dst_dir, conflict_detail)


def _rebased_symlink_target(
    src_link: Path, src_real: Path, dst_link: Path, dst_root: Path
) -> tuple[str, Path]:
    raw_target = os.readlink(src_link)
    link_parent_real = Path(os.path.realpath(src_link.parent))
    joined = (
        raw_target if os.path.isabs(raw_target) else os.path.join(str(link_parent_real), raw_target)
    )
    resolved = Path(os.path.realpath(joined))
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
            if _is_reparse_link(src_sub):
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
            if _is_reparse_link(src_sub):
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


_CHMOD_SKIP_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)


_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_reparse_link(path: Path | os.DirEntry) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction and isjunction(os.fspath(path)):
        return True
    try:
        st = path.stat(follow_symlinks = False) if isinstance(path, os.DirEntry) else os.lstat(path)
    except OSError:
        return False
    return getattr(st, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT


def _make_tree_writable_posix(root: Path) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, flags)
    try:

        def _walk(dir_fd: int) -> None:
            st = os.fstat(dir_fd)
            if (st.st_mode & 0o700) != 0o700:
                try:
                    os.fchmod(dir_fd, stat.S_IMODE(st.st_mode) | 0o700)
                except OSError as exc:
                    if exc.errno not in _CHMOD_SKIP_ERRNOS:
                        raise
            subdirs: list[str] = []
            with os.scandir(dir_fd) as it:
                for entry in it:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks = False):
                        subdirs.append(entry.name)
            for name in subdirs:
                try:
                    child_fd = os.open(name, flags, dir_fd = dir_fd)
                except OSError as exc:
                    if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                        continue
                    raise
                try:
                    _walk(child_fd)
                finally:
                    os.close(child_fd)

        _walk(root_fd)
    finally:
        os.close(root_fd)


def _make_tree_writable_path(root: Path) -> None:
    if _is_reparse_link(root):
        return
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            st = current.lstat()
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or _is_reparse_link(current):
            continue
        mode = stat.S_IMODE(st.st_mode)
        wanted = mode | (stat.S_IWRITE if os.name == "nt" else 0o700)
        if wanted != mode:
            try:
                os.chmod(current, wanted)
            except OSError:
                pass
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if _is_reparse_link(entry):
                        continue
                    if entry.is_dir(follow_symlinks = False):
                        stack.append(Path(entry.path))
                    elif os.name == "nt":
                        try:
                            est = entry.stat(follow_symlinks = False)
                        except OSError:
                            continue
                        if stat.S_ISREG(est.st_mode) and not (est.st_mode & stat.S_IWRITE):
                            try:
                                os.chmod(entry.path, stat.S_IMODE(est.st_mode) | stat.S_IWRITE)
                            except OSError:
                                pass
        except OSError:
            pass


def remove_tree(path: Path, *, ignore_errors: bool = False) -> None:
    """Remove a directory tree, making read-only entries writable without following symlinks."""
    if _is_reparse_link(path):
        if ignore_errors:
            return
        raise OSError(errno.ELOOP, "Refusing to remove symbolic link as a directory tree")
    try:
        if (
            os.name != "nt"
            and os.scandir in os.supports_fd
            and os.open in os.supports_dir_fd
            and hasattr(os, "fchmod")
            and hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
        ):
            _make_tree_writable_posix(path)
        else:
            _make_tree_writable_path(path)
    except FileNotFoundError:
        if ignore_errors:
            return
        raise
    except OSError:
        if not ignore_errors:
            raise
    shutil.rmtree(path, ignore_errors = ignore_errors)


def _stage_dir_blocking(src_target: Path, dst_parent: Path) -> Path:
    if not src_target.exists() and not _is_reparse_link(src_target):
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    staging = dst_parent / f"{MOVE_STAGING_PREFIX}{src_target.name}-{secrets.token_hex(6)}"
    try:
        _copy_dir_rebasing_symlinks(src_target, staging)
    except BaseException:
        remove_tree(staging, ignore_errors = True)
        raise
    return staging


def _stage_files_blocking(
    pairs: tuple[tuple[Path, Path], ...], dst_parent: Path
) -> list[tuple[Path, Path, Path]]:
    staged: list[tuple[Path, Path, Path]] = []
    try:
        for src_file, dst_file in pairs:
            if not src_file.exists() and not _is_reparse_link(src_file):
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
