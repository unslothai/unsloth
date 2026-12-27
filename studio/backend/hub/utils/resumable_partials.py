# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import errno
import os
import stat
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

LAST_STOCK_RESUMABLE_VERSION = (1, 17)
# Newest huggingface_hub major whose internals were checked.
MAX_SUPPORTED_MAJOR = 2

# flock contention only; ENOLCK / EOPNOTSUPP mean this filesystem cannot lock.
_CONTENDED = frozenset({errno.EWOULDBLOCK, errno.EAGAIN})

_ON_WINDOWS = os.name == "nt"

# Allowlist: FUSE mounts may answer flock locally under any name.
_LOCAL_FSTYPES = frozenset(
    {
        "bcachefs",
        "btrfs",
        "ext2",
        "ext3",
        "ext4",
        "f2fs",
        "jfs",
        "nilfs2",
        "reiser4",
        "reiserfs",
        "xfs",
        "zfs",
        "fuseblk",
        "overlay",
        "overlayfs",
        "ramfs",
        "tmpfs",
        "exfat",
        "fat",
        "fat32",
        "msdos",
        "vfat",
        "apfs",
        "hfs",
        "hfsplus",
        "ufs",
        "ntfs",
        "ntfs3",
        "refs",
    }
)


def _hub_version() -> tuple[int, ...]:
    try:
        from huggingface_hub import __version__ as raw
    except Exception as exc:  # noqa: BLE001 - an unimportable hub is not ours to diagnose
        logger.debug("resumable partials: huggingface_hub unreadable (%s)", exc)
        return ()
    parts: list[int] = []
    for chunk in str(raw).split(".")[:2]:
        digits = ""
        for char in chunk:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            return ()
        parts.append(int(digits))
    return tuple(parts)


def _probe_dir(hub_cache: Optional[Path | str] = None) -> Optional[Path]:
    root = None
    if hub_cache is not None:
        root = Path(hub_cache)
    else:
        try:
            from utils.hf_cache_settings import active_hf_hub_cache
            root = Path(active_hf_hub_cache())
        except Exception as exc:  # noqa: BLE001 - outside Unsloth, use the library's own view
            logger.debug("resumable partials: no Unsloth cache setting (%s)", exc)
    if root is None:
        try:
            from huggingface_hub import constants
            root = Path(constants.HF_HUB_CACHE)
        except Exception as exc:  # noqa: BLE001 - an unreadable cache is not a lock guarantee
            logger.debug("resumable partials: no hub cache to probe (%s)", exc)
            return None
    if hub_cache is not None:
        # Never create a named root: that would resurrect a cache the user detached.
        return root if root.is_dir() else None
    try:
        root.mkdir(parents = True, exist_ok = True)
        return root
    except Exception as exc:  # noqa: BLE001 - an unwritable cache is not a lock guarantee
        logger.debug("resumable partials: hub cache not writable (%s)", exc)
        return None


def _mounts() -> list[tuple[str, str]]:
    import psutil

    # On Windows, all=True can block on unreachable mapped drives.
    return [
        (part.mountpoint, part.fstype or "") for part in psutil.disk_partitions(all = not _ON_WINDOWS)
    ]


class _ProbeUnavailable(Exception):
    """A probe that could not run must not be cached."""


def _device_at(directory: str) -> int:
    try:
        return os.stat(directory).st_dev
    except OSError as exc:
        raise _ProbeUnavailable(f"cannot stat {directory}: {exc}") from exc


def _filesystem_is_local(directory: str) -> bool:
    return _filesystem_is_local_on(directory, _device_at(directory))


@lru_cache(maxsize = 8)
def _filesystem_is_local_on(directory: str, device: int) -> bool:
    """NFS with local_lock=flock keeps locks client-local."""
    path = Path(directory).resolve()
    if str(path).startswith("\\\\") or str(path).startswith("//"):
        return False
    try:
        table = _mounts()
    except Exception as exc:  # noqa: BLE001 - unreadable now does not mean unreadable next time
        raise _ProbeUnavailable(f"could not read the mount table: {exc}") from exc
    best, fstype = "", None
    for mount, kind in table:
        if str(path) == mount or str(path).startswith(mount.rstrip(os.sep) + os.sep):
            if len(mount) >= len(best):
                best, fstype = mount, kind.lower()
    if fstype is None:
        logger.debug("resumable partials: no mount found for %s", path)
        return False
    if fstype not in _LOCAL_FSTYPES:
        logger.info(
            "Download partials stay unresumable: %s is on %s, which is not a filesystem this host "
            "can prove it locks alone.",
            path,
            fstype or "an unnamed type",
        )
        return False
    return True


def _nonblocking_lock():
    try:
        import fcntl
    except ImportError:
        import msvcrt
        return lambda fd: msvcrt.locking(fd, msvcrt.LK_NBLCK, 1), frozenset({errno.EACCES})
    return lambda fd: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB), _CONTENDED


def _lock_is_honoured_at(directory: str) -> bool:
    return _lock_is_honoured_on(directory, _device_at(directory))


@lru_cache(maxsize = 8)
def _lock_is_honoured_on(directory: str, device: int) -> bool:
    # Random name: a predictable one allows a symlink attack in a shared cache.
    try:
        handle, name = tempfile.mkstemp(dir = directory, prefix = ".unsloth-flock-probe.")
    except Exception as exc:  # noqa: BLE001 - nowhere to probe now is not nowhere to probe later
        raise _ProbeUnavailable(f"could not create the probe in {directory}: {exc}") from exc
    second = None
    try:
        lock, contended = _nonblocking_lock()
        lock(handle)
        second = os.open(name, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
        try:
            lock(second)
        except OSError as exc:
            if exc.errno in contended:
                return True
            logger.info(
                "Download partials stay unresumable: locking %s answered %s rather than "
                "contention.",
                directory,
                errno.errorcode.get(exc.errno, exc.errno),
            )
            return False
        logger.info(
            "Download partials stay unresumable: %s grants the same lock twice, so a shared "
            "partial could be written by two processes at once.",
            directory,
        )
        return False
    except Exception as exc:  # noqa: BLE001 - same, an unprovable lock is not a working one
        logger.debug("resumable partials: lock probe failed (%s)", exc)
        return False
    finally:
        for fd in (second, handle):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        try:
            os.unlink(name)
        except OSError:
            pass


def _exclusion_is_provable(hub_cache: Optional[Path | str] = None) -> bool:
    directory = _probe_dir(hub_cache)
    if directory is None:
        return False
    return _filesystem_is_local(str(directory)) and _lock_is_honoured_at(str(directory))


def _hub_is_patchable() -> bool:
    try:
        from huggingface_hub import file_download
    except Exception:  # noqa: BLE001
        return False
    needed = ("_download_to_tmp_and_move", "http_get", "_chmod_and_move", "_check_disk_space")
    return all(hasattr(file_download, name) for name in needed)


def can_restore_partials(hub_cache: Optional[Path | str] = None) -> bool:
    version = _hub_version()
    if not version or version <= LAST_STOCK_RESUMABLE_VERSION or version[0] > MAX_SUPPORTED_MAJOR:
        return False
    return _hub_is_patchable() and _exclusion_is_provable(hub_cache)


def _objection_to(descriptor: int) -> Optional[str]:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):
        return "not a regular file"
    if info.st_nlink > 1:
        return "hard linked from elsewhere"
    euid = getattr(os, "geteuid", None)
    if euid is None:
        if os.name == "nt":
            try:
                owned = _owned_by_this_account(descriptor)
            except Exception:  # noqa: BLE001 - an owner that cannot be read is not ours
                owned = False
            return None if owned else "owned by another user"
        return "on a platform where ownership cannot be established"
    if info.st_uid != euid():
        return "owned by another user"
    return None


def _owned_by_this_account(descriptor: int) -> bool:
    # os.fstat reports st_uid 0 on Windows, so read the owner SID off the handle.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error = True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION, TOKEN_QUERY = 1, 1, 0x0008
    TOKEN_USER, TOKEN_OWNER = 1, 4

    owner, security = ctypes.c_void_p(), ctypes.c_void_p()
    if advapi32.GetSecurityInfo(
        wintypes.HANDLE(msvcrt.get_osfhandle(descriptor)),
        SE_FILE_OBJECT,
        OWNER_SECURITY_INFORMATION,
        ctypes.byref(owner),
        None,
        None,
        None,
        ctypes.byref(security),
    ):
        return False
    token = wintypes.HANDLE()
    try:
        process = wintypes.HANDLE(kernel32.GetCurrentProcess())
        if not advapi32.OpenProcessToken(process, TOKEN_QUERY, ctypes.byref(token)):
            return False
        # An elevated administrator's new files are owned by the token owner.
        for token_class in (TOKEN_USER, TOKEN_OWNER):
            size = wintypes.DWORD()
            advapi32.GetTokenInformation(token, token_class, None, 0, ctypes.byref(size))
            info = ctypes.create_string_buffer(size.value)
            if advapi32.GetTokenInformation(
                token, token_class, info, size, ctypes.byref(size)
            ) and advapi32.EqualSid(owner, ctypes.c_void_p.from_buffer(info)):
                return True
        return False
    finally:
        if token:
            kernel32.CloseHandle(token)
        kernel32.LocalFree(security)


def _still_the_written_file(path: Path, written: os.stat_result) -> bool:
    try:
        current = os.lstat(path)
    except OSError as exc:
        logger.warning("resumable partials: the partial at %s vanished (%s)", path, exc)
        return False
    return (current.st_dev, current.st_ino) == (written.st_dev, written.st_ino)


def _open_stable_partial(path: Path) -> Optional[Any]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | nofollow | getattr(os, "O_BINARY", 0)
    for last_attempt in (False, True):
        objection = None
        if not nofollow:
            try:
                if stat.S_ISLNK(os.lstat(path).st_mode):
                    objection = "a symlink"
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.debug("resumable partials: cannot stat %s (%s)", path, exc)
                return None
        if objection is None:
            try:
                descriptor = os.open(path, flags, 0o600)
            except OSError as exc:
                # ELOOP, or EMLINK on some BSDs: O_NOFOLLOW refused a symlink.
                if exc.errno in (errno.ELOOP, errno.EMLINK):
                    objection = "a symlink"
                else:
                    # Do not raise: an unusable partial would fail every attempt at the blob.
                    logger.warning(
                        "Cannot open the download partial at %s (%s); leaving it alone and "
                        "letting the stock writer fetch the file.",
                        path,
                        exc,
                    )
                    return None
            else:
                objection = _objection_to(descriptor)
                # Without O_NOFOLLOW a swapped-in link is followed, so recheck the name.
                if (
                    objection is None
                    and not nofollow
                    and not _still_the_written_file(path, os.fstat(descriptor))
                ):
                    objection = "a symlink"
                if objection is None:
                    return os.fdopen(descriptor, "ab")
                os.close(descriptor)
        if last_attempt:
            return None
        logger.warning("Discarding the download partial at %s: it is %s.", path, objection)
        try:
            os.unlink(path)
        except OSError as exc:
            logger.warning("Could not remove it (%s); leaving the resume to the stock writer.", exc)
            return None
    return None


def restore_resumable_partials() -> bool:
    try:
        permitted = can_restore_partials()
    except _ProbeUnavailable as exc:
        # The worker calls this at import, so an escaping exception would kill the download.
        logger.debug("resumable partials: %s", exc)
        return False
    if not permitted:
        return False

    from huggingface_hub import file_download

    stock = file_download._download_to_tmp_and_move
    if getattr(stock, "_unsloth_resumable", False):
        return True

    def _download_to_tmp_and_move(
        incomplete_path: Path,
        destination_path: Path,
        url_to_download: str,
        headers: dict,
        expected_size: Optional[int],
        filename: str,
        force_download: bool = False,
        xet_file_data: Any = None,
        **kwargs: Any,
    ) -> None:
        if destination_path.exists() and not force_download:
            return

        # XET repos use HTTP when hf_xet is unavailable, so test whether XET will run.
        uses_xet = xet_file_data is not None and file_download.is_xet_available()
        if force_download or uses_xet:
            return stock(
                incomplete_path = incomplete_path,
                destination_path = destination_path,
                url_to_download = url_to_download,
                headers = headers,
                expected_size = expected_size,
                filename = filename,
                force_download = force_download,
                xet_file_data = xet_file_data,
                **kwargs,
            )

        opened = _open_stable_partial(incomplete_path)
        if opened is None:
            return stock(
                incomplete_path = incomplete_path,
                destination_path = destination_path,
                url_to_download = url_to_download,
                headers = headers,
                expected_size = expected_size,
                filename = filename,
                force_download = force_download,
                xet_file_data = xet_file_data,
                **kwargs,
            )
        written = os.fstat(opened.fileno())
        with opened as handle:
            resume_size = handle.tell()
            if expected_size is not None and resume_size > expected_size:
                # Restart an oversized partial: a Range past the end answers 416 on every retry.
                logger.warning(
                    "Restarting '%s': the partial holds %s bytes but the file is %s.",
                    filename,
                    resume_size,
                    expected_size,
                )
                handle.seek(0)
                handle.truncate()
                resume_size = 0
            if expected_size is not None:
                file_download._check_disk_space(expected_size, incomplete_path.parent)
                file_download._check_disk_space(expected_size, destination_path.parent)
            if resume_size:
                logger.info(
                    "Resuming '%s' from %s of %s bytes",
                    filename,
                    resume_size,
                    expected_size,
                )
            file_download.http_get(
                url_to_download,
                handle,
                resume_size = resume_size,
                headers = headers,
                expected_size = expected_size,
                tqdm_class = kwargs.get("tqdm_class"),
            )
        # _chmod_and_move re-resolves the name, so recheck it before publishing.
        if not _still_the_written_file(incomplete_path, written):
            logger.warning(
                "Not publishing '%s': the partial at %s was replaced while it was being written.",
                filename,
                incomplete_path,
            )
            return
        file_download._chmod_and_move(incomplete_path, destination_path)

    _download_to_tmp_and_move._unsloth_resumable = True
    _download_to_tmp_and_move._unsloth_stock = stock
    file_download._download_to_tmp_and_move = _download_to_tmp_and_move
    logger.info("Restored resumable HTTP partials for huggingface_hub %s", _hub_version())
    return True


def invalidate_probe_cache() -> None:
    for probe in (_lock_is_honoured_on, _filesystem_is_local_on):
        clear = getattr(probe, "cache_clear", None)
        if clear is not None:
            clear()


def reset_probe_cache_for_tests() -> None:
    invalidate_probe_cache()
