# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One copy on disk for a file that several models contain, where huggingface_hub cannot make symlinks.

With symlinks it shares such files by itself. Without them (Windows, Developer Mode off) every model
of a family brought its own copy of the same text encoder."""

from __future__ import annotations

import contextlib
import os
import re
import stat
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence

from hub.utils import snapshot_reuse
from hub.utils.snapshot_reuse import digest_kind
from loggers import get_logger

logger = get_logger(__name__)

# Below this the questions to the Hub cost more than the file.
MIN_BYTES = 1024 * 1024
# The first blocks may come from RAM or wait for a sleeping disk.
_SPEED_AFTER_SECONDS = 3.0
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# (repo_id, commit, paths) -> checksums the Hub names for them.
Checksums = Callable[[str, str, Sequence[str]], Mapping[str, str]]
# (path) -> the checksum of the file this user may download, or an exception.
Allowed = Callable[[str], Optional[str]]


class Copy(NamedTuple):
    path: Path
    repo_id: str
    commit: str
    name: str


def _hub_caches(root: Path) -> list[Path]:
    """Folders on another drive cannot be linked and are not touched: that drive may not answer."""
    caches = [root]
    if os.name == "nt":
        from utils.hf_cache_settings import known_hf_hub_cache_candidates
        drive = os.path.splitdrive(root)[0].lower()
        caches += [
            c for c in known_hf_hub_cache_candidates() if os.path.splitdrive(c)[0].lower() == drive
        ]
    return list({os.path.normcase(os.path.abspath(c)): Path(c) for c in caches}.values())


def _files(folder: str, prefix: str = "") -> Iterator[tuple[os.DirEntry, str]]:
    """Plain files only: a symlink or a junction leads out of the snapshot."""
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for entry in entries:
        name = f"{prefix}{entry.name}"
        if entry.is_file(follow_symlinks = False):
            yield entry, name
        elif entry.is_dir(follow_symlinks = False) and not (
            getattr(entry.stat(follow_symlinks = False), "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            yield from _files(entry.path, f"{name}/")


def copies_by_size(hub_caches: Iterable[Path], sizes: set[int]) -> dict[int, list[Copy]]:
    found: dict[int, list[Copy]] = {}
    for hub_cache in hub_caches:
        for repo in hub_cache.glob("models--*"):
            for snapshot in (repo / "snapshots").glob("*"):
                if not _COMMIT.match(snapshot.name):
                    continue
                for entry, name in _files(str(snapshot)):
                    size = entry.stat(follow_symlinks = False).st_size
                    if size in sizes:
                        repo_id = repo.name.removeprefix("models--").replace("--", "/")
                        copy = Copy(Path(entry.path), repo_id, snapshot.name, name)
                        found.setdefault(size, []).append(copy)
    return found


def named_checksums(copies: Sequence[Copy], ask: Checksums) -> dict[Copy, str]:
    """What the Hub says these files are. It only narrows what is read: the file itself is the proof."""
    keys = {copy: f"hub|{copy.repo_id}|{copy.commit}|{copy.name}" for copy in copies}
    known = snapshot_reuse._load_digest_cache()
    unknown: dict[tuple[str, str], list[Copy]] = {}
    for copy, key in keys.items():
        if key not in known:
            unknown.setdefault((copy.repo_id, copy.commit), []).append(copy)
    learned: dict[str, str] = {}
    for (repo_id, commit), group in unknown.items():
        try:
            answer = ask(repo_id, commit, sorted(copy.name for copy in group))
        except Exception as exc:  # noqa: BLE001 - offline, private or gone: that model is not used
            logger.debug("no checksums for %s: %s", repo_id, exc)
            continue
        for copy in group:
            digest = answer.get(copy.name)
            learned[keys[copy]] = digest if digest_kind(digest) == "sha256" else ""
    snapshot_reuse._remember_digests(learned)
    known = {**known, **learned}
    return {copy: known[key] for copy, key in keys.items() if known.get(key)}


def _windows_protection(path: Path) -> tuple[str, str]:
    """(owner, access list) as Windows writes them."""
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error = True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        *[ctypes.c_void_p] * 4,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    to_text = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    to_text.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    to_text.restype = wintypes.BOOL
    descriptor, text = ctypes.c_void_p(), ctypes.c_void_p()
    # SE_FILE_OBJECT = 1; OWNER = 1 | DACL = 4
    status = advapi32.GetNamedSecurityInfoW(
        str(path), 1, 5, None, None, None, None, ctypes.byref(descriptor)
    )
    if status:
        raise OSError(status, f"no access list for {path}")
    try:
        if not to_text(descriptor, 1, 5, ctypes.byref(text), None):
            raise OSError(ctypes.get_last_error(), f"no access list for {path}")
        try:
            owner, _, access = ctypes.wstring_at(text).partition("D:")
        finally:
            kernel32.LocalFree(text)
    finally:
        kernel32.LocalFree(descriptor)
    return owner.removeprefix("O:"), access


def _entries(access: str) -> set[tuple[str, ...]]:
    # Whether an entry is inherited (ID) does not change who may write.
    entries = (entry.split(";") for entry in re.findall(r"\(([^)]*)\)", access))
    return {(entry[0], entry[1].replace("ID", ""), *entry[2:]) for entry in entries}


def as_protected_as_a_download(path: Path, folder: Path) -> bool:
    """A link keeps the owner and the access rights of the file. They must be those a new file gets here."""
    probe = folder / f".rights-{uuid.uuid4().hex[:8]}"
    probe.touch()
    try:
        if os.name != "nt":
            have, new = os.stat(path), os.stat(probe)
            return have.st_uid == new.st_uid and not have.st_mode & ~new.st_mode & 0o022
        (owner, access), (own, fresh) = _windows_protection(path), _windows_protection(probe)
        # An elevated start leaves files of the Administrators or the system.
        return owner in (own, "BA", "SY") and _entries(access) == _entries(fresh)
    finally:
        probe.unlink()


def _can_link(path: Path, folder: Path) -> bool:
    """Tried before a long read: exFAT and most network drives have no hard links."""
    probe = folder / f".link-{uuid.uuid4().hex[:8]}"
    try:
        os.link(path, probe)
        probe.unlink()
        return True
    except OSError:
        return False


def _keep(path: Path, keys: Iterable[str], digest: str) -> None:
    """Flushed first: a load trusts a kept checksum, also after a power cut."""
    with contextlib.suppress(OSError):
        snapshot_reuse._flush(path)
        snapshot_reuse._remember_digests(dict.fromkeys(keys, digest))


def _proven(
    path: Path, digest: str, speed: Optional[float], on_read: Callable[[int], None]
) -> Optional[os.stat_result]:
    """The stat of a file whose own bytes have this checksum. Read once: the result is kept for this file."""
    before = os.stat(path)
    key = snapshot_reuse._digest_cache_key(path, "sha256", before)
    known = snapshot_reuse._load_digest_cache().get(key)
    if known is None:
        began, seen = time.monotonic(), 0

        def progress(done: int, _total: int) -> None:
            nonlocal seen
            on_read(done - seen)
            seen = done

        def slower_than_the_download() -> bool:
            took = time.monotonic() - began
            return bool(speed) and took > _SPEED_AFTER_SECONDS and 0 < seen < took * speed

        known = snapshot_reuse.file_digest(path, "sha256", slower_than_the_download, progress)
        if snapshot_reuse._digest_cache_key(path, "sha256", os.stat(path)) != key:
            return None
        _keep(path, [key], known)
    return before if known == digest else None


def _link(path: Path, target: Path, digest: str, proven: os.stat_result) -> bool:
    """Never over a file that is there, and only the very file that was read."""
    try:
        os.link(path, target)
    except OSError as exc:
        logger.info("could not link %s to %s: %s", path, target, exc)
        return False
    now = os.stat(target)
    if (now.st_ino, now.st_size, now.st_mtime_ns) != (
        proven.st_ino,
        proven.st_size,
        proven.st_mtime_ns,
    ):
        target.unlink()
        return False
    # Under its new name too, and on Linux a link also changes the ctime in the key.
    keys = (snapshot_reuse._digest_cache_key(p, "sha256", now) for p in (path, target))
    _keep(target, keys, digest)
    return True


def link_files_of_other_models(
    repo_id: str,
    commit: str,
    expected_files: Sequence,
    *,
    ask: Checksums,
    allowed: Allowed,
    protected: frozenset[str] = frozenset(),
    speed: Optional[float] = None,
    on_read: Callable[[int], None] = lambda _n: None,
) -> list[tuple[str, str, int]]:
    """(path, model it came from, bytes) of each file taken from another model. Never raises: the rest is downloaded.

    on_read gets the bytes read since its last call, and 0 when a file is done."""
    linked: list[tuple[str, str, int]] = []
    try:
        from huggingface_hub.file_download import are_symlinks_supported
        from hub.utils.download_manifest import expected_path_is_safe
        from hub.utils.hf_cache_state import blob_download_lock_held
        from utils.paths.path_utils import file_contents_available_locally

        repo_dir = snapshot_reuse.repo_cache_dir("model", repo_id)
        snapshot = repo_dir / "snapshots" / commit
        wanted = {
            item.path: item
            for item in expected_files
            if expected_path_is_safe(item.path)
            and int(item.size or 0) >= MIN_BYTES
            and digest_kind(item.sha256) == "sha256"
            and item.sha256 not in protected
            and snapshot_reuse._needs_reuse(repo_dir, snapshot / item.path, item.sha256)
        }
        if not wanted or are_symlinks_supported(repo_dir.parent):
            return linked
        copies = copies_by_size(_hub_caches(repo_dir.parent), {i.size for i in wanted.values()})
        named = named_checksums([copy for group in copies.values() for copy in group], ask)
        for path, item in wanted.items():
            same = [copy for copy in copies.get(item.size, ()) if named.get(copy) == item.sha256]
            try:
                # A gated model stays gated: this user must be able to download this very file.
                if not same or allowed(path) != item.sha256:
                    continue
                folder = (snapshot / path).parent
                folder.mkdir(parents = True, exist_ok = True)
                for copy in same:
                    if (
                        not file_contents_available_locally(copy.path)
                        or not _can_link(copy.path, folder)
                        or not as_protected_as_a_download(copy.path, folder)
                    ):
                        continue
                    try:
                        proven = _proven(copy.path, item.sha256, speed, on_read)
                        if (
                            proven is None
                            or blob_download_lock_held(repo_dir, item.sha256)
                            or not _link(copy.path, snapshot / path, item.sha256, proven)
                        ):
                            continue
                    finally:
                        on_read(0)
                    linked.append((path, copy.repo_id, item.size))
                    snapshot_reuse._drop_superseded_partial(repo_dir, item.sha256, protected)
                    break
            except Exception as exc:  # noqa: BLE001 - this file is downloaded instead
                logger.info("%s of %s is downloaded: %s", path, repo_id, exc)
    except Exception as exc:  # noqa: BLE001 - an optimisation, never a failure
        logger.warning("no files are shared with %s: %s", repo_id, exc)
    return linked
