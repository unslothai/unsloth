# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One copy on disk of a file several models contain, where huggingface_hub cannot make symlinks (Windows)."""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
import stat
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence, TypeVar

from hub.utils import snapshot_reuse
from hub.utils.snapshot_reuse import digest_kind
from loggers import get_logger

logger = get_logger(__name__)
_T = TypeVar("_T")

MIN_BYTES = 1024 * 1024
_SPEED_AFTER_SECONDS = 3.0
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

Checksums = Callable[[str, str, Sequence[str]], Mapping[str, str]]
Allowed = Callable[[str], Optional[str]]


class HubFile(NamedTuple):
    size: int
    sha256: str
    # None: the Hub was not asked. Empty: not stored as Xet.
    xet_hash: Optional[str] = None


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


def copies_by_size(
    hub_caches: Iterable[Path], sizes: Optional[set[int]] = None
) -> dict[int, list[Copy]]:
    """Without sizes every file that is worth sharing."""
    found: dict[int, list[Copy]] = {}
    for hub_cache in hub_caches:
        for repo in hub_cache.glob("models--*"):
            for snapshot in (repo / "snapshots").glob("*"):
                if not _COMMIT.match(snapshot.name):
                    continue
                for entry, name in _files(str(snapshot)):
                    size = entry.stat(follow_symlinks = False).st_size
                    if size in sizes if sizes is not None else size >= MIN_BYTES:
                        repo_id = repo.name.removeprefix("models--").replace("--", "/")
                        copy = Copy(Path(entry.path), repo_id, snapshot.name, name)
                        found.setdefault(size, []).append(copy)
    return found


def named_checksums(copies: Sequence[Copy], ask: Checksums) -> dict[Copy, str]:
    """The Hub's checksums only narrow what is read: the file's own hash is the proof."""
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("no checksums for %s: %s", repo_id, exc)
            continue
        for copy in group:
            digest = answer.get(copy.name)
            learned[keys[copy]] = digest if digest_kind(digest) == "sha256" else ""
    snapshot_reuse._remember_digests(learned)
    known = {**known, **learned}
    return {copy: known[key] for copy, key in keys.items() if known.get(key)}


def _windows_protection(path: Path) -> tuple[str, str]:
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
    entries = (entry.split(";") for entry in re.findall(r"\(([^)]*)\)", access))
    return {(entry[0], entry[1].replace("ID", ""), *entry[2:]) for entry in entries}


def as_protected_as_a_download(path: Path, folder: Path) -> bool:
    """A hard link keeps the file's owner and access rights, so they must be those a new file gets here."""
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
    probe = folder / f".link-{uuid.uuid4().hex[:8]}"
    try:
        os.link(path, probe)
        probe.unlink()
        return True
    except OSError:
        return False


def _proven(
    path: Path, digest: str, speed: Optional[float], on_read: Callable[[int], None]
) -> Optional[os.stat_result]:
    """Stat of a file whose own bytes have this checksum; a cached checksum does not prove today's bytes."""
    before = os.stat(path)
    began, seen = time.monotonic(), 0

    def progress(done: int, _total: int) -> None:
        nonlocal seen
        on_read(done - seen)
        seen = done

    def slower_than_the_download() -> bool:
        took = time.monotonic() - began
        return bool(speed) and took > _SPEED_AFTER_SECONDS and 0 < seen < took * speed

    found = snapshot_reuse.file_digest(path, "sha256", slower_than_the_download, progress)
    key = snapshot_reuse._digest_cache_key
    if found != digest or key(path, "sha256", os.stat(path)) != key(path, "sha256", before):
        return None
    return before


def _link(path: Path, target: Path, digest: str, proven: os.stat_result) -> bool:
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
    # Flush first: a load trusts a cached checksum, also after a power cut.
    with contextlib.suppress(OSError):
        snapshot_reuse._flush(target)
        keys = (snapshot_reuse._digest_cache_key(p, "sha256", now) for p in (path, target))
        snapshot_reuse._remember_digests(dict.fromkeys(keys, digest))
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
    """(path, source model, bytes) per file taken from another model. Never raises; on_read(0) ends each copy."""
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
            except Exception as exc:  # noqa: BLE001
                logger.info("%s of %s is downloaded: %s", path, repo_id, exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("no files are shared with %s: %s", repo_id, exc)
    return linked


_HUB_ANSWER_SECONDS = 600.0
_WINDOW_WAIT_SECONDS = 3.0
_hub_files: dict[tuple, tuple[float, dict[str, HubFile]]] = {}


def _sizes_and_checksums(repo_id: str, names: Sequence[str], token) -> dict[str, HubFile]:
    """What the Hub says of these files, asked once for all windows of the next minutes."""
    from huggingface_hub import HfApi, constants

    key = (constants.ENDPOINT, token, repo_id.lower(), frozenset(names))
    held = _hub_files.get(key)
    if held and time.monotonic() - held[0] < _HUB_ANSWER_SECONDS:
        return held[1]
    files = {}
    for info in HfApi(token = token).get_paths_info(repo_id, list(names)):
        lfs = getattr(info, "lfs", None)
        if lfs is not None and digest_kind(lfs.sha256) == "sha256":
            xet_hash = getattr(info, "xet_hash", None) or ""
            files[info.path] = HubFile(int(info.size or 0), lfs.sha256, xet_hash)
    while len(_hub_files) >= 64:
        _hub_files.pop(next(iter(_hub_files)), None)
    _hub_files[key] = (time.monotonic(), files)
    return files


def files_to_share(root: Path) -> dict[int, list[Copy]]:
    """The files on this PC that a download into this cache can link to; with symlinks only their sizes."""
    from huggingface_hub.file_download import are_symlinks_supported
    from hub.utils.common_store import stored_sizes

    if not root.is_dir():
        return {}
    if are_symlinks_supported(root):
        return {size: [] for size in stored_sizes(root)}
    return copies_by_size(_hub_caches(root))


def _bytes_in_the_common_store(
    repo_id: str, files: Mapping[str, HubFile], sizes: Iterable[int], root: Path, token
) -> dict[str, int]:
    from hub.utils.common_store import is_stored

    blobs = snapshot_reuse.repo_cache_dir("model", repo_id, root) / "blobs"
    wanted = {
        path: file
        for path, file in files.items()
        if file.size in sizes and not (blobs / file.sha256).exists()
    }
    unknown = [path for path, file in wanted.items() if file.xet_hash is None]
    if unknown:
        wanted.update(_sizes_and_checksums(repo_id, unknown, token))
    return {
        path: file.size
        for path, file in wanted.items()
        if file.sha256 == files[path].sha256
        and file.xet_hash
        and is_stored(file.xet_hash, file.size, root)
    }


def bytes_on_this_pc(
    repo_id: str, files: Mapping[str, HubFile], on_disk: Mapping[int, list[Copy]], root: Path, token
) -> dict[str, int]:
    """Size per path of the files that a download links instead of fetching.

    Only a number to show: no file is read. The download proves the bytes, and checks the free room after that.
    """
    from huggingface_hub.file_download import are_symlinks_supported
    from utils.paths.path_utils import file_contents_available_locally

    if are_symlinks_supported(root):
        return _bytes_in_the_common_store(repo_id, files, on_disk, root, token)
    mine = repo_id.lower()
    wanted = {}
    copies = {}
    for path, (size, sha, _xet) in files.items():
        group = on_disk.get(size, ())
        if any(copy.repo_id.lower() != mine for copy in group):
            wanted[path], copies[size] = (size, sha), group
    named = named_checksums(
        [copy for group in copies.values() for copy in group],
        lambda repo, commit, paths: snapshot_reuse.hub_remote_digests("model", repo, token)(
            commit, paths
        ),
    )
    return {
        path: size
        for path, (size, sha) in wanted.items()
        # A plan leaves out the model's own older files by itself.
        if not any(
            copy.repo_id.lower() == mine and named.get(copy, sha) == sha for copy in copies[size]
        )
        and any(
            named.get(copy) == sha
            and file_contents_available_locally(copy.path)
            and _can_link(copy.path, root)
            and as_protected_as_a_download(copy.path, root)
            for copy in copies[size]
        )
    }


def _less_shared_files(plan: dict, root: Path, token) -> dict:
    entries = [e for e in plan.get("entries") or () if e.get("bytes") and e.get("files")]
    on_disk = files_to_share(root) if entries else {}
    if not on_disk:
        return plan

    def shared(entry: dict) -> int:
        try:
            files = _sizes_and_checksums(entry["repo_id"], entry["files"], token)
            return sum(bytes_on_this_pc(entry["repo_id"], files, on_disk, root, token).values())
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s is counted in full: %s", entry["repo_id"], exc)
            return 0

    with ThreadPoolExecutor(4) as pool:
        asked = [pool.submit(contextvars.copy_context().run, shared, entry) for entry in entries]
        found = {id(entry): answer.result() for entry, answer in zip(entries, asked)}
    fetched, total = [], int(plan.get("total_bytes") or 0)
    for entry in plan["entries"]:
        have = min(found.get(id(entry), 0), entry.get("bytes") or 0)
        if have:
            # Never 0: that stands for "on this PC" or "size unknown", and the file still has to be linked.
            left = max(1, entry["bytes"] - have)
            total -= entry["bytes"] - left
            entry = {**entry, "bytes": left, "shared_bytes": have}
        fetched.append(entry)
    return {**plan, "entries": fetched, "total_bytes": total}


def _for_a_window(
    work: Callable[[Path, object], _T],
    token,
    otherwise: _T,
    root: Optional[Path] = None,
) -> _T:
    """A slow Hub or disk must not hold up the window: it shows the full size then."""
    try:
        from utils.hf_cache_settings import active_hf_hub_cache

        into = root or Path(active_hf_hub_cache())
        # False is the account without a token; None would send the installation's.
        token = token if token is False else (token or None)
        answer: Future = Future()

        def run() -> None:
            try:
                answer.set_result(work(into, token))
            except Exception as exc:  # noqa: BLE001
                answer.set_exception(exc)

        threading.Thread(target = contextvars.copy_context().run, args = (run,), daemon = True).start()
        return answer.result(_WINDOW_WAIT_SECONDS)
    except Exception as exc:  # noqa: BLE001
        logger.info("a download is named with its full size: %r", exc)
        return otherwise


def less_shared_files(plan: dict, token = None) -> dict:
    """The download plan with what is really fetched."""
    return _for_a_window(lambda root, token: _less_shared_files(plan, root, token), token, plan)


def shared_expected_files(
    repo_id: str,
    expected_files: Iterable,
    token = None,
    root: Optional[Path] = None,
) -> dict[str, int]:
    """Size per path of the planned files that are linked, not fetched, into this cache."""
    files = {
        item.path: HubFile(int(item.size or 0), item.sha256)
        for item in expected_files
        if item.sha256
    }

    def work(root: Path, token) -> dict[str, int]:
        on_disk = files_to_share(root)
        return bytes_on_this_pc(repo_id, files, on_disk, root, token) if on_disk else {}

    return _for_a_window(work, token, {}, root) if files else {}


def shared_repo_bytes(repo_id: str, token = None) -> tuple[int, int]:
    """(linked, fetched) of a whole-model download; zeros when nothing is linked or known."""

    def work(root: Path, token) -> tuple[int, int]:
        on_disk = files_to_share(root)
        if not on_disk:
            return 0, 0
        from huggingface_hub import HfApi
        from hub.utils.gguf_plan import sibling_sha256
        from hub.utils.snapshot_filters import snapshot_download_siblings

        info = HfApi(token = token).model_info(repo_id, files_metadata = True)
        siblings = snapshot_download_siblings(info.siblings)
        files = {
            s.rfilename: HubFile(int(s.size or 0), sha)
            for s in siblings
            if (sha := sibling_sha256(s))
        }
        linked = sum(bytes_on_this_pc(repo_id, files, on_disk, root, token).values())
        return (linked, sum(int(s.size or 0) for s in siblings) - linked) if linked else (0, 0)

    return _for_a_window(work, token, (0, 0))
