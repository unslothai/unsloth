# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import os
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Optional

from hub.utils import snapshot_reuse
from hub.utils.snapshot_reuse import digest_kind
from loggers import get_logger

logger = get_logger(__name__)

# The stall watchdog ends a silent worker after 30 s by default.
_ASK_SECONDS = 15.0


def _store():
    try:
        from huggingface_hub.utils import _shared_blobs as store

        inspect.signature(store.try_link_from_shared_store).bind(
            blob_path = "", xet_hash = "", cache_dir = "", expected_size = 0
        )
        inspect.signature(store.shared_blob_target).bind(Path(), Path())
        inspect.signature(store.sweep_shared_blob).bind(Path(), cache_dir = Path())
        return store
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


def _usable_store(root: Path):
    """The store that a download into this cache links from, whatever carries the bytes: Studio's HTTP
    workers run with HF_HUB_DISABLE_XET, which says nothing about a file that is here already."""
    from huggingface_hub import constants
    from huggingface_hub.file_download import are_symlinks_supported

    store = _store()
    if (
        store is None
        or getattr(constants, "HF_HUB_DISABLE_SHARED_BLOBS", True)
        or not store.is_shared_blobs_dir(root / "blobs")
        or not are_symlinks_supported(root)
    ):
        return None
    return store


def stored_sizes(root: Path) -> set[int]:
    return _sizes(root / "blobs") if _usable_store(root) is not None else set()


def is_stored(xet_hash: str, size: int, root: Path) -> bool:
    """As huggingface_hub decides before it links."""
    store = _usable_store(root)
    if store is None:
        return False
    try:
        path = store.shared_blob_path(root, xet_hash)
        info = path.lstat()
    except (OSError, TypeError, ValueError):
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == size and os.access(path, os.R_OK)


def _sizes(folder: Path) -> set[int]:
    found = set()
    for path in folder.glob("??/*"):
        info = path.lstat()
        if "." not in path.name and stat.S_ISREG(info.st_mode):
            found.add(info.st_size)
    return found


def link_stored_files(
    repo_type: str,
    repo_id: str,
    files: Iterable,
    root: Path,
    *,
    head: Callable[[str], object],
    protected: frozenset[str] = frozenset(),
) -> list[Path]:
    """Link now rather than forecast: the download may still switch from Xet to HTTP, which does not share."""
    linked: list[Path] = []
    pool = None
    try:
        from hub.utils.hf_cache_state import blob_download_lock_held

        store = _usable_store(root)
        if store is None:
            return linked
        sizes = _sizes(root / "blobs")
        repo_dir = snapshot_reuse.repo_cache_dir(repo_type, repo_id, root)
        blobs = repo_dir / "blobs"
        wanted = {
            item.sha256: item
            for item in files
            if int(item.size or 0) in sizes
            and digest_kind(item.sha256) == "sha256"
            and not (blobs / item.sha256).exists()
        }
        if not wanted:
            return linked
        failed = False

        def ask(item):
            nonlocal failed
            if failed:
                return None
            try:
                # As before a download: with the user's own access, so a gated model stays gated.
                return head(item.path)
            except Exception as exc:  # noqa: BLE001
                failed = True
                logger.info("%s of %s is counted as a download: %s", item.path, repo_id, exc)
                return None

        pool = ThreadPoolExecutor(max_workers = 8)
        answers = pool.map(ask, wanted.values(), timeout = _ASK_SECONDS)
        for (sha, item), answer in zip(wanted.items(), answers):
            blob, size = blobs / sha, int(item.size)
            xet = getattr(answer, "xet_file_data", None)
            if xet is None or answer.etag != sha or answer.size != size:
                continue
            # A download of another variant may have got it meanwhile.
            if blob.exists() or blob_download_lock_held(repo_dir, sha):
                continue
            blobs.mkdir(parents = True, exist_ok = True)
            if store.try_link_from_shared_store(
                blob_path = str(blob), xet_hash = xet.file_hash, cache_dir = root, expected_size = size
            ):
                linked.append(blob)
                snapshot_reuse._drop_superseded_partial(repo_dir, sha, protected)
    except Exception as exc:  # noqa: BLE001
        logger.info("the common store is not counted for %s: %s", repo_id, exc)
    except BaseException:
        unlink_stored_files(linked, root)
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait = False, cancel_futures = True)
    return linked


def link_files_for_a_load(
    repo_id: str, names: Iterable[str], root: Path, hf_token: Optional[str]
) -> tuple[list[Path], int]:
    """For a load that found too little room: the links made, and the bytes of these files that are here now."""
    try:
        if not stored_sizes(root):
            return [], 0
        from huggingface_hub import get_hf_file_metadata, get_paths_info, hf_hub_url
        from hub.utils.download_manifest import ExpectedFile
        from hub.utils.hf_tokens import call_hub_with_anonymous_retry as ask

        files = [
            ExpectedFile(path = info.path, size = int(info.size or 0), sha256 = info.lfs.sha256)
            for info in ask(get_paths_info, hf_token, repo_id, list(names))
            if getattr(info, "lfs", None) is not None
        ]
    except Exception as exc:  # noqa: BLE001
        logger.info("the common store is not counted for %s: %s", repo_id, exc)
        return [], 0
    linked = link_stored_files(
        "model",
        repo_id,
        files,
        root,
        head = lambda name: ask(get_hf_file_metadata, hf_token, hf_hub_url(repo_id, name)),
    )
    # Also a link that an earlier, stopped load or download left without a snapshot.
    blobs = snapshot_reuse.repo_cache_dir("model", repo_id, root) / "blobs"
    return linked, sum(file.size for file in files if (blobs / file.sha256).exists())


def _in_a_snapshot(blob: Path) -> bool:
    return any(
        path.is_symlink() and Path(os.readlink(path)).name == blob.name
        for path in (blob.parent.parent / "snapshots").rglob("*")
    )


def unlink_stored_files(blobs: Iterable[Path], root: Path) -> None:
    from filelock import FileLock
    store = _store()
    for blob in blobs:
        try:
            repo_dir = blob.parent.parent
            lock = root / ".locks" / repo_dir.name / f"{blob.name}.lock"
            lock.parent.mkdir(parents = True, exist_ok = True)
            # huggingface_hub names a blob in a snapshot under this lock: another variant may use it by now.
            with FileLock(str(lock), timeout = 0):
                stored = store.shared_blob_target(blob, root)
                if stored is not None and not _in_a_snapshot(blob):
                    blob.unlink()
                    store.sweep_shared_blob(stored, cache_dir = root)
        except Exception as exc:  # noqa: BLE001
            logger.info("could not take back %s: %s", blob, exc)


def remove_repo_dir(repo_dir: Path) -> None:
    root, stored = repo_dir.parent, set()
    store = _store()
    if store is not None and store.is_shared_blobs_dir(root / "blobs"):
        try:
            stored = {store.shared_blob_target(blob, root) for blob in repo_dir.glob("blobs/*")}
        except OSError as exc:
            logger.info("stored files of %s are not freed: %s", repo_dir.name, exc)
    try:
        shutil.rmtree(repo_dir)
    finally:
        for path in stored - {None}:
            store.sweep_shared_blob(path, cache_dir = root)
