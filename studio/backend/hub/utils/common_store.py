# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Files that huggingface_hub 1.32+ keeps once on the disk for all models of a cache (needs symlinks and Xet)."""

from __future__ import annotations

import inspect
import os
import shutil
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from hub.utils import snapshot_reuse
from hub.utils.snapshot_reuse import digest_kind
from loggers import get_logger

logger = get_logger(__name__)

# The stall watchdog ends a silent worker after 30 s.
_ASK_SECONDS = 15.0


def _store():
    """The private module, or None when it is not the one this file was written for."""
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
    """Link now what huggingface_hub would link during this download, so that the room check sees it.

    A link is certain where a forecast is not: the download may still change from Xet to HTTP, which does not share.
    """
    linked: list[Path] = []
    pool = None
    try:
        from huggingface_hub.file_download import are_symlinks_supported
        from hub.utils.hf_cache_state import blob_download_lock_held

        store = _store()
        folder = root / "blobs"
        if (
            store is None
            or not store.shared_blobs_enabled()
            or not store.is_shared_blobs_dir(folder)
            or not are_symlinks_supported(root)
        ):
            return linked
        sizes = _sizes(folder)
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
        until = time.monotonic() + _ASK_SECONDS

        def ask(item):
            nonlocal until
            if time.monotonic() > until:
                return None
            try:
                # As before a download: with the user's own access, so a gated model stays gated.
                return head(item.path)
            except Exception as exc:  # noqa: BLE001
                until = 0.0
                logger.info("%s of %s is counted as a download: %s", item.path, repo_id, exc)
                return None

        pool = ThreadPoolExecutor(max_workers = 8)
        for (sha, item), answer in zip(wanted.items(), pool.map(ask, wanted.values())):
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
        # Cancelled: no snapshot exists yet through which a delete would find these.
        unlink_stored_files(linked, root)
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait = False, cancel_futures = True)
    return linked


def _in_a_snapshot(blob: Path) -> bool:
    return any(
        path.is_symlink() and Path(os.readlink(path)).name == blob.name
        for path in (blob.parent.parent / "snapshots").rglob("*")
    )


def unlink_stored_files(blobs: Iterable[Path], root: Path) -> None:
    """After a refusal: a name that is left behind would keep the file when its other models are deleted."""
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
    """Remove the folder of a model or dataset, and the stored files that only it used."""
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
