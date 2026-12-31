# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Files that huggingface_hub 1.32+ keeps once on the disk for all models of a cache (needs symlinks and Xet)."""

from __future__ import annotations

import inspect
import stat
from pathlib import Path
from typing import Callable, Iterable

from hub.utils import snapshot_reuse
from hub.utils.snapshot_reuse import digest_kind
from loggers import get_logger

logger = get_logger(__name__)


def _store():
    """The private module, or None when it is not the one this file was written for."""
    try:
        from huggingface_hub.utils import _shared_blobs as store

        inspect.signature(store.try_link_from_shared_store).bind(
            blob_path = "", xet_hash = "", cache_dir = "", expected_size = 0
        )
        inspect.signature(store.shared_blob_target).bind(Path(), Path())
        inspect.signature(store.sweep_shared_blob).bind(Path(), cache_dir = Path())
        return store if store.shared_blobs_enabled() else None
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
    """Link now what huggingface_hub would link during this download, so that the room check sees it. Never raises.

    A link is certain where a forecast is not: the download may still change from Xet to HTTP, which does not share.
    """
    linked: list[Path] = []
    try:
        from huggingface_hub.file_download import are_symlinks_supported
        from hub.utils.hf_cache_state import blob_download_lock_held

        store = _store()
        folder = root / "blobs"
        if (
            store is None
            or not store.is_shared_blobs_dir(folder)
            or not are_symlinks_supported(root)
        ):
            return linked
        sizes = _sizes(folder)
        repo_dir = snapshot_reuse.repo_cache_dir(repo_type, repo_id, root)
        for item in files:
            size, sha = int(item.size or 0), item.sha256
            blob = repo_dir / "blobs" / str(sha)
            if size not in sizes or digest_kind(sha) != "sha256" or blob.exists():
                continue
            if blob_download_lock_held(repo_dir, sha):
                continue
            try:
                # As before a download: with the user's own access, so a gated model stays gated.
                answer = head(item.path)
                xet = getattr(answer, "xet_file_data", None)
                if answer.etag != sha or answer.size != size or xet is None:
                    continue
                blob.parent.mkdir(parents = True, exist_ok = True)
                if store.try_link_from_shared_store(
                    blob_path = str(blob), xet_hash = xet.file_hash, cache_dir = root, expected_size = size
                ):
                    linked.append(blob)
                    snapshot_reuse._drop_superseded_partial(repo_dir, sha, protected)
            except Exception as exc:  # noqa: BLE001
                logger.info("%s of %s is counted as a download: %s", item.path, repo_id, exc)
    except Exception as exc:  # noqa: BLE001
        logger.info("the common store is not counted for %s: %s", repo_id, exc)
    return linked


def unlink_stored_files(blobs: Iterable[Path], root: Path) -> None:
    """After a refusal: a name that is left behind would keep the file when its other models are deleted."""
    store = _store()
    for blob in blobs:
        try:
            stored = store.shared_blob_target(blob, root)
            if stored is not None:
                blob.unlink()
                store.sweep_shared_blob(stored, cache_dir = root)
        except Exception as exc:  # noqa: BLE001
            logger.info("could not take back %s: %s", blob, exc)
