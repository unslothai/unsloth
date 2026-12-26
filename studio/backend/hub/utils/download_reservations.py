# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

from hub.utils import state_dir

_LEDGER_LOCK_TIMEOUT_SECONDS = 10.0

_held_locks: list = []


def pending_bytes(
    repo_type: str,
    repo_id: str,
    commit_hash: Optional[str],
    files: list,
    root,
    skip: Callable[[str], bool] = lambda _h: False,
) -> tuple[dict[str, int], int, int]:
    """For files not yet in the snapshot: (size by blob hash, unhashed bytes, bytes already in blobs/)."""
    from hub.utils.download_registry import existing_blob_bytes
    from hub.utils.snapshot_reuse import paths_in_snapshot

    paths = [path for _, path, _ in files]
    # No-symlink caches move finished files out of blobs/, so reread until the snapshot is stable.
    finished = paths_in_snapshot(repo_type, repo_id, commit_hash, paths, hub_cache = root)
    for _ in range(len(files) + 1):
        pending = [(h, size) for h, path, size in files if path not in finished]
        sizes = {h: size for h, size in pending if h and not skip(h)}
        unhashed_bytes = sum(size for h, size in pending if not h)
        have = existing_blob_bytes(repo_type, repo_id, frozenset(sizes), root = Path(root))
        again = paths_in_snapshot(repo_type, repo_id, commit_hash, paths, hub_cache = root)
        if again == finished:
            break
        finished = again
    return sizes, unhashed_bytes, have


def claim(
    repo_type: str,
    repo_id: str,
    root: Path,
    commit_hash: Optional[str],
    files: list[tuple[Optional[str], Optional[str], int]],
    measure: Callable[[], tuple[int, int]],
) -> tuple[int, int, int]:
    from filelock import FileLock, SoftFileLock, Timeout

    parent = state_dir.reservations_dir()
    if parent is None:
        return 0, *measure()
    device = os.stat(root).st_dev
    ledger = FileLock(parent / "ledger.lock")
    # A soft lock outlives a killed worker, so live and dead reservations look alike.
    if isinstance(ledger, SoftFileLock):
        return 0, *measure()
    with ledger.acquire(timeout = _LEDGER_LOCK_TIMEOUT_SECONDS):
        reserved = 0
        counted = {
            (str(root), repo_type, repo_id.lower(), blob_hash)
            for blob_hash, _, _ in files
            if blob_hash
        }
        for path in parent.glob("*.json"):
            owner = FileLock(f"{path}.lock")
            try:
                owner.acquire(timeout = 0)
            except Timeout:
                pass
            else:
                path.unlink(missing_ok = True)
                owner.release()
                Path(owner.lock_file).unlink(missing_ok = True)
                continue
            entry = json.loads(path.read_text(encoding = "utf-8"))
            if entry["device"] != device:
                continue
            repo = (entry["root"], entry["repo_type"], entry["repo_id"].lower())
            sizes, unhashed_bytes, have = pending_bytes(
                entry["repo_type"],
                entry["repo_id"],
                entry["commit_hash"],
                entry["files"],
                entry["root"],
                skip = lambda h, repo = repo: (*repo, h) in counted,
            )
            counted.update((*repo, blob_hash) for blob_hash in sizes)
            reserved += max(0, sum(sizes.values()) + unhashed_bytes - have)
        # Measure after the tally, so peer bytes written mid-scan shrink both sides.
        remaining, free = measure()
        if free - reserved >= remaining:
            path = parent / f"{os.getpid()}.json"
            owner = FileLock(f"{path}.lock")
            owner.acquire(timeout = 0)
            _held_locks.append(owner)
            path.write_text(
                json.dumps(
                    {
                        "device": device,
                        "root": str(root),
                        "repo_type": repo_type,
                        "repo_id": repo_id,
                        "commit_hash": commit_hash,
                        "files": files,
                    }
                ),
                encoding = "utf-8",
            )
    return reserved, remaining, free
