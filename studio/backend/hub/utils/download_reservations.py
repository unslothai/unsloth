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


def claim(
    repo_type: str,
    repo_id: str,
    root: Path,
    commit_hash: Optional[str],
    files: list[tuple[Optional[str], Optional[str], int]],
    measure: Callable[[], tuple[int, int]],
) -> tuple[int, int, int]:
    from filelock import FileLock, SoftFileLock, Timeout

    from hub.utils.download_registry import existing_blob_bytes
    from hub.utils.snapshot_reuse import paths_in_snapshot

    parent = state_dir.reservations_dir()
    if parent is None:
        return 0, *measure()
    device = os.stat(root).st_dev
    ledger = FileLock(parent / "ledger.lock")
    # A soft lock outlives a killed worker, so it cannot tell a live reservation from a dead one.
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
            # A no-symlink cache moves each finished file into snapshots/ and leaves no blob behind.
            finished = paths_in_snapshot(
                entry["repo_type"],
                entry["repo_id"],
                entry["commit_hash"],
                [path for _, path, _ in entry["files"]],
                hub_cache = entry["root"],
            )
            pending = [(h, p, size) for h, p, size in entry["files"] if p not in finished]
            sizes = {h: size for h, _, size in pending if h and (*repo, h) not in counted}
            unhashed_bytes = sum(size for h, _, size in pending if not h)
            counted.update((*repo, blob_hash) for blob_hash in sizes)
            have = existing_blob_bytes(
                entry["repo_type"],
                entry["repo_id"],
                frozenset(sizes),
                root = Path(entry["root"]),
            )
            reserved += max(0, sum(sizes.values()) + unhashed_bytes - have)
        # Measured after the tally: a peer's bytes written mid-scan then shrink both sides alike.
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
