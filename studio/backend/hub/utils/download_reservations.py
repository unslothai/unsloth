# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
from pathlib import Path

from hub.utils import state_dir

_LEDGER_LOCK_TIMEOUT_SECONDS = 10.0

_held_locks: list = []


def claim(
    repo_type: str,
    repo_id: str,
    root: Path,
    size_by_hash: dict[str, int],
    unhashed_bytes: int,
    remaining: int,
    free: int,
) -> int:
    from filelock import FileLock, SoftFileLock, Timeout

    from hub.utils.download_registry import existing_blob_bytes

    parent = state_dir.reservations_dir()
    if parent is None:
        return 0
    device = os.stat(root).st_dev
    ledger = FileLock(parent / "ledger.lock")
    # A soft lock outlives a killed worker, so it cannot tell a live reservation from a dead one.
    if isinstance(ledger, SoftFileLock):
        return 0
    with ledger.acquire(timeout = _LEDGER_LOCK_TIMEOUT_SECONDS):
        reserved = 0
        counted = {(str(root), repo_type, repo_id.lower(), blob_hash) for blob_hash in size_by_hash}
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
            sizes = {
                blob_hash: size
                for blob_hash, size in entry["sizes"].items()
                if (*repo, blob_hash) not in counted
            }
            counted.update((*repo, blob_hash) for blob_hash in sizes)
            have = existing_blob_bytes(
                entry["repo_type"],
                entry["repo_id"],
                frozenset(sizes),
                root = Path(entry["root"]),
            )
            reserved += max(0, sum(sizes.values()) + entry["unhashed_bytes"] - have)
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
                        "sizes": size_by_hash,
                        "unhashed_bytes": unhashed_bytes,
                    }
                ),
                encoding = "utf-8",
            )
    return reserved
