# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which snapshot holds each verified MLX precision folder in one Hub cache.

A one-folder download publishes a snapshot that holds only that folder, so a sibling folder
fetched earlier stays in an older snapshot. Directory age cannot tell a finished copy from an
interrupted one there, so a folder is admitted off ``refs/main`` only when it is recorded here:
by the job that verified it, or as it stood when a later publication moved ``refs/main`` off it."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Iterable, Optional

LEDGER_NAME = "studio-folders.json"
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def ledger_path(repo_dir: Path) -> Path:
    # Beside refs/main's publication journal: scan_cache_dir skips .locks, and so does inventory.
    return repo_dir.parent / ".locks" / repo_dir.name / LEDGER_NAME


def _valid_entry(folder: str, entry) -> bool:
    from hub.utils.download_manifest import expected_path_is_safe
    from hub.utils.mlx_variants import is_precision_folder

    if not is_precision_folder(folder) or folder != folder.strip() or not isinstance(entry, dict):
        return False
    files, sequence = entry.get("files"), entry.get("sequence")
    return (
        isinstance(entry.get("commit"), str)
        and _COMMIT_SHA.fullmatch(entry["commit"]) is not None
        and type(sequence) is int
        and sequence >= 0
        and isinstance(files, list)
        and bool(files)
        and all(
            isinstance(f, list)
            and len(f) == 3
            and isinstance(f[0], str)
            and f[0].startswith(f"{folder}/")
            and expected_path_is_safe(f[0])
            and type(f[1]) is int
            and f[1] >= 0
            and (f[2] is None or isinstance(f[2], str))
            for f in files
        )
    )


def read_ledger(repo_dir: Path) -> dict[str, dict]:
    """Valid entries only; an unreadable ledger reads as empty, which falls back to refs/main."""
    try:
        data = json.loads(ledger_path(repo_dir).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {folder: entry for folder, entry in data.items() if _valid_entry(folder, entry)}


def folder_files(expected_files: Iterable) -> dict[str, list[list]]:
    """Each precision folder among a job's verified files, as ``[path, size, sha256]`` rows."""
    from hub.utils.snapshot_filters import precision_variant_subfolders

    by_path = {f.path: f for f in expected_files}
    return {
        folder: [[name, int(by_path[name].size), by_path[name].sha256] for name in sorted(names)]
        for folder, names in precision_variant_subfolders(by_path).items()
    }


def recorded_copy(repo_dir: Path, folder: str, entry: dict) -> Optional[Path]:
    """The recorded folder when every recorded file is still on disk at its size."""
    from hub.utils.download_manifest import ExpectedFile, Manifest, verify_against_disk

    snapshot = repo_dir / "snapshots" / entry["commit"]
    files = tuple(ExpectedFile(path, size, sha) for path, size, sha in entry["files"])
    manifest = Manifest(
        repo_type = "model", repo_id = "", variant = None, started_at = "", expected_files = files
    )
    if not verify_against_disk(manifest, snapshot).ok:
        return None
    return snapshot / folder


def record_verified_folders(
    repo_dir: Path,
    commit: str,
    sequence: int,
    expected_files: Iterable,
    *,
    next_sequence: Optional[int] = None,
    previous: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> None:
    """Record the folders one verified job fetched at ``commit``. The caller holds the repo's
    ``studio-main.lock``; the latest-started job (highest ``sequence``) owns each folder.

    When this publication moves ``refs/main`` off ``previous``, each folder there that readers
    admitted a moment ago and no entry covers is recorded as it is on disk, so it stays readable."""
    from hub.utils.mlx_variants import admitted_main_folders, is_complete_precision_checkpoint
    from utils.paths.path_utils import is_appledouble_metadata

    if not _COMMIT_SHA.fullmatch(commit or ""):
        return
    ledger = read_ledger(repo_dir)
    changed = False
    fetched = folder_files(expected_files)
    for folder, files in fetched.items():
        # A Hub folder short of a shard verifies against its own plan but cannot load.
        if not is_complete_precision_checkpoint(repo_dir / "snapshots" / commit / folder):
            continue
        current = ledger.get(folder)
        # An entry from an earlier journal can carry a sequence this one has not reached.
        if (
            current is None
            or current["sequence"] <= sequence
            or (next_sequence is not None and current["sequence"] >= next_sequence)
        ):
            ledger[folder] = {"commit": commit, "sequence": sequence, "files": files}
            changed = True
    if previous and _COMMIT_SHA.fullmatch(previous) and repo_id:
        old = repo_dir / "snapshots" / previous
        for folder, path in admitted_main_folders(repo_id, repo_dir, old).items():
            if folder in ledger and recorded_copy(repo_dir, folder, ledger[folder]) is not None:
                continue
            try:
                files = sorted(
                    [f"{folder}/{child.name}", child.stat().st_size, None]
                    for child in path.iterdir()
                    if child.is_file() and not is_appledouble_metadata(child)
                )
            except OSError:
                continue
            ledger[folder] = {"commit": previous, "sequence": 0, "files": files}
            changed = True
    if not changed:
        return
    path = ledger_path(repo_dir)
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.parent / f".{LEDGER_NAME}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(ledger, sort_keys = True), encoding = "utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok = True)
        raise
