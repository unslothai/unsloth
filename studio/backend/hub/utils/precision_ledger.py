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

    When this publication moves ``refs/main`` off ``previous``, each folder readers admitted
    there a moment ago is recorded as it is on disk (see ``_bootstrap``), so it stays readable."""
    from hub.utils.mlx_variants import is_complete_precision_checkpoint

    if not _COMMIT_SHA.fullmatch(commit or ""):
        return
    ledger = read_ledger(repo_dir)
    recorded = set()
    for folder, files in folder_files(expected_files).items():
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
            recorded.add(folder)
    changed = bool(recorded)
    if previous and _COMMIT_SHA.fullmatch(previous) and repo_id:
        changed = _bootstrap(ledger, repo_dir, previous, repo_id, skip = recorded) or changed
    if changed:
        _write_ledger(repo_dir, ledger)


def _bootstrap(
    ledger: dict,
    repo_dir: Path,
    previous: str,
    repo_id: str,
    skip = (),
) -> bool:
    """Record, as it stands, each folder readers admit at ``previous``: readers rank refs/main's copy
    above an older entry, so the entry follows it (keeping its sequence for job ordering)."""
    from hub.utils.inventory_scan import _CACHE_ENTRIES_TO_IGNORE
    from hub.utils.mlx_variants import admitted_main_folders
    from utils.paths.path_utils import is_appledouble_metadata

    changed = False
    old = repo_dir / "snapshots" / previous
    for folder, path in admitted_main_folders(repo_id, repo_dir, old).items():
        current = ledger.get(folder)
        if folder in skip or (
            current is not None
            and current["commit"] == previous
            and recorded_copy(repo_dir, folder, current) is not None
        ):
            continue
        try:
            files = sorted(
                [f"{folder}/{child.name}", child.stat().st_size, None]
                for child in path.iterdir()
                if child.is_file()
                # Finder / Explorer rewrite these, so recording them would later veto an intact folder.
                and child.name not in _CACHE_ENTRIES_TO_IGNORE
                and not is_appledouble_metadata(child)
            )
        except OSError:
            continue
        sequence = current["sequence"] if current is not None else 0
        ledger[folder] = {"commit": previous, "sequence": sequence, "files": files}
        changed = True
    return changed


def preserve_main_folders(repo_dir: Path, repo_id: str) -> None:
    """Before a move of ``refs/main`` outside the publication journal (a load-time fetch),
    record the folders readers admit there so they stay readable once it moves."""
    from huggingface_hub.utils import WeakFileLock

    ref = repo_dir / "refs" / "main"
    try:
        if not _COMMIT_SHA.fullmatch(ref.read_text(encoding = "utf-8").strip()):
            return
    except (OSError, UnicodeError):
        return
    lock_dir = repo_dir.parent / ".locks" / repo_dir.name
    lock_dir.mkdir(parents = True, exist_ok = True)
    with WeakFileLock(lock_dir / "studio-main.lock"):
        try:
            previous = ref.read_text(encoding = "utf-8").strip()
        except (OSError, UnicodeError):
            return
        ledger = read_ledger(repo_dir)
        if _COMMIT_SHA.fullmatch(previous) and _bootstrap(ledger, repo_dir, previous, repo_id):
            _write_ledger(repo_dir, ledger)


def _write_ledger(repo_dir: Path, ledger: dict) -> None:
    path = ledger_path(repo_dir)
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.parent / f".{LEDGER_NAME}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(ledger, sort_keys = True), encoding = "utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok = True)
        raise
