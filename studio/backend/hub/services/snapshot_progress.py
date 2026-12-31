# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import os
import stat as stat_module
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Generic, Optional, Sequence, TypeVar

from loggers import get_logger

from hub.utils import download_heartbeat
from hub.utils import download_manifest
from hub.utils import download_registry
from hub.utils import inventory_scan as hf_cache_scan
from hub.utils.state_dir import RepoType
from hub.utils.hf_cache_state import (
    blob_bytes_present,
    incomplete_blob_hash,
    is_leftover_ref_temp,
    preferred_repo_cache_dirs,
    snapshot_selection_key,
)
from hub.utils.paths import is_valid_repo_id as _is_valid_repo_id
from utils.paths.path_utils import is_appledouble_metadata

logger = get_logger(__name__)

# (repo_id, hf_token) -> (expected_total_bytes, expected_blob_hashes)
SnapshotMetadataResolver = Callable[[str, Optional[str]], "tuple[int, frozenset[str]]"]
SnapshotExpectedFilesResolver = Callable[
    [str, Optional[str]], Sequence["download_manifest.ExpectedFile"]
]
VariantFileMatcher = Callable[[str], bool]

_progress_step_lock = threading.Lock()
_last_progress_step: dict[str, int] = {}


def _log_progress_step(job_key: str, repo_id: str, variant: Optional[str], progress: float) -> None:
    step = int(progress * 10)
    with _progress_step_lock:
        last = _last_progress_step.get(job_key, -1)
        if step == last:
            return
        _last_progress_step[job_key] = step
        if step < last:
            return
    logger.info(
        "hub_download_progress",
        repo_id = repo_id,
        variant = variant or "",
        percent = step * 10,
    )


def _empty_progress(expected_bytes: int, *, measured: bool = True) -> dict:
    """measured=False means the scan failed; hydration must not retire the job on it."""
    reading = {
        "downloaded_bytes": 0,
        "completed_bytes": 0,
        "complete_on_disk": False,
        "expected_bytes": max(expected_bytes, 0),
        "progress": 0,
        "cache_measured": measured,
    }
    if measured:
        reading["cache_path"] = None
    return reading


_T = TypeVar("_T")


class _Lazy(Generic[_T]):
    __slots__ = ("_compute", "_value", "_loaded")

    def __init__(self, compute: Callable[[], _T]) -> None:
        self._compute = compute
        self._value: Optional[_T] = None
        self._loaded = False

    def get(self) -> _T:
        if not self._loaded:
            self._value = self._compute()
            self._loaded = True
        return self._value  # type: ignore[return-value]


def _variant_bytes_on_disk(
    manifest: Optional[download_manifest.Manifest],
    snapshot_dir: Optional[Path],
    variant_file_matcher: Optional["VariantFileMatcher"],
    active_partial_hashes: "frozenset[str]" = frozenset(),
) -> int:
    if snapshot_dir is None:
        return 0
    total = 0
    if manifest is not None:
        for expected in manifest.expected_files:
            if not download_manifest.expected_path_is_safe(expected.path):
                continue
            if expected.sha256 and expected.sha256 in active_partial_hashes:
                # A retry can leave the old file beside its replacement partial; count only the partial.
                continue
            try:
                total += (snapshot_dir / expected.path).stat().st_size
            except OSError:
                continue
        return total
    if variant_file_matcher is None:
        return 0
    return _materialized_bytes(snapshot_dir, variant_file_matcher)


def _walk_files(root: Path) -> "tuple[list[Path], bool]":
    """Not rglob: it suppresses OSError, so an unreadable subtree would look empty."""
    files: list[Path] = []
    complete = True
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as scan:
                entries = list(scan)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            complete = False
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks = False):
                    stack.append(Path(entry.path))
                elif entry.is_file():
                    files.append(Path(entry.path))
            except OSError:
                complete = False
    return files, complete


def _variant_main_shard_present(
    snapshot_dir: Optional[Path], variant_file_matcher: Optional["VariantFileMatcher"]
) -> Optional[bool]:
    if snapshot_dir is None or variant_file_matcher is None:
        return None
    entries, complete = _walk_files(snapshot_dir)
    for path in entries:
        relative = path.relative_to(snapshot_dir).as_posix()
        # An AppleDouble sidecar of a deleted quant would match and get the job re-adopted.
        if is_appledouble_metadata(path):
            continue
        if variant_file_matcher(relative, companions = False):
            return True
    return None if not complete else False


def _retained_snapshot_dirs(entry: Path) -> list[Path]:
    try:
        snapshots = [child for child in (entry / "snapshots").iterdir() if child.is_dir()]
    except OSError:
        return []
    return sorted(snapshots, key = snapshot_selection_key, reverse = True)


def _variant_present_in_any_snapshot(
    entry: Path, variant_file_matcher: Optional["VariantFileMatcher"]
) -> Optional[bool]:
    snapshots = _retained_snapshot_dirs(entry)
    if not snapshots:
        return None
    verdicts = [
        _variant_main_shard_present(snapshot, variant_file_matcher) for snapshot in snapshots
    ]
    if any(verdict is True for verdict in verdicts):
        return True
    if any(verdict is None for verdict in verdicts):
        return None
    return False


def _materialized_bytes(snapshot_dir: Path, variant_file_matcher: "VariantFileMatcher") -> int:
    """May overshoot, as every repo companion matches: fine for a clamped display, not for deciding completion."""
    try:
        entries = list(snapshot_dir.rglob("*"))
    except OSError:
        return 0
    entries = [path for path in entries if not is_appledouble_metadata(path)]

    def _accepts(relative: str, *, companions: bool) -> bool:
        try:
            return bool(variant_file_matcher(relative, companions = companions))
        except TypeError:
            return bool(variant_file_matcher(relative))

    owns_a_main = False
    for path in entries:
        try:
            relative = path.relative_to(snapshot_dir).as_posix()
        except ValueError:
            continue
        if _accepts(relative, companions = False):
            try:
                if path.is_file():
                    owns_a_main = True
                    break
            except OSError:
                continue
    if not owns_a_main:
        return 0

    total = 0
    for path in entries:
        try:
            relative = path.relative_to(snapshot_dir).as_posix()
            if not _accepts(relative, companions = True) or not path.is_file():
                continue
            total += path.stat().st_size
        except (OSError, ValueError):
            continue
    return total


def _snapshot_complete_on_disk(
    *,
    repo_type: RepoType,
    repo_id: str,
    variant: Optional[str],
    entry: Path,
    snapshot_dirs: "_Lazy[list[Path]]",
    entry_manifest: "_Lazy[Optional[download_manifest.Manifest]]",
    metadata_files: "_Lazy[tuple[download_manifest.ExpectedFile, ...]]",
    expected_total: int,
    completed_bytes: int,
    in_progress_bytes: int,
    expected_hashes: "frozenset[str]" = frozenset(),
) -> bool:
    if expected_total <= 0 or completed_bytes < expected_total or in_progress_bytes > 0:
        return False
    snapshots = snapshot_dirs.get()
    if not snapshots:
        return False
    if variant is None and hf_cache_scan.repo_cache_dir_has_incomplete_blobs(entry):
        return False
    if download_manifest.has_cancel_marker(
        repo_type,
        repo_id,
        variant,
        hub_cache = entry.parent,
    ):
        return False
    manifest = entry_manifest.get()
    if manifest is None:
        metadata_expected = metadata_files.get()
        if not metadata_expected:
            return False
        manifest = download_manifest.Manifest(
            repo_type = repo_type,
            repo_id = repo_id,
            variant = variant,
            started_at = "",
            expected_files = metadata_expected,
        )
    # verify_against_disk skips sha256, so entries must also match known hashes, if any were resolved.
    for snap in snapshots:
        if not download_manifest.verify_against_disk(manifest, snap).ok:
            continue
        if not expected_hashes or _snapshot_resolves_to(manifest, snap, expected_hashes):
            return True
    return False


def _referenced_commits(entry: Path) -> "frozenset[str]":
    commits: set[str] = set()
    try:
        refs = list((entry / "refs").rglob("*"))
    except OSError:
        return frozenset()
    for ref in refs:
        try:
            if not ref.is_file() or is_leftover_ref_temp(ref.name):
                continue
            commit = download_manifest.normalized_commit_hash(
                ref.read_text(encoding = "utf-8").strip()
            )
        except (OSError, ValueError):
            continue
        if commit:
            commits.add(commit)
    return frozenset(commits)


def _snapshot_is_stale_copy(
    snapshot: Path, manifest: "Optional[download_manifest.Manifest]"
) -> bool:
    commit_hash = download_manifest.normalized_commit_hash(getattr(manifest, "commit_hash", None))
    if commit_hash:
        return snapshot.name != commit_hash
    referenced = _referenced_commits(snapshot.parent.parent)
    return bool(referenced) and snapshot.name not in referenced


def _snapshot_resolves_to(
    manifest: "Optional[download_manifest.Manifest]",
    snapshot: Path,
    expected_hashes: "frozenset[str]",
) -> bool:
    if manifest is None:
        return not _snapshot_is_stale_copy(snapshot, None)
    for expected in getattr(manifest, "expected_files", ()) or ():
        if not download_manifest.expected_path_is_safe(expected.path):
            continue
        entry = snapshot / expected.path
        try:
            if not entry.is_symlink():
                if _snapshot_is_stale_copy(snapshot, manifest):
                    return False
                continue
            target = os.path.basename(os.readlink(entry))
        except OSError:
            continue
        if target and target not in expected_hashes:
            return False
    return True


def manifest_matches_download(
    manifest: Optional[download_manifest.Manifest],
    metadata: Optional[download_registry.DownloadMetadata],
) -> bool:
    files = frozenset(getattr(metadata, "scoped_files", ()) or ())
    if manifest is None or not files:
        return True
    if frozenset(file.path for file in manifest.expected_files) != files:
        return False
    hashes = frozenset(getattr(metadata, "progress_blob_hashes", ()) or ())
    return not hashes or hashes == frozenset(
        file.sha256 for file in manifest.expected_files if file.sha256
    )


def manifest_names_other_hashes(
    manifest: Optional[download_manifest.Manifest], expected_hashes: "frozenset[str]"
) -> bool:
    if manifest is None or not expected_hashes:
        return False
    recorded = [file.sha256 for file in manifest.expected_files or () if file.sha256]
    return any(sha not in expected_hashes for sha in recorded)


def _manifest_predates_job(
    manifest: download_manifest.Manifest, metadata: Optional[download_registry.DownloadMetadata]
) -> bool:
    """Unknown on either side counts as predating, leaving the hash check to decide."""
    claimed_at = float(getattr(metadata, "claimed_at", 0.0) or 0.0)
    if claimed_at <= 0:
        return True
    try:
        return datetime.fromisoformat(manifest.started_at).timestamp() < claimed_at
    except (TypeError, ValueError):
        return True


def _bytes_checked(registry, job_key: str) -> int:
    get_process = getattr(registry, "get_process", None)
    pid = getattr(get_process(job_key) if callable(get_process) else None, "pid", None)
    if not isinstance(pid, int):
        return 0
    return download_heartbeat.read(download_heartbeat.checked_path(pid)) or 0


def compute_snapshot_progress(
    *,
    repo_type: RepoType,
    repo_id: str,
    job_key: str,
    expected_bytes: int,
    hf_token: Optional[str],
    registry,
    metadata_resolver: SnapshotMetadataResolver,
    variant: Optional[str] = None,
    variant_file_matcher: Optional[VariantFileMatcher] = None,
    expected_files_resolver: Optional[SnapshotExpectedFilesResolver] = None,
    manifest_accepts: Optional[Callable[[download_manifest.Manifest], bool]] = None,
    manifest_before_transfer: bool = False,
) -> dict:
    """Blocking. manifest_before_transfer: the worker writes it first, so a running job without one reads only blobs."""
    empty = _empty_progress(expected_bytes)
    if not _is_valid_repo_id(repo_id):
        return empty

    job_state = registry.get_job(job_key).state
    force_active = job_state in {"running", "cancelling"}
    get_job_metadata = getattr(registry, "get_job_metadata", None)
    metadata = get_job_metadata(job_key) if callable(get_job_metadata) else None
    completed_baseline_bytes = max(
        0,
        int(getattr(metadata, "completed_baseline_bytes", 0) or 0),
    )
    metadata_hub_cache = getattr(metadata, "hub_cache", None)
    active_root = Path(metadata_hub_cache) if metadata_hub_cache else None

    expected_total = max(expected_bytes, 0)
    meta_total, expected_hashes = metadata_resolver(repo_id, hf_token)
    meta_total = max(0, meta_total)
    # A resolved variant total is exact; max() would keep a stale, larger hint forever.
    expected_total = (
        meta_total if variant is not None and meta_total > 0 else max(expected_total, meta_total)
    )

    scoped_files = frozenset(getattr(metadata, "scoped_files", ()) or ())
    if variant is not None and scoped_files:
        variant_file_matcher = lambda path, **_kwargs: path in scoped_files

    # Sibling quants share blobs/, so a variant never counts unscoped blobs.
    count_unscoped = variant is None
    # No hashes means the file set is unknown (offline, gated), not zero bytes.
    variant_file_set_unknown = variant is not None and not expected_hashes
    metadata_files: "_Lazy[tuple[download_manifest.ExpectedFile, ...]]" = _Lazy(
        lambda: (
            tuple(expected_files_resolver(repo_id, hf_token))
            if expected_files_resolver is not None
            else ()
        )
    )

    readings: list[tuple[int, int, Optional[str], bool, Optional[bool]]] = []
    # An unreadable cache root must read as unknown, or hydration retires the job as wiped.
    scan_errors: list = []
    cache_dirs = (
        preferred_repo_cache_dirs(
            repo_type,
            repo_id,
            force_active = force_active,
            active_root = active_root,
            scan_errors = scan_errors,
        )
        if active_root is not None
        else preferred_repo_cache_dirs(
            repo_type, repo_id, force_active = force_active, scan_errors = scan_errors
        )
    )
    for entry in cache_dirs:
        completed_bytes = 0
        # Keyed by blob: racing writers each download the whole file, so summing overshoots.
        partial_bytes: dict[str, int] = {}
        completed_hashes: set[str] = set()
        unattributable_partial = False
        cache_path = hf_cache_scan.resolve_hf_cache_realpath(entry)
        blobs_dir = entry / "blobs"
        try:
            # os.stat, not is_dir(): is_dir() turns an OSError into a measured absence.
            blobs_present = stat_module.S_ISDIR(os.stat(blobs_dir).st_mode)
        except FileNotFoundError:
            blobs_present = False
        except OSError as exc:
            scan_errors.append(exc)
            blobs_present = False
        if blobs_present:
            try:
                blob_entries = list(blobs_dir.iterdir())
            except OSError as exc:
                scan_errors.append(exc)
                blob_entries = []
            for f in blob_entries:
                try:
                    if not f.is_file():
                        continue
                    partial_hash = incomplete_blob_hash(f.name)
                    if partial_hash is not None:
                        if expected_hashes:
                            if partial_hash not in expected_hashes:
                                continue
                        elif not count_unscoped:
                            unattributable_partial = True
                            continue
                        partial_bytes[partial_hash] = max(
                            partial_bytes.get(partial_hash, 0), blob_bytes_present(f)
                        )
                    else:
                        if expected_hashes:
                            if f.name not in expected_hashes:
                                continue
                        elif not count_unscoped:
                            continue
                        completed_hashes.add(f.name)
                        completed_bytes += f.stat().st_size
                except OSError as exc:
                    scan_errors.append(exc)
                    continue
        # A finalized blob supersedes its partials; counting both pins progress at 0.99.
        for blob_hash in completed_hashes:
            partial_bytes.pop(blob_hash, None)
        # Largest partial wins: preferring the newest mtime oscillates between two live writers.
        in_progress_bytes = sum(partial_bytes.values())
        snapshot_dirs: "_Lazy[list[Path]]" = _Lazy(
            lambda entry = entry: _retained_snapshot_dirs(entry)
        )
        raw_manifest: "_Lazy[Optional[download_manifest.Manifest]]" = _Lazy(
            lambda entry = entry: _accepted_manifest(
                download_manifest.read_manifest(
                    repo_type, repo_id, variant, hub_cache = entry.parent
                ),
                manifest_accepts,
            )
        )
        entry_manifest: "_Lazy[Optional[download_manifest.Manifest]]" = _Lazy(
            lambda raw_manifest = raw_manifest: raw_manifest.get()
            if manifest_matches_download(raw_manifest.get(), metadata)
            # A manifest written after the claim is this job's even if the Hub head has moved.
            and not (
                force_active
                and variant is not None
                and manifest_names_other_hashes(raw_manifest.get(), expected_hashes)
                and _manifest_predates_job(raw_manifest.get(), metadata)
            )
            else None
        )
        manifest = entry_manifest.get() if variant is not None else None
        # Mid-update without a manifest, old same-named snapshot files would read as the new download.
        awaiting_manifest = (
            manifest_before_transfer and force_active and manifest is None and bool(expected_hashes)
        )
        if variant is not None and not awaiting_manifest:
            # Check every snapshot: the variant may be in an older one; hub 1.18 on Windows can move files straight there.
            on_disk = max(
                (
                    _variant_bytes_on_disk(
                        manifest,
                        snap,
                        variant_file_matcher,
                        frozenset(partial_bytes),
                    )
                    for snap in snapshot_dirs.get()
                    # A rejected manifest means an old pick: its same-named snapshot files are not ours.
                    if manifest_matches_download(raw_manifest.get(), metadata)
                    and (
                        not expected_hashes
                        or _snapshot_resolves_to(manifest, snap, expected_hashes)
                    )
                ),
                default = 0,
            )
            if expected_total > 0:
                on_disk = min(on_disk, expected_total)
            completed_bytes = max(completed_bytes, on_disk)
        # False only on positive evidence of absence; otherwise None, or hydration adopts a phantom.
        target_present: Optional[bool] = None
        if variant is not None and not variant_file_set_unknown:
            # Check materialized files: a finalized blob outlives a deleted snapshot symlink.
            scanned = _variant_present_in_any_snapshot(entry, variant_file_matcher)
            if scanned is not None:
                target_present = scanned or bool(in_progress_bytes)
            else:
                target_present = bool(completed_bytes or in_progress_bytes)
        elif variant is not None:
            scanned = _variant_present_in_any_snapshot(entry, variant_file_matcher)
            if scanned is not None:
                target_present = None if (not scanned and unattributable_partial) else scanned
        readings.append(
            (
                completed_bytes,
                in_progress_bytes,
                cache_path,
                _snapshot_complete_on_disk(
                    repo_type = repo_type,
                    repo_id = repo_id,
                    variant = variant,
                    entry = entry,
                    snapshot_dirs = snapshot_dirs,
                    entry_manifest = entry_manifest,
                    metadata_files = metadata_files,
                    expected_total = expected_total,
                    completed_bytes = completed_bytes,
                    in_progress_bytes = in_progress_bytes,
                    expected_hashes = expected_hashes,
                ),
                target_present,
            )
        )

    selected = max(
        readings,
        # complete_on_disk breaks byte-total ties, else root order can cap progress at 99%.
        key = lambda item: (item[0] + item[1], bool(item[3]), item[0]),
        default = None,
    )
    if selected is None:
        if scan_errors:
            return _empty_progress(expected_bytes, measured = False)
        return empty

    completed_bytes, in_progress_bytes, cache_path, complete_on_disk, target_present = selected
    presence = [reading[4] for reading in readings]
    if any(verdict is True for verdict in presence):
        target_present = True
    elif any(verdict is None for verdict in presence):
        target_present = None
    downloaded_bytes = completed_bytes + in_progress_bytes
    if force_active and expected_total > 0:
        # Files that another model already brought are read before anything is fetched.
        checked = _bytes_checked(registry, job_key)
        downloaded_bytes = max(downloaded_bytes, min(downloaded_bytes + checked, expected_total))
    scan_incomplete = bool(scan_errors)
    if scan_incomplete:
        if not target_present:
            target_present = None
    # Never let the baseline cover the whole total: the frontend evicts 0 of 0 B jobs.
    effective_baseline_bytes = (
        completed_baseline_bytes
        if (
            not complete_on_disk
            and completed_baseline_bytes <= completed_bytes
            and completed_baseline_bytes < expected_total
        )
        else 0
    )
    display_completed_bytes = max(0, completed_bytes - effective_baseline_bytes)
    display_downloaded_bytes = max(0, downloaded_bytes - effective_baseline_bytes)

    if expected_total <= 0:
        return {
            "downloaded_bytes": display_downloaded_bytes,
            "completed_bytes": display_completed_bytes,
            "complete_on_disk": False,
            "expected_bytes": 0,
            "progress": 0,
            "cache_path": cache_path,
            "target_present": target_present,
            "cache_measured": not scan_incomplete,
        }

    display_expected_total = max(0, expected_total - effective_baseline_bytes)
    if downloaded_bytes == 0:
        return {
            **empty,
            "expected_bytes": display_expected_total,
            "cache_path": cache_path,
            "target_present": target_present,
            "cache_measured": not scan_incomplete,
        }

    progress = (
        1.0
        if complete_on_disk
        else (
            min(display_downloaded_bytes / display_expected_total, 0.99)
            if display_expected_total > 0
            else 0
        )
    )
    if force_active:
        _log_progress_step(job_key, repo_id, variant, progress)
    return {
        "downloaded_bytes": display_downloaded_bytes,
        "completed_bytes": display_completed_bytes,
        "complete_on_disk": complete_on_disk,
        "expected_bytes": display_expected_total,
        "progress": round(progress, 3),
        "cache_path": cache_path,
        "target_present": target_present,
        "cache_measured": not scan_incomplete,
    }


def _accepted_manifest(
    manifest: Optional[download_manifest.Manifest],
    accepts: Optional[Callable[[download_manifest.Manifest], bool]],
) -> Optional[download_manifest.Manifest]:
    if manifest is None or accepts is None or accepts(manifest):
        return manifest
    return None


async def snapshot_progress_response(
    *,
    repo_type: RepoType,
    repo_id: str,
    job_key: str,
    expected_bytes: int,
    hf_token: Optional[str],
    registry,
    metadata_resolver: SnapshotMetadataResolver,
    variant: Optional[str] = None,
    variant_file_matcher: Optional[VariantFileMatcher] = None,
    expected_files_resolver: Optional[SnapshotExpectedFilesResolver] = None,
    manifest_accepts: Optional[Callable[[download_manifest.Manifest], bool]] = None,
    manifest_before_transfer: bool = False,
) -> dict:
    try:
        return await asyncio.to_thread(
            compute_snapshot_progress,
            repo_type = repo_type,
            repo_id = repo_id,
            job_key = job_key,
            expected_bytes = expected_bytes,
            hf_token = hf_token,
            registry = registry,
            metadata_resolver = metadata_resolver,
            variant = variant,
            variant_file_matcher = variant_file_matcher,
            expected_files_resolver = expected_files_resolver,
            manifest_accepts = manifest_accepts,
            manifest_before_transfer = manifest_before_transfer,
        )
    except Exception as e:
        logger.warning(
            "Error checking %s download progress for %s: %s: %s",
            repo_type,
            repo_id,
            type(e).__name__,
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        return _empty_progress(expected_bytes, measured = False)
