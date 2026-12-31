# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import stat
import threading
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import (
    TYPE_CHECKING,
    Awaitable,
    Callable,
    Hashable,
    NamedTuple,
    Optional,
    Sequence,
    TypeVar,
)

from loggers import get_logger
from utils.checkpoint_config import (
    RELEASE_WEIGHTS,
    has_checkpoint_config,
    holds_mistral_release,
)
from utils.scan_listing import (
    folder_entries,
    note_unreadable,
    relative_name,
    scan_bytes,
    scan_is_dir,
    scan_is_file,
    scan_resolve,
    scan_stat,
    scan_text,
    tree_entries,
)
from utils.scan_memo import in_scan_memo, invalidate_scan_memos, scan_asked, scan_memo

logger = get_logger(__name__)

from hub.utils.gguf import (
    gguf_variant_key,
    is_big_endian_gguf_path,
    is_gguf_filename,
    is_imatrix_filename,
    is_mmproj_filename,
    is_mtp_drafter_path,
)
from hub.utils.hf_tokens import (
    ANONYMOUS_CACHE_IDENTITY,
    HfTokenArg,
    is_anonymous,
    qualify_cache_identity,
)
from hub.utils.host_paths import scrub_paths, short_path_for_log
from hub.utils.state_dir import RepoType

from hub.utils import partial_verdict_cache
from hub.utils.hf_cache_state import (
    has_incomplete_blobs,
    hf_cache_roots,
    incomplete_blob_hash,
    is_leftover_ref_temp,
    iter_repo_cache_dirs,
    latest_snapshot_dir,
    repo_cache_dir_has_incomplete_blobs,
    snapshot_selection_key,
)
from utils.paths.path_utils import (
    drop_appledouble_metadata,
    is_appledouble_metadata,
    is_network_or_device_path,
)

if TYPE_CHECKING:
    from hub.utils.download_manifest import Manifest

# App cache mutations invalidate explicitly, so the TTL only bounds staleness from outside edits.
_HF_CACHE_SCANS_TTL_SECONDS = 15.0
_GGUF_SPLIT_RE = re.compile(r"-(\d{3,})-of-(\d{3,})(?=\.gguf$)", re.IGNORECASE)
_WEIGHT_SHARD_RE = re.compile(r"-(\d{3,})-of-(\d{3,})(?=\.(?:safetensors|bin)$)", re.IGNORECASE)
_hf_cache_scans_lock = threading.Lock()


@dataclass
class _HfCacheScanFlight:
    event: threading.Event
    epoch: int
    result: Optional[list] = None
    error: Optional[BaseException] = None


_hf_cache_scans_flight: Optional[_HfCacheScanFlight] = None
_hf_cache_scans_result: Optional[list] = None
_hf_cache_scans_cached_at: float = 0.0
# An invalidation mid-scan bumps the epoch, so that result is not cached or served to later callers.
_hf_cache_scans_epoch: int = 0

_T = TypeVar("_T")


# The longest any scan waits for others: a dead network folder must not block every list.
_SCAN_TURN_SECONDS = 3.0


class _ScanTurn:
    def __init__(self, kind: Hashable) -> None:
        self.kind = kind
        self.asked = scan_asked()
        self.started_at: Optional[float] = None
        self.ended = asyncio.Event()


_last_scan_turn: dict[asyncio.AbstractEventLoop, _ScanTurn] = {}
_flight_turns: dict[asyncio.Task, _ScanTurn] = {}


async def _in_turn(turn: _ScanTurn, factory: Callable[[], Awaitable[_T]]) -> _T:
    """Scans that run at once fight for the interpreter lock: together they take twice as long as in turn."""
    loop = asyncio.get_running_loop()
    before = _last_scan_turn.get(loop)
    _last_scan_turn[loop] = turn
    try:
        # A new scan of the same list replaces one that a change on disk has made worthless.
        if before is not None and before.kind != turn.kind:
            now = time.monotonic()
            running = 0.0 if before.started_at is None else now - before.started_at
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(before.ended.wait(), max(_SCAN_TURN_SECONDS - running, 0))
        turn.started_at = time.monotonic()
        with scan_memo(fresh = True, asked = turn.asked):
            return await factory()
    finally:
        turn.ended.set()
        if _last_scan_turn.get(loop) is turn:
            del _last_scan_turn[loop]


async def shared_scan(
    flights: dict[Hashable, asyncio.Task[_T]],
    key: Sequence[Hashable],
    factory: Callable[[], Awaitable[_T]],
) -> _T:
    flight_key = (asyncio.get_running_loop(), key)
    flight = flights.get(flight_key)
    if flight is None or flight.done():
        turn = _ScanTurn((id(flights), key[:1]))
        flight = asyncio.create_task(_in_turn(turn, factory))
        flights[flight_key] = flight
        _flight_turns[flight] = turn

        def clear(task: asyncio.Task[_T]) -> None:
            _flight_turns.pop(task, None)
            if flights.get(flight_key) is task:
                flights.pop(flight_key, None)
            if not task.cancelled():
                task.exception()

        flight.add_done_callback(clear)
    elif flight in _flight_turns:
        # A scan still waiting for its turn must be new enough for whoever joins it.
        _flight_turns[flight].asked = scan_asked()
    return await asyncio.shield(flight)


def invalidate_hf_cache_scans(*, sizes: bool = True) -> None:
    """Pass sizes=False for a Settings purge, which has already forgotten the caches it cleared."""
    global _hf_cache_scans_result, _hf_cache_scans_cached_at, _hf_cache_scans_epoch
    with _hf_cache_scans_lock:
        _hf_cache_scans_result = None
        _hf_cache_scans_cached_at = 0.0
        _hf_cache_scans_epoch += 1
        invalidate_scan_memos()
    partial_verdict_cache.invalidate()
    if sizes:
        try:
            from utils.cache_inventory import invalidate_cache_size
            for key in ("hf_hub", "hf_xet", "hf_datasets", "hf_assets"):
                invalidate_cache_size(key)
        except Exception:  # noqa: BLE001 - the Settings sizes are best effort
            pass
    try:
        from core.inference.audio_cpp_models import forget
    except Exception:  # noqa: BLE001 - no audio.cpp support, nothing memoized
        return
    forget()


def hf_cache_scans_epoch() -> int:
    with _hf_cache_scans_lock:
        return _hf_cache_scans_epoch


def all_hf_cache_scans() -> list:
    global _hf_cache_scans_flight, _hf_cache_scans_result, _hf_cache_scans_cached_at

    now = time.monotonic()
    with _hf_cache_scans_lock:
        if (
            _hf_cache_scans_result is not None
            and (now - _hf_cache_scans_cached_at) < _HF_CACHE_SCANS_TTL_SECONDS
        ):
            return list(_hf_cache_scans_result)
        start_epoch = _hf_cache_scans_epoch
        flight = _hf_cache_scans_flight
        # Coalesce only within one epoch, so post-mutation callers never get pre-mutation data.
        if flight is None or flight.epoch != start_epoch:
            flight = _HfCacheScanFlight(event = threading.Event(), epoch = start_epoch)
            _hf_cache_scans_flight = flight
            owner = True
        else:
            owner = False

    if not owner:
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        return list(flight.result or [])

    try:
        scans = _compute_all_hf_cache_scans()
        with _hf_cache_scans_lock:
            flight.result = scans
            if _hf_cache_scans_epoch == flight.epoch:
                _hf_cache_scans_result = scans
                _hf_cache_scans_cached_at = time.monotonic()
        return scans
    except Exception as exc:
        with _hf_cache_scans_lock:
            if _hf_cache_scans_epoch == flight.epoch:
                _hf_cache_scans_result = None
                _hf_cache_scans_cached_at = 0.0
            flight.error = exc
        raise
    finally:
        with _hf_cache_scans_lock:
            if _hf_cache_scans_flight is flight:
                _hf_cache_scans_flight = None
            flight.event.set()


def _cache_entries_to_ignore() -> frozenset:
    """Read from upstream because newer hub versions skip more OS files; the literal is the fallback."""
    try:
        from huggingface_hub.utils import _cache_manager
        names = getattr(_cache_manager, "FILES_TO_IGNORE", None)
        if names:
            return frozenset(names)
    except Exception:
        pass
    return frozenset({".DS_Store"})


_CACHE_ENTRIES_TO_IGNORE = _cache_entries_to_ignore()
_HF_REPO_TYPES = frozenset({"model", "dataset", "space"})


# Mirrors huggingface_hub's cache info classes; frozen because delete_revisions() set-diffs revisions.
@dataclass(frozen = True)
class _RecoveredFileInfo:
    file_name: str
    file_path: Path
    size_on_disk: int
    blob_path: Path
    blob_last_accessed: float
    blob_last_modified: float


@dataclass(frozen = True)
class _RecoveredRevisionInfo:
    commit_hash: str
    snapshot_path: Path
    size_on_disk: int
    files: frozenset
    refs: frozenset
    last_modified: float


@dataclass(frozen = True)
class _RecoveredRepoInfo:
    repo_id: str
    repo_type: str
    repo_path: Path
    size_on_disk: int
    nb_files: int
    revisions: frozenset
    last_accessed: float
    last_modified: float

    @property
    def refs(self) -> dict:
        return {ref: rev for rev in self.revisions for ref in rev.refs}


def _hf_repo_identity(repo_dir_name: str) -> Optional[tuple[str, str]]:
    if "--" not in repo_dir_name:
        return None
    repo_type, _, repo_id = repo_dir_name.partition("--")
    repo_type = repo_type[:-1]
    if repo_type not in _HF_REPO_TYPES or not repo_id:
        return None
    return repo_type, repo_id.replace("--", "/")


def _ref_files(entries: list[Path]) -> list[Path]:
    """Drops exFAT "._" metadata and leftover ref temp files, which are not branches."""
    return [
        entry
        for entry in drop_appledouble_metadata(entries)
        if not is_leftover_ref_temp(entry.name)
    ]


def _read_refs_by_commit(refs_dir: Path) -> Optional[dict[str, set[str]]]:
    refs_by_commit: dict[str, set[str]] = {}
    if not refs_dir.exists():
        return refs_by_commit
    if refs_dir.is_file():
        return None
    try:
        entries = _ref_files(sorted(refs_dir.rglob("*")))
    except OSError:
        return None
    for ref_path in entries:
        try:
            if ref_path.is_dir() or ref_path.name in _CACHE_ENTRIES_TO_IGNORE:
                continue
            commit = scan_text(ref_path)
        except (OSError, UnicodeDecodeError):
            return None
        refs_by_commit.setdefault(commit, set()).add(str(ref_path.relative_to(refs_dir)))
    return refs_by_commit


def _refs_metadata_count(refs_dir: Path) -> int:
    try:
        entries = list(refs_dir.rglob("*")) if refs_dir.is_dir() else []
    except OSError:
        return 0
    return len(entries) - len(_ref_files(entries))


def _recover_repo_dropped_by_scan(
    repo_dir: Path, *, scan_failed: bool = False
) -> Optional[_RecoveredRepoInfo]:
    identity = _hf_repo_identity(repo_dir.name)
    if identity is None:
        return None
    repo_type, repo_id = identity
    snapshots_dir = repo_dir / "snapshots"
    refs_by_commit = _read_refs_by_commit(repo_dir / "refs")
    if refs_by_commit is None:
        return None
    try:
        if not snapshots_dir.is_dir():
            return None
        snapshot_entries = sorted(snapshots_dir.iterdir())
    except OSError:
        return None

    blob_stats: dict[Path, object] = {}
    revisions: set[_RecoveredRevisionInfo] = set()
    dangling = dict(refs_by_commit)
    skipped = _refs_metadata_count(repo_dir / "refs")
    for snapshot in snapshot_entries:
        if snapshot.name in _CACHE_ENTRIES_TO_IGNORE:
            continue
        try:
            if not snapshot.is_dir():
                skipped += 1
                continue
            entries = drop_appledouble_metadata(sorted(snapshot.rglob("*")))
        except OSError:
            skipped += 1
            continue
        files: set[_RecoveredFileInfo] = set()
        for entry in entries:
            try:
                if entry.is_dir():
                    continue
                blob_path = entry.resolve()
                stat = blob_stats.get(blob_path) or blob_path.stat()
            except OSError:
                skipped += 1
                continue
            blob_stats[blob_path] = stat
            files.add(
                _RecoveredFileInfo(
                    file_name = entry.name,
                    file_path = entry,
                    size_on_disk = stat.st_size,
                    blob_path = blob_path,
                    blob_last_accessed = stat.st_atime,
                    blob_last_modified = stat.st_mtime,
                )
            )
        try:
            last_modified = (
                max(f.blob_last_modified for f in files) if files else snapshot.stat().st_mtime
            )
        except OSError:
            skipped += 1
            continue
        revisions.add(
            _RecoveredRevisionInfo(
                commit_hash = snapshot.name,
                snapshot_path = snapshot,
                size_on_disk = sum(blob_stats[blob].st_size for blob in {f.blob_path for f in files}),
                files = frozenset(files),
                refs = frozenset(dangling.pop(snapshot.name, set())),
                last_modified = last_modified,
            )
        )
    if not revisions:
        return None
    if not scan_failed and not dangling and not skipped:
        return None
    try:
        repo_stats = repo_dir.stat()
    except OSError:
        return None
    return _RecoveredRepoInfo(
        repo_id = repo_id,
        repo_type = repo_type,
        repo_path = repo_dir,
        size_on_disk = sum(stat.st_size for stat in blob_stats.values()),
        nb_files = len(blob_stats),
        revisions = frozenset(revisions),
        last_accessed = (
            max((stat.st_atime for stat in blob_stats.values()), default = repo_stats.st_atime)
        ),
        last_modified = (
            max((stat.st_mtime for stat in blob_stats.values()), default = repo_stats.st_mtime)
        ),
    )


def scan_repo_dir(repo_dir: Path) -> Optional[_RecoveredRepoInfo]:
    return _recover_repo_dropped_by_scan(repo_dir, scan_failed = True)


def _with_repos_dropped_by_scan(
    scan,
    cache_root: Path,
    *,
    scan_failed: bool = False,
):
    try:
        repo_dirs = sorted(entry for entry in cache_root.iterdir() if "--" in entry.name)
    except OSError:
        return scan
    known = getattr(scan, "repos", ())
    scanned: set[str] = set()
    for repo in known:
        try:
            scanned.add(str(Path(repo.repo_path).resolve(strict = False)))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            continue
    recovered: list[_RecoveredRepoInfo] = []
    for repo_dir in repo_dirs:
        try:
            if str(repo_dir.resolve(strict = False)) in scanned:
                continue
            entry = _recover_repo_dropped_by_scan(repo_dir, scan_failed = scan_failed)
        except (OSError, RuntimeError, ValueError):
            continue
        if entry is None:
            continue
        logger.info(
            "Recovered HF cache repo %s hidden by %s (%d revision(s) on disk)",
            entry.repo_id,
            "a failed cache scan"
            if scan_failed
            else (
                "a dangling ref" if _repo_has_a_dangling_ref(repo_dir) else "an unreadable entry"
            ),
            len(entry.revisions),
        )
        recovered.append(entry)
    if not recovered:
        return scan
    try:
        return replace(
            scan,
            repos = frozenset(known) | frozenset(recovered),
            size_on_disk = getattr(scan, "size_on_disk", 0)
            + sum(entry.size_on_disk for entry in recovered),
        )
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("Could not attach recovered HF cache repos: %s", scrub_paths(exc))
        return scan


def scan_of_repo(scan, repo_info):
    """Delete only via this: delete_revisions takes the first repo holding a hash, and hashes can repeat."""
    return replace(scan, repos = frozenset((repo_info,)))


@in_scan_memo
def _compute_all_hf_cache_scans() -> list:
    from huggingface_hub import HFCacheInfo, scan_cache_dir

    scans: list = []
    for cache_root in hf_cache_roots():
        try:
            scan = scan_cache_dir(cache_dir = str(cache_root))
            if getattr(scan, "warnings", None):
                scan = _with_repos_dropped_by_scan(scan, cache_root)
            scans.append(scan)
        except Exception as exc:
            logger.warning(
                "Could not scan HF cache %s: %s", short_path_for_log(cache_root), scrub_paths(exc)
            )
            empty_fields = dict(size_on_disk = 0, repos = frozenset(), warnings = [])
            if any(field.name == "incomplete_files" for field in fields(HFCacheInfo)):
                empty_fields["incomplete_files"] = frozenset()
            try:
                recovered = _with_repos_dropped_by_scan(
                    HFCacheInfo(**empty_fields),
                    cache_root,
                    scan_failed = True,
                )
            except Exception as recovery_exc:
                logger.debug("HF cache recovery failed: %s", scrub_paths(recovery_exc))
                continue
            if recovered.repos:
                scans.append(recovered)
    return scans


def scan_folder_hf_caches(folder: Path) -> list[Path]:
    hub = folder / "hub"
    try:
        return [folder, hub] if hub.is_dir() else [folder]
    except OSError:
        return [folder]


def default_ref_snapshot(repo_dir: Path) -> Optional[Path]:
    """from_pretrained(repo_id) loads this snapshot, so the repo id is safe only if the row's snapshot matches it."""
    ref_path = repo_dir / "refs" / "main"
    try:
        # No strip: huggingface_hub matches raw ref contents to the dir name.
        commit = scan_text(ref_path)
    except (OSError, UnicodeDecodeError):
        return None
    if not commit:
        return None
    snapshot = repo_dir / "snapshots" / commit
    try:
        if not scan_is_dir(snapshot):
            return None
        return scan_resolve(snapshot)
    except (OSError, ValueError):
        return None


def token_fingerprint(hf_token: HfTokenArg) -> str:
    if is_anonymous(hf_token):
        return ANONYMOUS_CACHE_IDENTITY
    if not hf_token:
        return ""
    # The same token under a different cache authorization must not share verdicts.
    return qualify_cache_identity(hf_token, hashlib.sha256(hf_token.encode()).hexdigest()[:16])


def resolve_hf_cache_realpath(repo_dir: Path) -> Optional[str]:
    try:
        return str(scan_resolve(latest_snapshot_dir(repo_dir) or repo_dir))
    except Exception:
        return None


def main_or_newest_checkpoint(repo_dir: Path, newest: Optional[Path]) -> Optional[Path]:
    """refs/main beats newest only if both hold whole safetensors and newest has no GGUF; mtime can mislead."""
    main = default_ref_snapshot(repo_dir)
    if main is None or newest is None:
        return newest

    def whole(snapshot: Path) -> bool:
        weights = any(
            p.suffix == ".safetensors"
            and _weight_family_kind(p.name) == "base"
            and not p.name.startswith("._")
            for p in snapshot.iterdir()
        )
        return (
            weights
            and has_checkpoint_config(snapshot)
            and snapshot_holds_a_complete_payload(snapshot, quants = False)
        )

    try:
        if main == scan_resolve(newest) or _offered_gguf_quants(newest):
            return newest
        return main if whole(main) and whole(newest) else newest
    except OSError:
        return newest


def resolve_snapshot_dir_for_scan(
    repo_type: str,
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    if repo_cache_dir is not None:
        latest = latest_snapshot_dir(repo_cache_dir)
        if latest is None:
            return None
        try:
            return scan_resolve(latest)
        except OSError:
            return None
    for repo_dir in iter_repo_cache_dirs(repo_type, repo_id):
        latest = latest_snapshot_dir(repo_dir)
        if latest is None:
            continue
        try:
            return scan_resolve(latest)
        except OSError:
            continue
    return None


def _compose_partial(*signals: Callable[[], bool]) -> bool:
    return any(signal() for signal in signals)


def _hub_cache_for_repo_dir(repo_cache_dir: Optional[Path]) -> Optional[Path]:
    return repo_cache_dir.parent if repo_cache_dir is not None else None


def _legacy_partial(
    repo_type: str,
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
) -> bool:
    if repo_cache_dir is not None:
        return repo_cache_dir_has_incomplete_blobs(repo_cache_dir)
    return has_incomplete_blobs(repo_type, repo_id)


def _repo_cache_dir_incomplete_hashes(repo_cache_dir: Path) -> set[str]:
    hashes: set[str] = set()
    try:
        entries = folder_entries(repo_cache_dir / "blobs")
    except OSError:
        return hashes
    for blob in entries:
        blob_hash = incomplete_blob_hash(blob.name)
        try:
            if blob_hash is not None and blob.is_file():
                hashes.add(blob_hash)
        except OSError:
            continue
    return hashes


def _repo_cache_dir_has_non_gguf_broken_snapshot_symlinks(
    repo_cache_dir: Path, snapshot_dir: Optional[Path] = None
) -> bool:
    target = snapshot_dir if snapshot_dir is not None else latest_snapshot_dir(repo_cache_dir)
    if target is None:
        return False
    for entry in tree_entries(target):
        try:
            if entry.is_broken_link() and not is_gguf_filename(entry.name):
                return True
        except OSError:
            continue
    return False


def _is_latest_snapshot(repo_cache_dir: Path, snapshot_dir: Path) -> bool:
    latest = latest_snapshot_dir(repo_cache_dir)
    if latest is None:
        return False
    try:
        return scan_resolve(latest) == scan_resolve(snapshot_dir)
    except OSError:
        return latest == snapshot_dir


def _default_ref_names_an_absent_snapshot(repo_cache_dir: Path) -> bool:
    """A missing refs/main does not count as naming an absent snapshot: commit-pinned fetches never write one."""
    ref_path = repo_cache_dir / "refs" / "main"
    try:
        commit = scan_text(ref_path)
    except (OSError, UnicodeDecodeError):
        return False
    if not commit:
        return False
    try:
        return not scan_is_dir(repo_cache_dir / "snapshots" / commit)
    except (OSError, ValueError):
        return False


def repo_id_will_not_resolve(repo_cache_dir: Path) -> bool:
    return _default_ref_names_an_absent_snapshot(repo_cache_dir)


def default_ref_offers_no_whole_quant(repo_cache_dir: Path) -> bool:
    snapshot = default_ref_snapshot(repo_cache_dir)
    if snapshot is None:
        return False
    offered = _offered_gguf_quants(snapshot)
    if not offered:
        return False
    return not (offered & _completed_gguf_variants(snapshot))


def _repo_has_a_dangling_ref(repo_cache_dir: Path) -> bool:
    """Checks every ref, not only refs/main, because recovery is not limited to it."""
    refs_by_commit = _read_refs_by_commit(repo_cache_dir / "refs")
    if refs_by_commit is None:
        return False
    snapshots_dir = repo_cache_dir / "snapshots"
    for commit in refs_by_commit:
        try:
            if not (snapshots_dir / commit).is_dir():
                return True
        except (OSError, ValueError):
            return False
    return False


def repo_signal_applies_to_snapshot(
    repo_cache_dir: Optional[Path], snapshot_dir: Optional[Path]
) -> bool:
    return _repo_signal_applies_to_snapshot(repo_cache_dir, snapshot_dir)


def _repo_signal_applies_to_snapshot(
    repo_cache_dir: Optional[Path],
    snapshot_dir: Optional[Path],
    *,
    quants: Optional[bool] = None,
) -> bool:
    """Repo-wide partial signals hit the newest or an unservable snapshot; if refs/main dangles, only unservable."""
    if repo_cache_dir is None or snapshot_dir is None:
        return True
    if _default_ref_names_an_absent_snapshot(repo_cache_dir):
        return _snapshot_cannot_serve_its_payload(snapshot_dir, quants = quants)
    return _is_latest_snapshot(repo_cache_dir, snapshot_dir) or (
        _snapshot_cannot_serve_its_payload(snapshot_dir, quants = quants)
    )


def _gguf_variant_manifests(
    repo_id: str,
    repo_cache_dir: Optional[Path],
    variant_state = None,
):
    from hub.utils import download_manifest

    if variant_state is not None:
        yield from variant_state.manifests()
        return
    hub_cache = _hub_cache_for_repo_dir(repo_cache_dir)
    for variant, _path in download_manifest.iter_variant_manifests(
        "model", repo_id, hub_cache = hub_cache
    ):
        yield (
            variant,
            download_manifest.read_manifest("model", repo_id, variant, hub_cache = hub_cache),
        )


def _gguf_variant_manifest_blob_hashes(
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
    variant_state = None,
) -> frozenset[str]:
    hashes: set[str] = set()
    for _variant, manifest in _gguf_variant_manifests(repo_id, repo_cache_dir, variant_state):
        if manifest is None:
            continue
        for expected in manifest.expected_files:
            if expected.sha256 and is_gguf_filename(expected.path):
                hashes.add(expected.sha256)
    return frozenset(hashes)


def _repo_cache_dir_has_snapshot_legacy_partial(
    repo_cache_dir: Path,
    *,
    ignored_blob_hashes: frozenset[str],
    snapshot_dir: Optional[Path] = None,
) -> bool:
    if _repo_cache_dir_has_non_gguf_broken_snapshot_symlinks(repo_cache_dir, snapshot_dir):
        return True
    # Judged on this row's weights alone: a torn quant beside them is another row's payload.
    if snapshot_dir is not None and not _repo_signal_applies_to_snapshot(
        repo_cache_dir, snapshot_dir, quants = False
    ):
        return False
    incomplete_hashes = _repo_cache_dir_incomplete_hashes(repo_cache_dir)
    return any(blob_hash not in ignored_blob_hashes for blob_hash in incomplete_hashes)


def _snapshot_legacy_partial(
    repo_type: str,
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
    snapshot_dir: Optional[Path] = None,
    variant_state = None,
) -> bool:
    if repo_type != "model":
        return _legacy_partial(repo_type, repo_id, repo_cache_dir)
    ignored_hashes = _gguf_variant_manifest_blob_hashes(
        repo_id,
        repo_cache_dir,
        variant_state,
    )
    if repo_cache_dir is not None:
        return _repo_cache_dir_has_snapshot_legacy_partial(
            repo_cache_dir,
            ignored_blob_hashes = ignored_hashes,
            snapshot_dir = snapshot_dir,
        )
    return any(
        _repo_cache_dir_has_snapshot_legacy_partial(
            entry,
            ignored_blob_hashes = ignored_hashes,
        )
        for entry in iter_repo_cache_dirs(repo_type, repo_id)
    )


_UNJUDGEABLE_FAMILY = object()


def _completed_gguf_variants(snapshot_dir: Optional[Path]) -> set[str]:
    if snapshot_dir is None:
        return set()
    from core.inference.engram_tables import table_shard_skipped
    from hub.utils.gguf import _resolve_gguf_dir

    snapshot_dir = _resolve_gguf_dir(snapshot_dir) or snapshot_dir
    split_groups: dict[str, dict[tuple[str, str, int], set[int]]] = {}
    split_paths: dict[tuple[str, tuple[str, str, int], int], Path] = {}
    # Sorted because lister and loader take the first file; None means the name has no shard total.
    selected: dict[str, object] = {}
    for entry in sorted(tree_entries(snapshot_dir), key = lambda entry: entry.path):
        path = entry.path
        if not is_gguf_filename(entry.name):
            continue
        try:
            if not entry.is_file():
                continue
            empty = entry.stat().st_size <= 0
        except OSError:
            continue
        rel = relative_name(path, snapshot_dir)
        if is_mmproj_filename(rel) or is_mtp_drafter_path(rel) or is_imatrix_filename(rel):
            continue
        # AppleDouble sidecars must not vouch for shards of a torn set.
        if is_appledouble_metadata(path):
            continue
        quant = gguf_variant_key(rel)
        # Judge big-endian with the loader's quant label; the two extractors disagree on some names.
        from utils.models.model_config import _extract_quant_label as _loader_quant

        if is_big_endian_gguf_path(rel, _loader_quant(rel)):
            continue
        if empty:
            # The resolver still opens this file, so a zero-byte first pick is unjudgeable.
            selected.setdefault(quant, _UNJUDGEABLE_FAMILY)
            continue
        split = _GGUF_SPLIT_RE.search(path.name)
        if split is None:
            selected.setdefault(quant, None)
            continue
        index = int(split.group(1))
        total = int(split.group(2))
        if index <= 0 or total <= 0 or index > total:
            selected.setdefault(quant, _UNJUDGEABLE_FAMILY)
            continue
        family = (
            path.parent.relative_to(snapshot_dir).as_posix(),
            path.name[: split.start()],
            total,
        )
        split_groups.setdefault(quant, {}).setdefault(family, set()).add(index)
        split_paths.setdefault((quant, family, index), path)
        selected.setdefault(quant, family)
    complete: set[str] = set()
    for quant, family in selected.items():
        if family is None:
            complete.add(quant)
        elif isinstance(family, tuple):
            indices = split_groups.get(quant, {}).get(family) or set()
            if _shard_family_is_whole(family, indices) or (
                1 in indices
                and table_shard_skipped(
                    [split_paths[(quant, family, i)] for i in sorted(indices)], family[2]
                )
            ):
                complete.add(quant)
    return complete


def _offered_gguf_quants(snapshot_dir: Path) -> set[str]:
    from hub.utils.gguf import list_local_gguf_variants
    try:
        variants, _ = list_local_gguf_variants(str(snapshot_dir))
        return {v.quant for v in variants if getattr(v, "quant", None)}
    except Exception:
        return set()


# The name each loader opens first; nothing else under that suffix is a fallback.
_LOADER_WEIGHT_NAMES = {
    "base": {".safetensors": "model.safetensors", ".bin": "pytorch_model.bin"},
    "adapter": {".safetensors": "adapter_model.safetensors", ".bin": "adapter_model.bin"},
}


def _weight_family_kind(name: str) -> Optional[str]:
    # Local import: hub.services imports hub.utils.
    from hub.services.models.common import (
        _is_adapter_weight_name,
        _is_transformers_bin_weight_name,
        _is_transformers_safetensors_weight_name,
    )

    if _is_adapter_weight_name(name):
        return "adapter"
    if _is_transformers_safetensors_weight_name(name) or _is_transformers_bin_weight_name(name):
        return "base"
    return None


class _SnapshotPayload(NamedTuple):
    model_format: Optional[str]
    # Shard families per kind, keyed on (dir, prefix, total, suffix).
    groups: dict
    # Per-kind files naming no shard total, i.e. a family of one.
    whole: dict
    unreadable_config_formats: frozenset
    unloadable_families: frozenset
    # Shard families the loader never looks for, so it moves on to the next name.
    invisible_families: frozenset
    # Kinds whose payload is here but names no family this walk groups.
    ungrouped: frozenset
    empty_ungrouped: frozenset
    empty_whole: dict
    # Kinds with weights under a subdirectory no loader opens.
    nested: frozenset
    root_indexes: frozenset
    unusable_root_indexes: frozenset
    # Kinds whose root payload no loader opens by name.
    unreachable_root: frozenset


def _root_file_is_empty(snapshot_dir: Path, name: str) -> Optional[bool]:
    """None if not a root file, else whether empty; the filesystem decides case sensitivity."""
    path = snapshot_dir / name
    try:
        if not scan_is_file(path):
            return None
        return scan_stat(path).st_size <= 0
    except OSError:
        return None


def _required_config_is_unreadable(path: Path, empty: bool) -> bool:
    if empty:
        return True
    try:
        return not isinstance(json.loads(scan_bytes(path)), dict)
    except OSError:
        note_unreadable(path)
        return True
    except ValueError:
        return True


def _shard_family_is_whole(family: tuple, indices: set) -> bool:
    """No range(total): the total comes from a filename and may be huge."""
    total = family[2]
    return bool(indices) and len(indices) == total and min(indices) == 1 and max(indices) == total


def _weight_shard_family(snapshot_dir: Path, path: Path, match) -> tuple:
    """Suffix is in the key so .safetensors and .bin half sets never merge; bad indices still count."""
    return (
        relative_name(path, snapshot_dir).rpartition("/")[0] or ".",
        path.name[: match.start()],
        int(match.group(2)),
        path.suffix.lower(),
    )


def _snapshot_payload(snapshot_dir: Path) -> Optional[_SnapshotPayload]:
    from hub.services.models.common import (
        _classify_non_gguf_model_format,
        _is_adapter_weight_name,
        _is_checkpoint_weight_name,
        _is_discoverable_ungrouped_weight_name,
        _is_training_artefact_name,
        _is_transformers_safetensors_weight_name,
    )

    flags = dict.fromkeys(
        (
            "has_config",
            "has_adapter_config",
            "has_adapter_weights",
            "has_safetensors",
            "has_transformers_safetensors",
            "has_checkpoint_weights",
        ),
        False,
    )
    groups: dict[str, dict[tuple[str, str, int, str], set[int]]] = {"base": {}, "adapter": {}}
    whole: dict[str, set[str]] = {"base": set(), "adapter": set()}
    shard_names: dict[tuple[str, str, int, str], set[str]] = {}
    ungrouped: set[str] = set()
    empty_whole: dict[str, set[str]] = {"base": set(), "adapter": set()}
    empty_ungrouped: set[str] = set()
    nested: set[str] = set()
    unreachable_root: set[str] = set()
    unreadable: set[str] = set()
    root = os.fspath(snapshot_dir)
    for entry in tree_entries(snapshot_dir):
        path = entry.path
        name = path.name.lower()
        if is_gguf_filename(name) or is_appledouble_metadata(path):
            continue
        try:
            if not entry.is_file():
                continue
            empty = entry.stat().st_size <= 0
        except OSError:
            continue
        at_root = os.path.dirname(path) == root
        if name in ("config.json", "adapter_config.json"):
            continue
        if empty:
            # The loader picks a name by existence, so it opens a zero-byte weight and fails.
            empty_kind = _weight_family_kind(path.name)
            empty_match = _WEIGHT_SHARD_RE.search(path.name)
            if empty_kind is None:
                if (
                    not _is_adapter_weight_name(name)
                    and not _is_training_artefact_name(name)
                    and (name.endswith(".safetensors") or _is_checkpoint_weight_name(name))
                ):
                    if at_root:
                        empty_ungrouped.add("base")
                    else:
                        nested.add("base")
                continue
            if empty_match is None:
                if at_root:
                    empty_whole[empty_kind].add(name)
                else:
                    nested.add(empty_kind)
                continue
            empty_family = _weight_shard_family(snapshot_dir, path, empty_match)
            groups[empty_kind].setdefault(empty_family, set())
            shard_names.setdefault(empty_family, set()).add(path.name)
            continue
        is_adapter = _is_adapter_weight_name(name)
        base_evidence = False
        if is_adapter:
            flags["has_adapter_weights"] = True
        elif name.endswith(".safetensors") and not _is_training_artefact_name(name):
            flags["has_safetensors"] = True
            base_evidence = True
            if _is_transformers_safetensors_weight_name(name):
                flags["has_transformers_safetensors"] = True
        if _is_checkpoint_weight_name(name) and not _is_training_artefact_name(name):
            flags["has_checkpoint_weights"] = True
            base_evidence = not is_adapter
        kind = _weight_family_kind(path.name)
        if kind is None:
            if base_evidence:
                if not at_root:
                    nested.add("base")
                elif _is_discoverable_ungrouped_weight_name(name):
                    ungrouped.add("base")
                else:
                    unreachable_root.add("base")
            continue
        match = _WEIGHT_SHARD_RE.search(path.name)
        if match is None:
            # Only the root copy is the name the loader opens, so a nested one proves nothing.
            if at_root:
                whole[kind].add(name)
            else:
                nested.add(kind)
            continue
        family = _weight_shard_family(snapshot_dir, path, match)
        if not at_root:
            nested.add(kind)
        groups[kind].setdefault(family, set()).add(int(match.group(1)))
        shard_names.setdefault(family, set()).add(path.name)
    for config_name, formats in (
        ("config.json", ("safetensors", "checkpoint")),
        ("adapter_config.json", ("adapter",)),
    ):
        config_empty = _root_file_is_empty(snapshot_dir, config_name)
        if config_empty is None:
            continue
        flags["has_config" if config_name == "config.json" else "has_adapter_config"] = True
        if _required_config_is_unreadable(snapshot_dir / config_name, config_empty):
            unreadable.update(formats)
    base_weights = _LOADER_WEIGHT_NAMES["base"]
    if holds_mistral_release(snapshot_dir):
        flags["has_config"] = True
        base_weights = {".safetensors": RELEASE_WEIGHTS}
    model_format = _classify_non_gguf_model_format(**flags, trusted_hf_cache_repo = False)
    # from_pretrained never globs: unindexed shards neither serve nor veto, but a bad index fails.
    unloadable: set = set()
    invisible: set = set()
    root_indexes: set[str] = set()
    unusable_root_indexes: set[str] = set()
    parsed: dict[Path, object] = {}

    def index_shards(index_path: Path):
        if index_path not in parsed:
            parsed[index_path] = _read_index_shards(index_path)
        return parsed[index_path]

    for suffix, canonical in base_weights.items():
        index_path = snapshot_dir / f"{canonical}.index.json"
        try:
            if not scan_is_file(index_path):
                continue
        except OSError:
            continue
        root_indexes.add(suffix)
        if _index_cannot_serve_its_shards(index_path, set(), index_shards(index_path)):
            unusable_root_indexes.add(suffix)
    for family in groups["base"]:
        canonical = base_weights.get(family[3])
        index_path = snapshot_dir / family[0] / f"{canonical}.index.json"
        try:
            present = canonical is not None and scan_is_file(index_path)
        except OSError:
            present = False
        if not present:
            invisible.add(family)
        elif _index_cannot_serve_its_shards(
            index_path, shard_names.get(family, set()), index_shards(index_path)
        ):
            unloadable.add(family)
    # peft resolves only the singular adapter_model.*, never a numbered adapter set.
    invisible |= set(groups["adapter"])
    return _SnapshotPayload(
        model_format,
        groups,
        whole,
        frozenset(unreadable),
        frozenset(unloadable),
        frozenset(invisible),
        frozenset(ungrouped),
        frozenset(empty_ungrouped),
        empty_whole,
        frozenset(nested),
        frozenset(root_indexes),
        frozenset(unusable_root_indexes),
        frozenset(unreachable_root),
    )


def _index_cannot_serve_its_shards(
    index_path: Path,
    family_files: set[str],
    shards: object = None,
) -> bool:
    """The loader opens exactly the weight_map names, silently dropping unlisted shards."""
    if shards is None:
        shards = _read_index_shards(index_path)
    if shards is False:
        return True
    named = {shard.name for shard in shards}
    return not family_files <= named and not named.isdisjoint(family_files)


_PLAIN_NAME_RE = re.compile(r"\w[\w.-]*")


def _read_index_shards(index_path: Path):
    try:
        if not scan_is_file(index_path) or scan_stat(index_path).st_size <= 0:
            return False
        with index_path.open(encoding = "utf-8") as handle:
            index = json.load(handle)
    except OSError:
        note_unreadable(index_path)
        return False
    except (UnicodeDecodeError, ValueError, RecursionError):
        # RecursionError escapes callers' fail-open guards, and the loader could not parse such an index.
        return False
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    try:
        names = set(weight_map.values())
    except TypeError:
        return False
    shards: set[PurePosixPath] = set()
    for shard in names:
        if not isinstance(shard, str) or not shard:
            return False
        if _PLAIN_NAME_RE.fullmatch(shard):
            shards.add(PurePosixPath(shard))
            continue
        parts = PurePosixPath(shard.replace("\\", "/"))
        # PurePosixPath reads "C:/x" as relative, but on Windows the join would replace the index dir.
        windows = PureWindowsPath(shard)
        if parts.is_absolute() or ".." in parts.parts or windows.is_absolute() or windows.drive:
            return False
        shards.add(parts)
    for shard in shards:
        try:
            shard_stat = scan_stat(index_path.parent / shard)
            if not stat.S_ISREG(shard_stat.st_mode) or shard_stat.st_size <= 0:
                return False
        except (OSError, ValueError):
            return False
    # An index must list its whole numbered set; the loader silently drops what it omits.
    declared: dict[tuple[str, str, int], set[int]] = {}
    for shard in shards:
        match = _WEIGHT_SHARD_RE.search(shard.name)
        if match is None:
            continue
        key = (str(shard.parent), shard.name[: match.start()], int(match.group(2)))
        declared.setdefault(key, set()).add(int(match.group(1)))
    if any(total <= 0 or len(seen) < total for (_d, _p, total), seen in declared.items()):
        return False
    return shards


def _snapshot_lacks_a_complete_weight_family(snapshot_dir: Path) -> bool:
    """Only the classified format's family is judged; a snapshot can hold both config kinds."""
    payload = _snapshot_payload(snapshot_dir)
    if payload is None:
        return False
    if payload.model_format in payload.unreadable_config_formats:
        return True
    wanted = "adapter" if payload.model_format == "adapter" else "base"
    other = "base" if wanted == "adapter" else "adapter"
    order = (wanted, other)
    for kind in order:
        # Loaders try safetensors before .bin and never fall back, so judge in that order.
        unreachable = False
        for suffix in (".safetensors", ".bin"):
            selected = _LOADER_WEIGHT_NAMES[kind][suffix]
            # Probed, not matched: the walk folds case and would accept MODEL.SAFETENSORS.
            canonical_empty = _root_file_is_empty(snapshot_dir, selected)
            if canonical_empty is True:
                return kind == wanted or wanted not in payload.ungrouped
            if canonical_empty is False:
                return kind != wanted and wanted not in payload.ungrouped
            # from_pretrained reads the snapshot root; subdirectory layouts are carried by ungrouped.
            if kind == "base" and suffix in payload.root_indexes:
                # The loader takes this index and never tries the next name, so judge the index's contents.
                if suffix in payload.unusable_root_indexes:
                    return kind == wanted or wanted not in payload.ungrouped
                return kind != wanted and wanted not in payload.ungrouped
            families = {
                family: indices
                for family, indices in payload.groups[kind].items()
                if family[3] == suffix and family[0] in ("", ".")
            }
            if not families:
                if any(
                    root.endswith(suffix)
                    for root in payload.whole[kind] | payload.empty_whole[kind]
                ):
                    unreachable = True
                continue
            if all(family in payload.invisible_families for family in families):
                unreachable = True
                continue
            # An unloadable family is incomplete, not a veto: a whole one beside it still serves.
            return all(
                not _shard_family_is_whole(family, indices) or family in payload.unloadable_families
                for family, indices in families.items()
            )
        # Nested weights decide only when the root offered nothing of this kind.
        if unreachable or (
            kind == wanted and kind in payload.nested and kind not in payload.ungrouped
        ):
            return True
    # An ungroupable payload is evidence only when alone and empty or unreachable.
    return (
        wanted in payload.empty_ungrouped or wanted in payload.unreachable_root
    ) and wanted not in payload.ungrouped


def _snapshot_cannot_serve_its_payload(
    snapshot_dir: Optional[Path], *, quants: Optional[bool] = None
) -> bool:
    if snapshot_dir is None:
        return False
    if quants is not False:
        offered = _offered_gguf_quants(snapshot_dir)
        if offered:
            return not (offered & _completed_gguf_variants(snapshot_dir))
        if quants:
            # A quant row with no quant here: its evidence is pooled across revisions.
            return False
    return _snapshot_lacks_a_complete_weight_family(snapshot_dir)


def _recovered_snapshot_cannot_serve(
    repo_cache_dir: Optional[Path],
    snapshot_dir: Optional[Path],
    *,
    quants: Optional[bool] = None,
) -> bool:
    """For dangling refs only: markers may be missing, so the snapshot's contents are the evidence."""
    if repo_cache_dir is None or snapshot_dir is None:
        return False
    if not _repo_has_a_dangling_ref(repo_cache_dir):
        return False
    return _snapshot_cannot_serve_its_payload(snapshot_dir, quants = quants)


def snapshot_holds_a_complete_payload(
    snapshot_dir: Optional[Path], *, quants: Optional[bool] = None
) -> bool:
    if snapshot_dir is None:
        return False
    return not _snapshot_cannot_serve_its_payload(snapshot_dir, quants = quants)


def recovered_repo_is_unusable_by_repo_id(repo_info) -> bool:
    """For callers that only pass repo_id, such as /api/models/cached-models."""
    if not isinstance(repo_info, _RecoveredRepoInfo):
        return False
    repo_path = getattr(repo_info, "repo_path", None)
    if repo_path is None:
        return True
    landing = default_ref_snapshot(repo_path)
    if landing is None:
        return True
    if _snapshot_cannot_serve_its_payload(landing):
        return True
    # Weights pool across revisions, so refs/main's directory must classify on its own.
    if _offered_gguf_quants(landing):
        return False
    payload = _snapshot_payload(landing)
    return payload is None or payload.model_format is None


def snapshot_variants_all_complete(snapshot: str) -> bool:
    from hub.utils.gguf import list_local_gguf_variants
    try:
        variants, _ = list_local_gguf_variants(snapshot)
        offered = {v.quant for v in variants if getattr(v, "quant", None)}
        if not offered:
            return False
        return offered <= _completed_gguf_variants(Path(snapshot))
    except Exception:
        return False


def snapshot_has_complete_variants(snapshot: str) -> bool:
    """One complete quant suffices; every load-id pin uses this to match the variants offered."""
    from hub.utils.gguf import list_local_gguf_variants
    try:
        variants, _ = list_local_gguf_variants(snapshot)
        offered = {v.quant for v in variants if getattr(v, "quant", None)}
        if not offered:
            return False
        return bool(offered & _completed_gguf_variants(Path(snapshot)))
    except Exception:
        return False


def snapshot_has_gguf_projector(snapshot: Optional[Path]) -> bool:
    if snapshot is None:
        return False
    from hub.utils.gguf import list_local_gguf_variants
    try:
        return bool(list_local_gguf_variants(str(snapshot))[1])
    except Exception:
        return False


def complete_snapshot_variants(snapshot: str) -> set[str]:
    try:
        return _completed_gguf_variants(Path(snapshot))
    except (OSError, RuntimeError, ValueError):
        return set()


def _manifest_partial(
    repo_type: RepoType,
    repo_id: str,
    variant: Optional[str] = None,
    snapshot_dir: Optional[Path] = None,
    repo_cache_dir: Optional[Path] = None,
    variant_state = None,
) -> bool:
    from hub.utils import download_manifest

    manifest = (
        variant_state.manifest_for(variant)
        if variant_state is not None and variant is not None
        else download_manifest.read_manifest(
            repo_type,
            repo_id,
            variant,
            hub_cache = _hub_cache_for_repo_dir(repo_cache_dir),
        )
    )
    if manifest is None:
        return False
    resolved = (
        snapshot_dir
        if snapshot_dir is not None
        else resolve_snapshot_dir_for_scan(repo_type, repo_id, repo_cache_dir)
    )
    if resolved is None:
        return True
    if repo_type == "model" and variant is not None:
        if download_manifest.verify_against_disk(manifest, resolved).ok:
            return False
        for candidate in _manifest_snapshot_dirs(repo_type, repo_id, repo_cache_dir):
            if candidate == resolved:
                continue
            if download_manifest.verify_against_disk(manifest, candidate).ok:
                return False
        return True
    return not download_manifest.verify_against_disk(manifest, resolved).ok


def _manifest_snapshot_dirs(
    repo_type: RepoType,
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
) -> list[Path]:
    repo_dirs = (
        [repo_cache_dir]
        if repo_cache_dir is not None
        else list(iter_repo_cache_dirs(repo_type, repo_id))
    )
    snapshots: list[Path] = []
    seen: set[str] = set()
    for repo_dir in repo_dirs:
        if repo_dir is None:
            continue
        snapshots_dir = repo_dir / "snapshots"
        try:
            if not snapshots_dir.is_dir():
                continue
            entries = list(snapshots_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
                resolved = entry.resolve()
            except OSError:
                continue
            key = str(resolved)
            if key in seen:
                continue
            seen.add(key)
            snapshots.append(resolved)
    return snapshots


_COMPONENT_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".gguf"})
_SUPPORTING_COMPONENT_DIRS = frozenset(
    {"text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4", "vae"}
)


def snapshot_is_encoder_companion(
    repo_id: str, repo_cache_dir: Optional[Path], snapshot: Optional[Path]
) -> bool:
    """True if a snapshot holds only whole encoder/VAE files hosted for other models; never with a dangling ref."""
    if snapshot is None or repo_cache_dir is None:
        return False
    try:
        from hub.utils.companion_assets import hosted_supporting_names
        from hub.utils.model_files_here import holds_one_file_model

        hosted = hosted_supporting_names(repo_id)
        if not hosted or snapshot_has_pipeline_index(snapshot):
            return False
        # Its row names the file that is missing.
        if holds_one_file_model(repo_id):
            return False
        if _repo_has_a_dangling_ref(repo_cache_dir):
            return False
        root = Path(snapshot)
        weights = [p for p in root.rglob("*") if p.suffix.lower() in _COMPONENT_WEIGHT_SUFFIXES]
        if not weights:
            return False
        for weight in weights:
            rel = weight.relative_to(root)
            if (
                rel.as_posix().lower() not in hosted
                and rel.parts[0] not in _SUPPORTING_COMPONENT_DIRS
            ):
                return False
            if not weight.is_file() or weight.stat().st_size == 0:
                return False
            match = _WEIGHT_SHARD_RE.search(weight.name)
            if match:
                index = weight.name[: match.start()] + weight.name[match.end() :] + ".index.json"
                if not (weight.parent / index).is_file():
                    return False
                template = weight.name[: match.start(1)] + "{}" + weight.name[match.end(1) :]
                for number in range(1, int(match.group(2)) + 1):
                    sibling = weight.parent / template.format(
                        str(number).zfill(len(match.group(1)))
                    )
                    if not sibling.is_file() or sibling.stat().st_size == 0:
                        return False
        return all(_read_index_shards(index) is not False for index in root.rglob("*.index.json"))
    except (OSError, ValueError):
        return False


def is_snapshot_partial(
    repo_type: RepoType,
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
    snapshot_dir: Optional[Path] = None,
    variant_state = None,
) -> bool:
    from hub.utils import download_manifest

    # A snapshot row loads weights, so a quant beside them is another row's payload.
    repo_signal_applies = _repo_signal_applies_to_snapshot(
        repo_cache_dir, snapshot_dir, quants = False
    )
    return _compose_partial(
        lambda: (
            repo_signal_applies
            and download_manifest.has_cancel_marker(
                repo_type,
                repo_id,
                None,
                hub_cache = _hub_cache_for_repo_dir(repo_cache_dir),
            )
        ),
        lambda: _snapshot_legacy_partial(
            repo_type,
            repo_id,
            repo_cache_dir,
            snapshot_dir,
            variant_state,
        ),
        lambda: (
            repo_signal_applies
            and _manifest_partial(
                repo_type,
                repo_id,
                None,
                snapshot_dir,
                repo_cache_dir,
            )
        ),
        lambda: _recovered_snapshot_cannot_serve(repo_cache_dir, snapshot_dir, quants = False),
    )


def _current_revisions(repo_info):
    """Judge the newest revision, which the loader opens (all if none can be picked); older ones can mask gaps."""
    revisions = list(getattr(repo_info, "revisions", ()) or ())
    if len(revisions) <= 1:
        return revisions
    repo_path = getattr(repo_info, "repo_path", None)
    if repo_path is not None:
        latest = latest_snapshot_dir(Path(repo_path))
        if latest is not None:
            scoped = [
                rev
                for rev in revisions
                if getattr(rev, "snapshot_path", None) is not None
                and Path(rev.snapshot_path) == latest
            ]
            if scoped:
                return scoped
    dated = [rev for rev in revisions if getattr(rev, "last_modified", None) is not None]
    if dated:
        return [max(dated, key = lambda rev: rev.last_modified)]
    return revisions


_DENOISER_DIRS = ("transformer", "unet")
_DENOISER_WEIGHT_SUFFIXES = (".safetensors", ".bin")
# The two names a default load can open: safetensors first, then the .bin pickle fallback.
_DEFAULT_DENOISER_WEIGHTS = frozenset(
    f"diffusion_pytorch_model{suffix}" for suffix in _DENOISER_WEIGHT_SUFFIXES
)
_FP16_DENOISER = "diffusion_pytorch_model.fp16.safetensors"
# A default load (no variant or use_safetensors set) resolves only this sharded index name.
_SELECTED_DENOISER_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def snapshot_has_pipeline_index(snapshot: Optional[Path]) -> bool:
    if snapshot is None:
        return False
    try:
        root = Path(snapshot)
        return scan_is_file(root / "model_index.json") or scan_is_file(
            root / "modular_model_index.json"
        )
    except OSError:
        return False


def _manifest_denoiser_components(snapshot: Path) -> Optional[tuple[str, ...]]:
    """None means the manifest could not be read; multi-DiT pipelines declare extra denoiser dirs."""
    try:
        manifest_path = snapshot / "model_index.json"
        if not manifest_path.is_file():
            manifest_path = snapshot / "modular_model_index.json"
        with manifest_path.open("r", encoding = "utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError, RecursionError):
        # RecursionError (deeply nested json) would escape the caller's fail-open guard.
        return None
    if not isinstance(manifest, dict):
        return None
    found = []
    for key, value in manifest.items():
        # A share key joined onto the snapshot would make Windows sign in to its host.
        if not isinstance(key, str) or key.startswith("_") or is_network_or_device_path(key):
            continue
        name = key.lower()
        if name != "unet" and "transformer" not in name:
            continue
        # [null, null] means deliberately absent; non-list values name no component directory.
        if not isinstance(value, (list, tuple)) or not any(v for v in value):
            continue
        found.append(key)
    return tuple(found)


def _denoiser_index_shards(index: Path) -> Optional[set[str]]:
    """None means no evidence, not incomplete."""
    try:
        with index.open("r", encoding = "utf-8") as fh:
            weight_map = json.load(fh).get("weight_map")
    except (OSError, ValueError, AttributeError, RecursionError):
        return None
    if not isinstance(weight_map, dict):
        return None
    return {str(v) for v in weight_map.values() if v} or None


def _component_weights_complete(component: Path) -> bool:
    # iterdir(), not glob(): glob would swallow the OSError and read as 'no weights'.
    next(component.iterdir(), None)
    # is_file() mirrors the loader: an existing but unreadable index means failure.
    selected = component / _SELECTED_DENOISER_INDEX
    if selected.is_file():
        if _index_cannot_serve_its_shards(selected, set()):
            return False
        # The loader reads every mapped file as a checkpoint, so a mapped config.json fails.
        shards = _denoiser_index_shards(selected)
        return bool(shards) and all(
            name.lower().endswith(_DENOISER_WEIGHT_SUFFIXES) for name in shards
        )
    # Without an index the loader opens only these default names, never a numbered shard.
    return any(
        (component / name).is_file() for name in _DEFAULT_DENOISER_WEIGHTS
    ) or _loads_from_fp16_files(component)


def _loads_from_fp16_files(unet: Path) -> bool:
    if unet.name != "unet" or not (unet / _FP16_DENOISER).is_file():
        return False
    for part in unet.parent.iterdir():
        if not part.is_dir():
            continue
        weights = {f.name for f in part.iterdir() if f.name.endswith(_DENOISER_WEIGHT_SUFFIXES)}
        if weights and not weights & {_FP16_DENOISER, "model.fp16.safetensors"}:
            return False
    return True


def snapshot_pipeline_missing_denoiser(snapshot: Optional[Path]) -> bool:
    if not snapshot_has_pipeline_index(snapshot):
        return False
    try:
        root = Path(snapshot)
        declared = _manifest_denoiser_components(root)
        if declared is not None:
            # all(()) is True on purpose: a manifest declaring no denoiser reads complete.
            return not all(
                (root / name).is_dir() and _component_weights_complete(root / name)
                for name in declared
            )
        # Unreadable manifest: either name will do, as pipelines have unet/ or transformer/, not both.
        return not any(
            (root / name).is_dir() and _component_weights_complete(root / name)
            for name in _DENOISER_DIRS
        )
    except OSError:
        return False


# Not unet/: a single-file pipeline's config prefetch stages unet/*.index.json there.
_INDEX_IS_EVIDENCE_DIRS = ("transformer",)


def snapshot_denoiser_has_weights(snapshot: Optional[Path]) -> bool:
    if snapshot is None:
        return False
    try:
        root = Path(snapshot)
        for name in _DENOISER_DIRS:
            if not (root / name).is_dir():
                continue
            evidence = (
                (*_DENOISER_WEIGHT_SUFFIXES, ".index.json")
                if name in _INDEX_IS_EVIDENCE_DIRS
                else _DENOISER_WEIGHT_SUFFIXES
            )
            if any(entry.name.lower().endswith(evidence) for entry in (root / name).iterdir()):
                return True
        return False
    except OSError:
        return False


def repo_has_pipeline_index(repo_info) -> bool:
    """Root model_index.json only: from_pretrained ignores nested copies."""
    try:
        for rev in _current_revisions(repo_info):
            snapshot = getattr(rev, "snapshot_path", None)
            for f in rev.files:
                name = str(getattr(f, "file_name", "") or "")
                path = getattr(f, "file_path", None)
                if path is not None and snapshot is not None:
                    p = Path(path)
                    if p.name == "model_index.json" and p.parent == Path(snapshot):
                        return True
                elif name == "model_index.json":
                    return True
    except Exception:
        pass
    return False


def repo_pipeline_missing_denoiser(repo_info) -> bool:
    if not repo_has_pipeline_index(repo_info):
        return False
    try:
        revisions = list(_current_revisions(repo_info))
        scoped = [getattr(rev, "snapshot_path", None) for rev in revisions]
        scoped = [snapshot for snapshot in scoped if snapshot is not None]
        if scoped:
            return all(snapshot_pipeline_missing_denoiser(Path(snapshot)) for snapshot in scoped)
        for rev in revisions:
            snapshot = getattr(rev, "snapshot_path", None)
            for f in rev.files:
                name = str(getattr(f, "file_name", "") or "")
                path = getattr(f, "file_path", None)
                parts: tuple[str, ...] = ()
                if path is not None and snapshot is not None:
                    try:
                        parts = Path(path).relative_to(Path(snapshot)).parts
                    except ValueError:
                        parts = ()
                if not parts:
                    parts = Path(name).parts
                if (
                    len(parts) >= 2
                    and parts[0].lower() in _DENOISER_DIRS
                    and parts[-1].lower().endswith(_DENOISER_WEIGHT_SUFFIXES)
                ):
                    return False
        return True
    except Exception:
        return False


def is_variant_partial(
    repo_id: str,
    variant: str,
    snapshot_dir: Optional[Path] = None,
    *,
    incomplete_blob_hashes: Optional[set[str]] = None,
    variant_blob_hashes: Optional[frozenset[str]] = None,
    repo_cache_dir: Optional[Path] = None,
    repo_signal_applies: bool = True,
    variant_state = None,
) -> bool:
    from hub.utils import download_manifest
    return _compose_partial(
        lambda: (
            repo_signal_applies
            and (
                variant_state.has_marker(variant)
                if variant_state is not None
                else download_manifest.has_cancel_marker(
                    "model",
                    repo_id,
                    variant,
                    hub_cache = _hub_cache_for_repo_dir(repo_cache_dir),
                )
            )
        ),
        # blobs/ is repo-wide, so a retry's .incomplete belongs to the newest snapshot.
        lambda: (
            repo_signal_applies
            and bool(
                incomplete_blob_hashes
                and variant_blob_hashes
                and incomplete_blob_hashes.intersection(variant_blob_hashes)
            )
        ),
        lambda: (
            repo_signal_applies
            and _manifest_partial(
                "model",
                repo_id,
                variant,
                snapshot_dir,
                repo_cache_dir,
                variant_state,
            )
        ),
    )


def whole_recorded_copy(
    repo_id: str,
    variant: str,
    repo_cache_dir: Optional[Path],
    snapshot_dir: Optional[Path] = None,
    variant_state = None,
) -> Optional["Manifest"]:
    """The newest complete copy matching its own record; partial signals only describe the latest attempt."""
    from hub.utils import download_manifest

    manifest = (
        variant_state.manifest_for(variant)
        if variant_state is not None
        else download_manifest.read_manifest(
            "model", repo_id, variant, hub_cache = _hub_cache_for_repo_dir(repo_cache_dir)
        )
    )
    if manifest is None or manifest.commit_hash is None:
        return None
    snapshots = (
        [snapshot_dir]
        if snapshot_dir is not None
        else _manifest_snapshot_dirs("model", repo_id, repo_cache_dir)
    )
    recorded = {**manifest.older_copies, manifest.commit_hash: manifest.expected_files}
    for commit, files in reversed(recorded.items()):
        own = replace(manifest, commit_hash = commit, expected_files = files)
        for snapshot in snapshots:
            if (
                snapshot.name == commit
                and download_manifest.verify_against_disk(own, snapshot).ok
                # A revision published without all of its shards has a record that is short too.
                and variant.lower() in map(str.lower, complete_snapshot_variants(str(snapshot)))
            ):
                return own
    return None


def kept_copy_snapshot(
    repo_id: str,
    repo_cache_dir: Path,
    snapshot_dir: Path,
    variant_state = None,
) -> Optional[Path]:
    """The snapshot to show and load when snapshot_dir holds only what stopped updates left there."""
    updates = [
        (variant, manifest)
        for variant, manifest in _gguf_variant_manifests(repo_id, repo_cache_dir, variant_state)
        if manifest is not None
        and snapshot_dir.name in (manifest.commit_hash, *manifest.older_copies)
    ]
    if not any(manifest.older_copies for _variant, manifest in updates):
        return None
    kept = []
    for variant, _manifest in updates:
        copy = whole_recorded_copy(repo_id, variant, repo_cache_dir, variant_state = variant_state)
        if copy is not None:
            if copy.commit_hash == snapshot_dir.name:
                return None
            kept.append(snapshot_dir.with_name(copy.commit_hash))
    served = {variant.lower() for variant in complete_snapshot_variants(str(snapshot_dir))}
    if not kept or served - {variant.lower() for variant, _manifest in updates}:
        return None
    return max(kept, key = snapshot_selection_key)


def _sibling_snapshot_has_complete_gguf(snapshot_dir: Optional[Path]) -> bool:
    if snapshot_dir is None or snapshot_dir.parent.name != "snapshots":
        return False
    try:
        siblings = [
            entry
            for entry in snapshot_dir.parent.iterdir()
            if entry.name != snapshot_dir.name and entry.is_dir()
        ]
    except OSError:
        return False
    return any(snapshot_has_complete_variants(str(entry)) for entry in siblings)


def is_gguf_repo_partial(
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
    *,
    snapshot_dir: Optional[Path] = None,
    variant_state = None,
) -> bool:
    """Partial only when every variant is broken, since one clean quant keeps the row chattable."""
    from hub.utils import download_manifest

    if snapshot_dir is None:
        snapshot_dir = resolve_snapshot_dir_for_scan(
            "model",
            repo_id,
            repo_cache_dir,
        )
    repo_signal_applies = _repo_signal_applies_to_snapshot(
        repo_cache_dir, snapshot_dir, quants = True
    )
    has_legacy_partial = repo_signal_applies and _legacy_partial("model", repo_id, repo_cache_dir)
    complete_here = _completed_gguf_variants(snapshot_dir)
    variants: set[str] = set(complete_here)
    hub_cache = _hub_cache_for_repo_dir(repo_cache_dir)
    for variant, manifest in _gguf_variant_manifests(repo_id, repo_cache_dir, variant_state):
        if manifest is not None:
            variants.add(variant)
    if variant_state is not None:
        variants.update(variant_state.marker_variants())
    else:
        for variant, _path in download_manifest.iter_variant_markers(
            "model",
            repo_id,
            hub_cache = hub_cache,
        ):
            if download_manifest.has_cancel_marker(
                "model",
                repo_id,
                variant,
                hub_cache = hub_cache,
            ):
                variants.add(variant)
    if not variants:
        return has_legacy_partial or (
            _snapshot_cannot_serve_its_payload(snapshot_dir, quants = True)
            and not _sibling_snapshot_has_complete_gguf(snapshot_dir)
        )
    has_clean = False
    has_broken = has_legacy_partial
    for variant in variants:
        if is_variant_partial(
            repo_id,
            variant,
            snapshot_dir,
            repo_cache_dir = repo_cache_dir,
            # A quant whole in the pinned snapshot loads whatever a newer attempt says.
            repo_signal_applies = repo_signal_applies or variant not in complete_here,
            variant_state = variant_state,
        ) and not whole_recorded_copy(
            repo_id, variant, repo_cache_dir, variant_state = variant_state
        ):
            has_broken = True
        else:
            has_clean = True
    return has_broken and not has_clean


def repo_partial_verdicts(
    repo_id: str,
    repo_cache_dir: Path,
    *,
    variant_state = None,
) -> tuple[bool, bool]:
    def compute() -> tuple[bool, bool]:
        return (
            is_snapshot_partial("model", repo_id, repo_cache_dir, variant_state = variant_state),
            is_gguf_repo_partial(repo_id, repo_cache_dir, variant_state = variant_state),
        )

    key = ("listing", repo_id, variant_state is None, is_snapshot_partial, is_gguf_repo_partial)
    return partial_verdict_cache.cached_verdict(key, repo_cache_dir, compute)


def partial_transport_for(
    repo_type: RepoType,
    repo_id: str,
    variant: Optional[str] = None,
    repo_cache_dir: Optional[Path] = None,
) -> Optional[str]:
    from hub.utils import download_manifest

    hub_cache = _hub_cache_for_repo_dir(repo_cache_dir)
    marker_transport = download_manifest.read_cancel_marker_transport(
        repo_type,
        repo_id,
        variant,
        hub_cache = hub_cache,
    )
    if marker_transport is not None:
        return marker_transport
    manifest = download_manifest.read_manifest(
        repo_type,
        repo_id,
        variant,
        hub_cache = hub_cache,
    )
    return manifest.transport if manifest is not None else None


def partial_resume_available(
    repo_type: RepoType,
    repo_id: str,
    variant: Optional[str] = None,
    repo_cache_dir: Optional[Path] = None,
) -> bool:
    """Resumable only if the row's transport is HTTP and the registry check passes (rejects 1.18+ nonce partials)."""
    from hub.utils import download_registry

    if partial_transport_for(repo_type, repo_id, variant, repo_cache_dir) != "http":
        return False
    # Use the cache the transport was read from, not the active root.
    return download_registry.is_resumable_partial(
        repo_type,
        repo_id,
        variant,
        root = _hub_cache_for_repo_dir(repo_cache_dir),
    )
