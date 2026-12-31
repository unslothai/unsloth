# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, TypeVar

from loggers import get_logger

logger = get_logger(__name__)


_LOCATION_TTL_SECONDS = 2.0
# Leaves time for the Hub inside the 20 s that Settings gives one embedding lookup.
_SNAPSHOT_SEARCH_BUDGET_S = 8.0
# Seconds left, held in a list so that threads with a copied context share it.
_snapshot_search_left: ContextVar[Optional[list[float]]] = ContextVar(
    "snapshot-search-left", default = None
)
_location_lock = threading.Lock()
# kind "cache" is a Hub cache root, "folder" a custom folder.
_Row = tuple[str, Path, bool, str]
_location_rows_memo: dict[tuple[str, str], tuple[float, tuple[_Row, ...]]] = {}
# Keyed by kind too: a known cache that is also a custom folder is listed both ways.
_location_listings_memo: dict[tuple[str, str, str], tuple[float, "LocationListing"]] = {}
_LOCATION_MEMO_MAX = 256
_T = TypeVar("_T")
_C = TypeVar("_C")


@dataclass(frozen = True)
class LocationListing:
    """A Hub cache root lists only its repos; a custom folder lists what the Model Hub scans there."""

    hub_caches: dict[str, tuple[Path, ...]]
    file_dirs: dict[str, tuple[Path, ...]]
    # A cache that names no repo, because it is empty or cannot be listed.
    unlisted: tuple[Path, ...] = ()

    def caches_holding(self, repo: str) -> tuple[Path, ...]:
        return self.hub_caches.get(f"models--{repo.replace('/', '--')}".lower(), self.unlisted)

    def dirs_holding(self, *names: str) -> list[Path]:
        first, *rest = (self.file_dirs.get(name.lower(), ()) for name in names)
        return [directory for directory in first if all(directory in other for other in rest)]


def account_scope() -> str:
    """Memo key: custom folders live in the acting account's studio.db."""
    try:
        from utils.paths.storage_roots import workspace_root
        return str(workspace_root())
    except Exception:  # noqa: BLE001 - no account context reads as the owner's
        return ""


def _memo_get(memo: dict, key):
    with _location_lock:
        entry = memo.get(key)
        if entry is not None and time.monotonic() - entry[0] < _LOCATION_TTL_SECONDS:
            return entry[1]
    return None


def _memo_put(memo: dict, key, value) -> None:
    with _location_lock:
        if len(memo) >= _LOCATION_MEMO_MAX:
            memo.clear()
        memo[key] = (time.monotonic(), value)


def _list_entries(directory: Path, limit: Optional[int]) -> list[os.DirEntry]:
    entries: list[os.DirEntry] = []
    try:
        with os.scandir(directory) as iterator:
            for entry in iterator:
                if limit is not None and len(entries) >= limit:
                    break
                entries.append(entry)
    except OSError:
        pass
    return entries


def _entry_is(entry: os.DirEntry, kind: str) -> bool:
    try:
        return entry.is_dir() if kind == "dir" else entry.is_file()
    except OSError:
        return False


def _build_custom_folder_listing(path: Path, recursive: bool) -> LocationListing:
    from hub.services.models.local_inventory import _MAX_CUSTOM_FOLDER_ENTRIES, nested_scan_roots
    from hub.utils.inventory_scan import scan_folder_hf_caches

    hub_caches: dict[str, list[Path]] = {}
    file_dirs: dict[str, list[Path]] = {}
    if not path.is_dir():
        return LocationListing({}, {})
    walked = [path, *(nested_scan_roots(path) if recursive else ())]
    noted = set(walked)

    def note_files(directory: Path, entries: list[os.DirEntry]) -> None:
        for entry in entries:
            if _entry_is(entry, "file"):
                file_dirs.setdefault(entry.name.lower(), []).append(directory)

    def note_caches(directory: Path, entries: list[os.DirEntry]) -> None:
        for entry in entries:
            if entry.name.lower().startswith("models--") and _entry_is(entry, "dir"):
                hub_caches.setdefault(entry.name.lower(), []).append(directory)

    def subdirs(entries: list[os.DirEntry]) -> list[Path]:
        return [
            Path(entry.path)
            for entry in entries
            if not entry.name.startswith(".")
            and not entry.name.lower().startswith("models--")
            and _entry_is(entry, "dir")
        ]

    def note_subdir_files(directories: list[Path]) -> None:
        for child in directories:
            if child not in noted:
                noted.add(child)
                note_files(child, _list_entries(child, _MAX_CUSTOM_FOLDER_ENTRIES))

    root_entries: list[os.DirEntry] = []
    for directory in walked:
        entries = _list_entries(directory, _MAX_CUSTOM_FOLDER_ENTRIES)
        if directory == path:
            root_entries = entries
        note_files(directory, entries)
        for hub_cache in scan_folder_hf_caches(directory):
            note_caches(
                hub_cache,
                entries
                if hub_cache == directory
                else _list_entries(hub_cache, _MAX_CUSTOM_FOLDER_ENTRIES),
            )
        # The Model Hub lists a sub-folder holding a GGUF as a model.
        note_subdir_files(subdirs(entries))
    # The Model Hub's LM Studio scan lists <publisher>/<model>/ even when not recursive.
    budget = _MAX_CUSTOM_FOLDER_ENTRIES - len(root_entries)
    for publisher in subdirs(root_entries):
        if budget <= 0:
            break
        entries = _list_entries(publisher, budget)
        budget -= len(entries)
        note_subdir_files(subdirs(entries))
    return LocationListing(
        {name: tuple(dirs) for name, dirs in hub_caches.items()},
        {name: tuple(dirs) for name, dirs in file_dirs.items()},
    )


def _build_cache_listing(root: Path) -> LocationListing:
    # Uncapped: a cache over the custom-folder entry cap must not lose the repo asked for.
    entries = _list_entries(root, None)
    repos = [
        entry.name.lower()
        for entry in entries
        if entry.name.lower().startswith("models--") and _entry_is(entry, "dir")
    ]
    return LocationListing({name: (root,) for name in repos}, {}, () if entries else (root,))


def _bounded(
    key: str,
    work: Callable[[], _T],
    deadline: Optional[float] = None,
) -> Optional[_T]:
    from hub.services.models.local_inventory import run_custom_folder_bounded_sync
    from utils.paths.scan_folder_health import STATUS_SLOW, scan_folder_status

    if scan_folder_status(key) == STATUS_SLOW:
        return None
    try:
        return run_custom_folder_bounded_sync(key, work, deadline)
    except Exception as exc:  # noqa: BLE001 - one unreadable location must not hide the others
        logger.debug("Could not read a model location: %s", exc)
        return None


def _norm_key(path: Path | str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _known_cache_rows(active: Path) -> list[_Row]:
    """Paths are not resolved here: a dead mount would hang before the budget."""
    from hub.utils.paths import hf_default_cache_dir, legacy_hf_cache_dir
    from utils.hf_cache_settings import known_hf_hub_cache_candidates

    try:
        known = known_hf_hub_cache_candidates()
    except Exception as exc:  # noqa: BLE001 - the legacy and default caches still count
        logger.debug("Could not list known Hub caches: %s", exc)
        known = []
    seen = {_norm_key(active)}
    rows: list[_Row] = []
    for root in (*known, legacy_hf_cache_dir(), hf_default_cache_dir()):
        key = _norm_key(root)
        if key not in seen:
            seen.add(key)
            rows.append((str(root), Path(root), False, "cache"))
    return rows


def _custom_folder_rows() -> list[_Row]:
    try:
        from storage.studio_db import list_scan_folders
        folders = list_scan_folders()
    except Exception as exc:  # noqa: BLE001 - an unreadable folder list must not fail a lookup
        logger.debug("Could not list custom folders: %s", exc)
        return []
    from hub.utils.paths import normalize_path
    return [
        (raw, Path(normalize_path(raw)).expanduser(), bool(folder.get("recursive")), "folder")
        for folder in folders
        if (raw := str(folder.get("path") or "")).strip()
    ]


def search_other_locations(
    candidates: Callable[[LocationListing], Iterable[_C]],
    probe: Callable[[_C], Optional[_T]],
    active: Optional[Path] = None,
    deadline: Optional[float] = None,
) -> Optional[_T]:
    """A location whose memoised listing names no candidate is skipped without touching the disk."""
    if active is None:
        from core.inference.stt_sidecar import _active_hf_hub_cache
        active = Path(_active_hf_hub_cache())

    scope = account_scope()
    # Rows leave out the active cache, which a media load can replace.
    rows_key = (scope, _norm_key(active))
    rows = _memo_get(_location_rows_memo, rows_key)
    if rows is None:
        rows = (*_known_cache_rows(active), *_custom_folder_rows())
        _memo_put(_location_rows_memo, rows_key, rows)
    for raw, path, recursive, kind in rows:
        listing = _memo_get(_location_listings_memo, (scope, kind, raw))
        if listing is not None and not any(True for _ in candidates(listing)):
            continue
        # The next lookup skips folders that hung in this one.
        if deadline is not None and time.monotonic() >= deadline:
            break

        def search(
            raw = raw,
            path = path,
            recursive = recursive,
            kind = kind,
            listing = listing,
        ) -> Optional[_T]:
            if listing is None:
                if kind == "cache":
                    listing = (
                        _build_cache_listing(path) if path.is_dir() else LocationListing({}, {})
                    )
                else:
                    listing = _build_custom_folder_listing(path, recursive)
                _memo_put(_location_listings_memo, (scope, kind, raw), listing)
            for candidate in candidates(listing):
                found = probe(candidate)
                if found is not None:
                    return found
            return None

        found = _bounded(raw, search, deadline)
        if found is not None:
            return found
    return None


def find_in_hub_caches(repo: str, lookup: Callable[[Path], Optional[_T]]) -> Optional[_T]:
    from core.inference.stt_sidecar import _active_hf_hub_cache

    found = lookup(Path(_active_hf_hub_cache()))
    if found is not None:
        return found
    return search_other_locations(lambda listing: listing.caches_holding(repo), lookup)


def folder_answers(folder: Path) -> bool:
    return bool(_bounded(str(folder), folder.is_dir))


def known_caches_holding(repos: Iterable[str]) -> list[Path]:
    from utils.hf_cache_settings import known_hf_hub_cache_candidates

    names = list(dict.fromkeys(repos))
    known = {_norm_key(path) for path in known_hf_hub_cache_candidates()}
    found: dict[str, Path] = {}

    def candidates(listing: LocationListing) -> Iterator[tuple[Path, Optional[str]]]:
        for name in names:
            for root in listing.hub_caches.get(
                f"models--{name.replace('/', '--')}".lower(), ()
            ):
                yield root, None
            for root in listing.unlisted:
                yield root, name

    def note(candidate: tuple[Path, Optional[str]]) -> None:
        root, unverified = candidate
        key = _norm_key(root)
        if key not in known or key in found:
            return
        if unverified is not None:
            try:
                if not (root / f"models--{unverified.replace('/', '--')}").is_dir():
                    return
            except OSError:
                return
        found[key] = root

    search_other_locations(candidates, note)
    return list(found.values())


def _main_snapshots(hub_cache: Path, repo: str) -> Iterator[Path]:
    exact = f"models--{repo.replace('/', '--')}"

    def names() -> Iterator[str]:
        # A disk that ignores case would answer for another spelling, so only a listing tells there.
        ignores_case = (hub_cache / exact.swapcase()).exists()
        if not ignores_case:
            yield exact
        entries = _list_entries(hub_cache, None)
        # Security: the pickle scan knows a cached repo by this prefix, in this case only.
        same = {
            e.name
            for e in entries
            if e.name.startswith("models--") and e.name.lower() == exact.lower()
        }
        # A shared cache can be readable without being listable.
        if ignores_case and (exact in same or not entries):
            yield exact
        yield from sorted(same - {exact})

    for name in names():
        repo_dir = hub_cache / name
        try:
            rev = (repo_dir / "refs" / "main").read_text(encoding = "utf-8").strip()
            # Security: a separator or drive in the ref would join out of the cache.
            if not rev or rev in (".", "..") or any(c in rev for c in "/\\:"):
                continue
            snapshot = repo_dir / "snapshots" / rev
            if snapshot.is_dir():
                yield snapshot
        except (OSError, ValueError):
            continue


@contextmanager
def shared_snapshot_search_budget() -> Iterator[None]:
    """Only time spent searching counts: a slow Hub answer must not use up the budget."""
    token = _snapshot_search_left.set([_SNAPSHOT_SEARCH_BUDGET_S])
    try:
        yield
    finally:
        _snapshot_search_left.reset(token)


def find_in_snapshots(repo: str, lookup: Callable[[Path], Optional[_T]]) -> Optional[_T]:
    from utils.hf_cache_settings import active_hf_hub_cache

    def in_cache(hub_cache: Path) -> Optional[_T]:
        for snapshot in _main_snapshots(hub_cache, repo):
            found = lookup(snapshot)
            if found is not None:
                return found
        return None

    active = Path(active_hf_hub_cache())
    found = in_cache(active)
    if found is not None:
        return found
    left = _snapshot_search_left.get() or [_SNAPSHOT_SEARCH_BUDGET_S]
    started = time.monotonic()
    try:
        return search_other_locations(
            lambda listing: listing.caches_holding(repo), in_cache, active, started + left[0]
        )
    finally:
        left[0] -= time.monotonic() - started
