# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

from loggers import get_logger
from utils.hf_cache_settings import media_hub_cache
from utils.scan_memo import in_scan_memo

logger = get_logger(__name__)

IMAGE_TASK = "text-to-image"
VIDEO_TASK = "text-to-video"

_INDEX_TTL_S = 5.0
_index_lock = threading.Lock()
_index: dict[tuple[str, str], tuple[float, dict[str, "MediaModelPick"]]] = {}

_H3_FAMILY = "minimax-h3"


@dataclass(frozen = True)
class MediaModelPick:
    model_id: str
    model_path: str
    gguf_filename: Optional[str] = None
    model_kind: Optional[str] = None
    ambiguous: bool = False
    hub_cache: Optional[Path] = None

    @property
    def reads_from(self) -> Optional[Path]:
        # A pipeline folder brings its own parts. A lone checkpoint's encoder and VAE load by repo id.
        path = Path(self.model_path)
        if (
            self.hub_cache
            and self.gguf_filename is None
            and path.is_absolute()
            and _is_pipeline(path)
        ):
            return None
        return self.hub_cache


def _is_pipeline(load_dir: Path) -> bool:
    return any(
        (load_dir / name).is_file() for name in ("model_index.json", "modular_model_index.json")
    )


# A name two different models answer to; resolution treats it as no match.
_AMBIGUOUS = MediaModelPick("", "")


def _resolve_load_dir(p: Path) -> Path:
    from core.inference.local_model_resolver import _resolve_load_dir as _chat_resolve
    return Path(_chat_resolve(p))


def _register(index: dict[str, MediaModelPick], keys, pick: MediaModelPick) -> None:
    for key in keys:
        if not isinstance(key, str) or not key.strip():
            continue
        normalized = key.strip().lower()
        existing = index.get(normalized)
        if existing is None:
            index[normalized] = pick
        elif existing is not _AMBIGUOUS and (existing.model_path, existing.gguf_filename) != (
            pick.model_path,
            pick.gguf_filename,
        ):
            index[normalized] = _AMBIGUOUS


def _name_keys(info) -> tuple[str, ...]:
    """Absolute paths are excluded: API callers should not send host paths."""
    from core.inference.local_model_resolver import _is_abs_path_id
    return tuple(
        value
        for value in (
            getattr(info, "model_id", None),
            getattr(info, "id", None),
            getattr(info, "display_name", None),
        )
        if isinstance(value, str) and value and not _is_abs_path_id(value)
    )


def _other_hub_cache(info) -> Optional[Path]:
    from hub.services.models.account_access import managed_account

    if (
        getattr(info, "source", None) != "hf_cache"
        or getattr(info, "active_cache", None) is not False
    ):
        return None
    if not getattr(info, "model_id", None) or managed_account():
        return None
    path = Path(info.path).expanduser()
    return next((p.parent for p in (path, *path.parents) if p.name.startswith("models--")), None)


def _gguf_load_path(info, on_disk: Path, load_dir: Path) -> str:
    """An HF cache repo loads by repo id, since snapshot symlinks into blobs/ are refused by the loader."""
    repo_id = getattr(info, "model_id", None)
    if load_dir != on_disk and isinstance(repo_id, str) and repo_id:
        return repo_id
    return str(load_dir)


def _loader_can_open(load_path: str, filename: str) -> bool:
    """A split checkpoint needs its whole shard set, or the load fails after evicting."""
    from utils.models.model_config import split_set_is_loadable

    root = Path(load_path)
    if not root.is_dir():
        cached = _cached_repo_file(load_path, filename)
        return cached is None or split_set_is_loadable(cached)
    from core.inference.diffusion_families import resolve_local_gguf_child

    try:
        child = resolve_local_gguf_child(root, filename)
    except Exception:  # noqa: BLE001 -- whatever the loader refuses, the index does not advertise
        return False
    return split_set_is_loadable(child)


def _cached_repo_file(repo_id: str, filename: str) -> Optional[Path]:
    from huggingface_hub import try_to_load_from_cache

    from core.inference.diffusion import hub_cache_dir

    try:
        hit = try_to_load_from_cache(repo_id, filename, cache_dir = hub_cache_dir())
    except Exception:  # noqa: BLE001 -- an unreadable cache is not an answer about the shards
        return None
    return Path(hit) if isinstance(hit, str) else None


def _add_gguf_picks(
    index: dict[str, MediaModelPick],
    info,
    keys: tuple[str, ...],
    on_disk: Path,
    load_dir: Path,
    by_name: Optional[dict[str, MediaModelPick]] = None,
) -> bool:
    """A bare id means preferred_quant's pick within default_gguf_scope, as in the chat resolver and picker."""
    from core.inference.openai_auto_download import preferred_quant
    from hub.utils.gguf import default_gguf_scope, gguf_variant_family, gguf_variant_key
    from hub.utils.gguf import list_local_gguf_variants as list_build_variants
    from utils.models.model_config import list_local_gguf_variants

    if load_dir.is_file():
        if load_dir.suffix.lower() != ".gguf":
            return False
        if _loader_can_open(str(load_dir.parent), load_dir.name):
            _register(
                index,
                keys,
                MediaModelPick(
                    keys[0],
                    str(load_dir.parent),
                    load_dir.name,
                    "gguf",
                ),
            )
        return True
    variants, _ = list_build_variants(str(load_dir))
    legacy_variants, _ = list_local_gguf_variants(str(load_dir))
    legacy_quants = {variant.filename: variant.quant for variant in legacy_variants}
    by_quant = {v.quant: v for v in variants if v.quant}
    if not by_quant:
        return False
    load_path = _gguf_load_path(info, on_disk, load_dir)

    def readable(load_path: str) -> dict:
        return {
            quant: variant
            for quant, variant in by_quant.items()
            if _loader_can_open(load_path, variant.filename)
        }

    hub_cache = _other_hub_cache(info) if by_name is not None else None
    openable = readable(load_path)
    if not openable and hub_cache is not None:
        index, load_path = by_name, info.model_id
        with media_hub_cache(hub_cache):
            openable = readable(load_path)
    if not openable:
        return True
    primary_keys: dict[str, str] = {}
    for quant, variant in openable.items():
        names = [f"{key}:{quant}" for key in keys]
        primary_keys.update((name.strip().lower(), variant.filename) for name in names)
        _register(
            index,
            names,
            MediaModelPick(keys[0], load_path, variant.filename, "gguf", hub_cache = hub_cache),
        )
    for quant, variant in openable.items():
        legacy_quant = legacy_quants.get(variant.filename)
        if legacy_quant and legacy_quant.lower() != quant.lower():
            names = [
                name
                for name in (f"{key}:{legacy_quant}" for key in keys)
                if primary_keys.get(name.strip().lower(), variant.filename) == variant.filename
            ]
            _register(
                index,
                names,
                MediaModelPick(keys[0], load_path, variant.filename, "gguf", hub_cache = hub_cache),
            )
    # a build's stem or filename key keeps naming it after a sibling's removal re-keys it
    claims: dict[str, list[str]] = {}
    for quant, variant in openable.items():
        relative = variant.filename.replace("\\", "/")
        for spelling in {gguf_variant_family(relative), relative}:
            if spelling and spelling.lower() != quant.lower():
                claims.setdefault(spelling.lower(), []).append(variant.filename)
    for spelling, files in claims.items():
        if len(set(files)) != 1:
            continue
        names = [
            name
            for name in (f"{key}:{spelling}" for key in keys)
            if primary_keys.get(name.strip().lower(), files[0]) == files[0]
        ]
        _register(
            index, names, MediaModelPick(keys[0], load_path, files[0], "gguf", hub_cache = hub_cache)
        )
    scope = default_gguf_scope(list(openable), *keys, getattr(info, "id", None), str(on_disk))
    best = None
    legacy_groups: dict[str, int] = {}
    for variant in openable.values():
        legacy = gguf_variant_key(variant.filename).lower()
        legacy_groups[legacy] = legacy_groups.get(legacy, 0) + 1
    try:
        root = Path(load_path)
        if root.is_dir():
            from utils.models.model_config import detect_gguf_model

            detected = detect_gguf_model(load_path)
            relative = Path(detected).relative_to(root).as_posix() if detected else None
            preferred = preferred_quant(scope) or scope[0]
            preferred_group = gguf_variant_key(openable[preferred].filename).lower()
            selected = next(
                (
                    quant
                    for quant, variant in openable.items()
                    if variant.filename == relative
                    and gguf_variant_key(variant.filename).lower() == preferred_group
                    and legacy_groups.get(preferred_group, 0) > 1
                ),
                None,
            )
            if selected in scope:
                best = selected
    except (OSError, RuntimeError, ValueError, KeyError):
        pass
    best = best or preferred_quant(scope) or scope[0]
    from core.inference.video_gguf_default import default_for_this_pc

    quant_of = {variant.filename: quant for quant, variant in openable.items()}
    best = quant_of[default_for_this_pc(openable[best].filename, quant_of, load_path)]
    _register(
        index,
        keys,
        MediaModelPick(keys[0], load_path, openable[best].filename, "gguf", hub_cache = hub_cache),
    )
    return True


def _loadable_directory(load_dir: Path) -> bool:
    from core.inference.diffusion_local_files import resolve_local_single_file

    try:
        if _is_pipeline(load_dir):
            return True
    except OSError:
        return False
    sole = resolve_local_single_file(str(load_dir))
    return sole is not None and _loader_can_open(str(load_dir), sole)


def _pull_is_incomplete(info) -> bool:
    """The Model Hub also flags loadable layouts as partial, so judge HF repos by download state."""
    if getattr(info, "source", None) != "hf_cache" or not getattr(info, "model_id", None):
        return bool(getattr(info, "partial", False))
    from hub.utils.inventory_scan import repo_partial_verdicts

    path = Path(info.path)
    repo_dir = path.parent.parent if path.parent.name == "snapshots" else path
    return any(repo_partial_verdicts(info.model_id, repo_dir))


@in_scan_memo
def _build_index(task: str) -> dict[str, MediaModelPick]:
    return _task_picks(_scan_rows(), task)


@dataclass(frozen = True)
class _Row:
    info: Any
    active: bool
    folded: bool
    task: Optional[str]


@in_scan_memo
def _scan_rows() -> list[_Row]:
    """Must not depend on the task: the image and video indexes share this walk."""
    from core.inference.local_model_resolver import _is_symlink_alias
    from hub.utils.gguf import local_path_physical_identity
    from routes.models import _local_model_task, collect_local_models

    folded_copies = {}
    try:
        folded = []
        candidates = collect_local_models(Path("./models").resolve(), folded = folded)
        if folded:
            custom_paths = {
                (local_path_physical_identity(row.path), row.model_format): row.path
                for row in candidates
                if row.source == "custom"
            }
            for row in folded:
                # The Hub may fold a loadable active-cache copy as partial; the checks below judge it.
                if row.source == "hf_cache" and getattr(row, "active_cache", None) is True:
                    candidates.append(row)
                    continue
                if row.source == "custom" and _is_symlink_alias(row):
                    folded_copies[id(row)] = row
                    continue
                if row.source not in ("lmstudio", "omlx") or not row.model_id:
                    continue
                path = custom_paths.get((local_path_physical_identity(row.path), row.model_format))
                if path is not None:
                    candidates.append(row.model_copy(update = {"path": path}))
                else:
                    folded_copies[id(row)] = row
    except Exception as exc:  # noqa: BLE001 -- a failed scan must not 500 the generation
        logger.debug("media auto-switch: local model scan failed: %s", exc)
        return []

    def is_active_cache(info) -> bool:
        return info.source == "hf_cache" and getattr(info, "active_cache", None) is True

    rows: list[_Row] = []
    listed = sorted(candidates, key = lambda row: not is_active_cache(row))
    for info in (*listed, *folded_copies.values()):
        try:
            active = is_active_cache(info)
            if _pull_is_incomplete(info):
                continue
            rows.append(_Row(info, active, id(info) in folded_copies, _local_model_task(info)))
        except Exception as exc:  # noqa: BLE001 -- one unreadable model must not hide the rest
            logger.debug("media auto-switch: skipped %s: %s", getattr(info, "id", "?"), exc)
    return rows


def _task_picks(rows: list[_Row], task: str) -> dict[str, MediaModelPick]:
    index: dict[str, MediaModelPick] = {}
    active_picks: dict[str, MediaModelPick] = {}
    folded_picks: dict[str, MediaModelPick] = {}
    # Never in place of a pick that needs no folder.
    other_picks: dict[str, MediaModelPick] = {}
    for row in rows:
        if row.task != task:
            continue
        info, active = row.info, row.active
        try:
            if (
                not active
                and info.source == "hf_cache"
                and info.model_id
                and info.model_id.strip().lower() in active_picks
            ):
                continue
            if row.folded:
                picks = folded_picks
            else:
                picks = active_picks if active else index
            keys = _name_keys(info)
            if not keys:
                continue
            on_disk = Path(info.path).expanduser()
            load_dir = _resolve_load_dir(on_disk)
            by_name = (other_picks,) if _other_hub_cache(info) else ()
            if _add_gguf_picks(picks, info, keys, on_disk, load_dir, *by_name):
                continue
            if load_dir.is_file():
                if load_dir.suffix.lower() == ".safetensors" and _loader_can_open(
                    str(load_dir.parent), load_dir.name
                ):
                    _register(
                        picks,
                        keys,
                        MediaModelPick(keys[0], str(load_dir.parent), load_dir.name, "single_file"),
                    )
                continue
            if not _loadable_directory(load_dir):
                continue
            _register(
                picks,
                keys,
                MediaModelPick(keys[0], str(load_dir), hub_cache = _other_hub_cache(info)),
            )
        except Exception as exc:  # noqa: BLE001 -- one unreadable model must not hide the rest
            logger.debug("media auto-switch: skipped %s: %s", getattr(info, "id", "?"), exc)
    for name, pick in active_picks.items():
        _register(index, (name,), pick)
    for name, pick in (*folded_picks.items(), *other_picks.items()):
        index.setdefault(name, pick)
    return index


def _partition_of(pick: MediaModelPick) -> Optional[str]:
    return expected_partition(pick)


def _mark_ambiguous_builds(index: dict[str, MediaModelPick]) -> dict[str, MediaModelPick]:
    """Groups by path and quant; only H3 partitions split a group, since status publishes h3_task."""
    groups: dict[tuple[str, str], list[MediaModelPick]] = {}
    for pick in index.values():
        if pick is _AMBIGUOUS or pick.model_kind != "gguf":
            continue
        groups.setdefault((identity_key(pick.model_path), published_token(pick)), []).append(pick)
    collides = set()
    for key, picks in groups.items():
        files = {pick.gguf_filename for pick in picks}
        if len(files) < 2:
            continue
        partitions = [_partition_of(pick) for pick in picks]
        if all(partitions) and len(set(partitions)) == len(files):
            continue
        collides.add(key)
    if not collides:
        return index
    return {
        name: (
            pick
            if pick is _AMBIGUOUS
            or pick.model_kind != "gguf"
            or (identity_key(pick.model_path), published_token(pick)) not in collides
            else replace(pick, ambiguous = True)
        )
        for name, pick in index.items()
    }


# Far above a full scan; past it a waiter scans on its own.
_JOIN_TIMEOUT_S = 120.0


class _Build:
    __slots__ = ("epoch", "owner", "done", "result")

    def __init__(self, epoch: tuple[int, Optional[int]]) -> None:
        self.epoch = epoch
        self.owner = threading.get_ident()
        self.done = threading.Event()
        self.result: Optional[dict[str, MediaModelPick]] = None


_building: dict[tuple[str, str], _Build] = {}
_invalidations = 0
_scans: dict[str, tuple[float, tuple[int, Optional[int]], list[_Row]]] = {}
_scan_building: dict[str, _Build] = {}


def _hf_cache_epoch() -> Optional[int]:
    """Takes its own lock, so never call under _index_lock."""
    try:
        from hub.utils.inventory_scan import hf_cache_scans_epoch
        return hf_cache_scans_epoch()
    except Exception:  # noqa: BLE001 -- no inventory module: only invalidate_index() counts
        return None


def _cached_rows(account: str) -> tuple[float, list[_Row]]:
    while True:
        now = time.monotonic()
        cache_epoch = _hf_cache_epoch()
        with _index_lock:
            epoch = (_invalidations, cache_epoch)
            hit = _scans.get(account)
            # unlike an index hit, a walk from before a download is never reused for a fresh build
            if hit is not None and hit[1] == epoch and now - hit[0] < _INDEX_TTL_S:
                return hit[0], hit[2]
            build = _scan_building.get(account)
            if build is None or build.epoch != epoch or build.owner == threading.get_ident():
                build = _Build(epoch)
                _scan_building[account] = build
                owner = True
            else:
                owner = False
        if not owner:
            if not build.done.wait(_JOIN_TIMEOUT_S):
                rows = _scan_rows()
                return time.monotonic(), rows
            if build.result is not None:
                return build.result
            continue
        try:
            rows = _scan_rows()
            stamp = time.monotonic()
            cache_epoch = _hf_cache_epoch()
            with _index_lock:
                if (_invalidations, cache_epoch) == build.epoch:
                    _scans[account] = (stamp, build.epoch, rows)
            build.result = (stamp, rows)
            return build.result
        finally:
            with _index_lock:
                if _scan_building.get(account) is build:
                    del _scan_building[account]
            build.done.set()


def _cached_index(task: str) -> dict[str, MediaModelPick]:
    from utils.account_context import current_account_id
    from utils.scan_memo import scan_memo

    account = current_account_id()
    key = (account, task)
    while True:
        now = time.monotonic()
        cache_epoch = _hf_cache_epoch()
        with _index_lock:
            hit = _index.get(key)
            if hit is not None and now - hit[0] < _INDEX_TTL_S:
                return hit[1]
            epoch = (_invalidations, cache_epoch)
            build = _building.get(key)
            if build is None or build.epoch != epoch or build.owner == threading.get_ident():
                build = _Build(epoch)
                _building[key] = build
                owner = True
            else:
                owner = False
        if not owner:
            if not build.done.wait(_JOIN_TIMEOUT_S):
                # A builder waiting on this thread would deadlock: scan here instead.
                return _mark_ambiguous_builds(_build_index(task))
            if build.result is not None:
                return build.result
            continue
        try:
            asked = time.monotonic()
            with scan_memo():
                stamp, rows = _cached_rows(account)
                built = _mark_ambiguous_builds(_task_picks(rows, task))
            if stamp >= asked:
                # a walk taken for this call: restamp after the picks, or slow picks would expire it
                stamp = time.monotonic()
            cache_epoch = _hf_cache_epoch()
            with _index_lock:
                # Overtaken by an invalidation: its waiters still get it, the cache keeps the fresher scan.
                if (_invalidations, cache_epoch) == build.epoch:
                    _index[key] = (stamp, built)
            build.result = built
            return built
        finally:
            with _index_lock:
                if _building.get(key) is build:
                    del _building[key]
            build.done.set()


def invalidate_index() -> None:
    global _invalidations
    with _index_lock:
        _index.clear()
        _scans.clear()
        _invalidations += 1


def resolve_local_media_model(name: str, *, task: str) -> Optional[MediaModelPick]:
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip().lower()
    pick = _cached_index(task).get(name) or _unread_pick(name, task)
    return None if pick is _AMBIGUOUS else pick


def _unread_pick(name: str, task: str) -> Optional[MediaModelPick]:
    """A named file that was only online when listed, so no list could tell what it is: reads that one file."""
    from routes.models import _local_model_task
    from utils.account_context import current_account_id

    with _index_lock:
        hit = _scans.get(current_account_id())
    named = [
        replace(row, task = _local_model_task(row.info))
        for row in (hit[2] if hit else ())
        if row.task not in (IMAGE_TASK, VIDEO_TASK)
        and name in {key.strip().lower() for key in _name_keys(row.info)}
        and str(row.info.path).lower().endswith(".safetensors")
    ]
    return _task_picks(named, task).get(name)


def picks_by_row(task: str) -> list[tuple[Any, list[MediaModelPick]]]:
    from utils.account_context import current_account_id
    from utils.scan_memo import scan_memo
    with scan_memo():
        rows = [row for row in _cached_rows(current_account_id())[1] if not row.folded]
        return [
            (
                row.info,
                [
                    p
                    for p in dict.fromkeys(_task_picks([row], task).values())
                    if p is not _AMBIGUOUS
                ],
            )
            for row in rows
            if row.task == task
        ]


def available_media_model_ids(task: str) -> list[str]:
    return sorted(
        {pick.model_id for pick in _cached_index(task).values() if pick is not _AMBIGUOUS}
    )


def published_token(pick: MediaModelPick) -> str:
    from hub.utils.gguf import extract_quant_token

    if not pick.gguf_filename:
        return ""
    token = extract_quant_token(pick.gguf_filename)
    return (token or "").strip().lower()


def identity_key(value: str) -> str:
    """Repo ids fold case; filesystem paths do not."""
    text = str(value or "").strip()
    return os.path.normcase(text) if os.path.isabs(text) else text.lower()


def same_identity(requested: str, resident: str) -> bool:
    requested, resident = requested.strip(), resident.strip()
    if not requested or not resident:
        return False
    return identity_key(requested) == identity_key(resident)


def resident_is_gguf(status: dict[str, Any]) -> bool:
    """Native sd.cpp publishes dtype gguf and no model_kind, so checking model_kind alone misses it."""
    return (
        status.get("model_kind") == "gguf"
        or str(status.get("dtype") or "").strip().lower() == "gguf"
        or bool(status.get("gguf_variant"))
    )


def resident_is_pick(status: dict[str, Any], name: str, pick: MediaModelPick) -> bool:
    if not status.get("loaded"):
        return False
    resident = str(status.get("repo_id") or "")
    names = [name, pick.model_id, pick.model_path]
    single_file = status.get("model_kind") == "single_file"
    if single_file and pick.model_kind == "pipeline":
        return False
    named_by_repo = pick.model_kind == "single_file" if single_file else not pick.gguf_filename
    if named_by_repo and not resident_is_gguf(status):
        from core.inference.diffusion_families import canonical_base

        # A page loads the vendor's name while the files on disk carry the mirror's.
        resident, names = canonical_base(resident), [canonical_base(alias) for alias in names]
    if not any(same_identity(resident, alias) for alias in names):
        return False
    if not partition_matches(status, pick):
        return False
    if pick.model_kind == "single_file" and not resident_is_gguf(status):
        # Loose checkpoints in one folder share model_path: only the file tells them apart.
        return os.path.normcase(str(status.get("gguf_filename") or "")) == os.path.normcase(
            pick.gguf_filename or ""
        )
    if pick.model_kind != "gguf" and not resident_is_gguf(status):
        return True
    resident_filename = str(status.get("gguf_filename") or "").strip()
    if resident_filename:
        return os.path.normcase(resident_filename) == os.path.normcase(pick.gguf_filename or "")
    loaded_quant = str(status.get("gguf_variant") or "").strip().lower()
    return loaded_quant == published_token(pick)


def satisfied_by(status: dict[str, Any], name: str, pick: MediaModelPick) -> bool:
    """Matches name and on-disk path, plus quant for GGUFs; never on base_repo, a shared companion repo."""
    if not resident_is_pick(status, name, pick):
        return False
    # only a resident filename can tell same-token builds apart; without one ambiguity blocks the skip
    return not pick.ambiguous or bool(str(status.get("gguf_filename") or "").strip())


def expected_partition(pick: MediaModelPick) -> Optional[str]:
    try:
        from core.inference.video_families import detect_video_family
        from core.inference.video_minimax_h3 import H3_TASK_KEYFRAMES, h3_transformer_task
        from utils.gguf_names import h3_partition
    except Exception:  # noqa: BLE001 -- no h3 support here means no partition to name
        return None
    name = Path(pick.gguf_filename or "").name.lower()
    if name.startswith("minimax_h3_") or h3_partition(name) is not None:
        return h3_transformer_task(name)
    try:
        for needle in (pick.model_id, pick.model_path):
            fam = detect_video_family(needle) if needle else None
            if fam is not None and getattr(fam, "name", "") == _H3_FAMILY:
                return H3_TASK_KEYFRAMES
    except Exception:  # noqa: BLE001 -- a probe failure must not name a partition
        return None
    return None


def partition_matches(status: dict[str, Any], pick: Optional[MediaModelPick] = None) -> bool:
    """Derived from the checkpoint: a hardcoded keyframe default would reject a ref2va build."""
    resident = str(status.get("h3_task") or "").strip().lower()
    if not resident:
        return True
    try:
        from core.inference.video_minimax_h3 import H3_TASK_KEYFRAMES, h3_transformer_task
        from utils.gguf_names import h3_named_task
    except Exception:  # noqa: BLE001 -- no h3 support here means nothing to compare
        return True
    filename = (pick.gguf_filename if pick else None) or ""
    if filename.lower().endswith(".gguf") and h3_named_task(filename) is None:
        return True  # either mode runs on this file
    expected = h3_transformer_task(filename) if filename else H3_TASK_KEYFRAMES
    return resident == str(expected or "").strip().lower()


__all__ = [
    "IMAGE_TASK",
    "VIDEO_TASK",
    "MediaModelPick",
    "available_media_model_ids",
    "expected_partition",
    "identity_key",
    "invalidate_index",
    "partition_matches",
    "published_token",
    "resident_is_gguf",
    "resident_is_pick",
    "resolve_local_media_model",
    "same_identity",
    "satisfied_by",
]
