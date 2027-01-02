# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from fastapi import HTTPException
from loggers import get_logger
from utils.scan_memo import in_scan_memo

from hub.utils import companion_assets, download_registry
from hub.utils.gguf import gguf_variant_key
from hub.services.models import cache_inventory
from hub.services.models.own_model_files import OwnFiles, own_model_files
from hub.services.models.common import _is_main_gguf_filename
from hub.utils.paths import is_valid_gguf_variant as _is_valid_gguf_variant
from hub.utils.paths import is_valid_repo_id as _is_valid_repo_id

logger = get_logger(__name__)


def _links_from_other_models(repo_info, path: str) -> Optional[tuple[int, str]]:
    try:
        from huggingface_hub.utils import _shared_blobs

        repo_dir = Path(os.path.abspath(repo_info.repo_path))
        blob = repo_dir / "blobs" / os.path.basename(os.readlink(path))
        stored = _shared_blobs.shared_blob_target(blob, repo_dir.parent)
        if stored is None:
            return None
        names = _shared_blobs._read_valid_manifest_references(stored, repo_dir.parent)
    except (ImportError, AttributeError, TypeError, OSError):
        return None
    # Names unreadable or missing this blob: assume another link keeps the file.
    return (len(names), str(blob)) if names and blob in names else (sys.maxsize, str(blob))


class _Freed:
    def __init__(self) -> None:
        self._sizes: dict[str, int] = {}
        self._links: dict[str, int] = {}
        self._names: dict[str, set[str]] = {}
        self._kept: set[str] = set()

    def copy(self) -> _Freed:
        other = _Freed()
        other._sizes, other._links = dict(self._sizes), dict(self._links)
        other._names = {key: set(names) for key, names in self._names.items()}
        other._kept = set(self._kept)
        return other

    def files(self) -> dict[str, int]:
        return {
            key: size
            for key, size in self._sizes.items()
            if key not in self._kept and self._links.get(key, 0) <= len(self._names.get(key, ()))
        }

    def holds(self, files: dict[str, int]) -> bool:
        return any(files.get(key, 0) > 0 for key in self._sizes)

    def total(self) -> int:
        return sum(self.files().values())

    def whole(self) -> int:
        return sum(size for key, size in self._sizes.items() if key not in self._kept)

    def add(
        self,
        repo_info,
        only = None,
    ) -> int:
        from hub.services.models.cache_inventory import _blob_key

        before = self.total()
        for revision in getattr(repo_info, "revisions", ()) or ():
            rev_id = getattr(revision, "commit_hash", None) or str(id(revision))
            snapshot = getattr(revision, "snapshot_path", None)
            for f in getattr(revision, "files", ()) or ():
                name = str(getattr(f, "file_name", "") or "")
                path = getattr(f, "file_path", None)
                if path and snapshot:
                    try:
                        name = Path(path).relative_to(Path(snapshot)).as_posix()
                    except ValueError:
                        pass
                key = _blob_key(f, f"{rev_id}:{name}")
                if not key.startswith("inode:"):
                    # Only an inode says that two models have the same file.
                    key = f"{id(repo_info)}:{key}"
                if only is not None and not only(name, Path(path) if path else None):
                    self._kept.add(key)
                    continue
                self._sizes[key] = int(getattr(f, "size_on_disk", 0) or 0)
                name = str(path)
                if path and os.path.islink(path):
                    if (stored := _links_from_other_models(repo_info, path)) is not None:
                        self._links[key], name = stored
                        self._names.setdefault(key, set()).add(name)
                elif path:
                    with contextlib.suppress(OSError):
                        self._links[key] = os.stat(path).st_nlink
                        self._names.setdefault(key, set()).add(name)
        return self.total() - before


def _repo_blob_bytes(
    repo_info,
    *,
    only = None,
    freed: bool | _Freed = False,
) -> int:
    """A blob counts only if all its references match; with freed, not if another hard link keeps it on disk."""
    if isinstance(freed, _Freed):
        return freed.add(repo_info, only)
    files = _Freed()
    files.add(repo_info, only)
    return files.total() if freed else files.whole()


_repo_holds_denoiser = companion_assets.repo_holds_denoiser


def _account_scans() -> list:
    scans = cache_inventory.all_hf_cache_scans()
    access = cache_inventory._account_access()
    if not access.managed_account():
        return scans
    return [
        replace(scan, repos = frozenset(access.filter_model_rows(list(scan.repos or ()))))
        for scan in scans
    ]


def _running_downloads() -> list:
    repos = []
    for ref in download_registry.get_models_registry().active_job_refs():
        meta = ref.metadata
        repo_id, _, variant = ref.key.partition("::")
        names = list(getattr(meta, "scoped_files", ()) or ())
        if not names:
            variant = (meta and meta.variant) or variant
            names = [f"{variant}.gguf" if variant else "transformer/model.safetensors"]
        files = [SimpleNamespace(file_name = name, file_path = name) for name in names]
        repos.append(
            SimpleNamespace(
                repo_id = (meta and meta.repo_id) or repo_id,
                repo_type = "model",
                repo_path = "",
                revisions = [SimpleNamespace(files = files)],
            )
        )
    return repos


def _stopped_downloads(scans) -> list:
    from hub.utils.hf_cache_state import repo_cache_dir_has_incomplete_blobs

    known = companion_assets.known_companion_base_ids()
    names = ("model.gguf", "transformer/model.safetensors")
    files = [SimpleNamespace(file_name = name, file_path = name) for name in names]
    return [
        SimpleNamespace(
            repo_id = repo.repo_id,
            repo_type = "model",
            repo_path = "",
            revisions = [SimpleNamespace(files = files)],
        )
        for repo_key, copies in _repos_by_id(scans).items()
        if repo_key not in known
        for repo in copies
        if not _repo_holds_denoiser(repo)
        and repo_cache_dir_has_incomplete_blobs(Path(repo.repo_path))
    ]


def stopped_download_needs(repo_id: str, scans) -> bool:
    stopped = _stopped_downloads(scans)
    return bool(stopped) and bool(_required(scans, stopped).get(repo_id.strip().lower()))


def _required(scans, running, **kwargs) -> dict[str, set[str]]:
    scans = [*scans, _SingleRepoScan(running)] if running else scans
    return companion_assets.required_companion_bases(scans, **kwargs)


def _repos_by_id(cache_scans) -> dict[str, list]:
    out: dict[str, list] = {}
    for scan in cache_scans or ():
        for repo in getattr(scan, "repos", ()) or ():
            try:
                if str(getattr(repo, "repo_type", "")) != "model":
                    continue
                key = str(getattr(repo, "repo_id", "") or "").strip().lower()
            except Exception:  # noqa: BLE001 -- one unreadable row never hides the rest
                continue
            if key:
                out.setdefault(key, []).append(repo)
    return out


def _variant_keys(
    repo_info,
    variant: str,
    preferred_path: Optional[str] = None,
) -> set[str]:
    """Deletion keys, because path-qualified checkpoints do not match bare quant labels."""
    from hub.services.models.deletion import _variant_keys_to_delete
    return {key.lower() for key in _variant_keys_to_delete(repo_info, variant, preferred_path)}


def _variant_bytes(
    repo_info,
    variant: str,
    preferred_path: Optional[str] = None,
    *,
    freed: bool = True,
) -> int:
    from hub.services.models.deletion import (
        _variant_package_scope,
        _main_gguf_variant_keys,
        _main_key,
    )

    wanted = _variant_keys(repo_info, variant, preferred_path)
    main_keys = _main_gguf_variant_keys(repo_info, preferred_path)
    package_files, protected = _variant_package_scope(repo_info, variant, preferred_path)

    def _matches(name: str, path: Optional[Path]) -> bool:
        return (
            path is not None
            and name not in protected
            and (
                name in package_files
                or (_is_main_gguf_filename(name) and _main_key(path, main_keys) in wanted)
            )
        )

    return _repo_blob_bytes(repo_info, only = _matches, freed = freed)


def _remaining_main_gguf_variants(
    repo_info,
    *,
    excluding: Optional[str] = None,
    preferred_path: Optional[str] = None,
) -> set[str]:
    from hub.services.models.deletion import (
        _variant_package_scope,
        _main_gguf_variant_keys,
        _repo_file_matches,
    )

    skip = _variant_keys(repo_info, excluding, preferred_path) if excluding else set()
    package_files, protected = (
        _variant_package_scope(repo_info, excluding, preferred_path)
        if excluding
        else (frozenset(), frozenset())
    )
    removed_package_paths = {
        snap
        for snap, _blob, name in _repo_file_matches(repo_info, lambda name: name in package_files)
        if name not in protected
    }
    parts = companion_assets.hosted_supporting_names(str(repo_info.repo_id))
    # deletion keys keep sibling builds with the same quant distinct
    return {
        key.lower()
        for path, key in _main_gguf_variant_keys(repo_info, preferred_path).items()
        if path not in removed_package_paths
        and key
        and key.lower() not in skip
        and path.name.lower() not in parts
    }


def companion_dependents(
    base_repo_id: str,
    cache_scans = None,
    *,
    ignore_repo_ids = (),
    own_files = None,
) -> list[str]:
    scans = cache_scans if cache_scans is not None else cache_inventory.all_hf_cache_scans()
    if own_files is None:
        own_files = own_model_files(scans, fresh = True).files
    key = (base_repo_id or "").strip().lower()
    running = _running_downloads()
    required = _required(scans, running, ignore_repo_ids = ignore_repo_ids, own_files = own_files)
    holders = set(required.get(key, ()))
    if not holders and running and not _required(scans, ()).get(key):
        holders = {repo.repo_id for repo in running if _required(scans, [repo]).get(key)}
    return sorted(holders)


def _variant_is_a_required_companion_asset(repo_id: str, variant: str, own_files) -> bool:
    from hub.services.models.deletion import _variant_is_a_required_companion_asset as _impl
    return _impl(repo_id, variant, own_files)


def _delete_with(
    repo_id: str,
    blockers: list[str],
    scans,
    by_id: dict[str, list],
    target_ids: list[str],
    own_files,
    freed: _Freed,
) -> list[dict]:
    # One delete removes one copy, and models can keep using another, mirrors included.
    seen = {name.strip().lower() for name in target_ids}
    names = {name.strip().lower() for name in companion_assets._with_mirrors([repo_id])}
    names -= {name.strip().lower() for name in blockers}
    if sum(len(by_id.get(name, [])) for name in names | seen) != 1 or not seen & by_id.keys():
        return []
    order: list[str] = []

    def visit(name: str) -> None:
        key = name.strip().lower()
        if key in seen:
            return
        seen.add(key)
        if companion_assets.is_companion_base(name):
            for holder in companion_dependents(
                name, scans, ignore_repo_ids = [name, *target_ids], own_files = own_files
            ):
                visit(holder)
        order.append(key)

    for blocker in blockers:
        visit(blocker)
    # A copy in another cache holding only shared assets blocks nothing, so it stays.
    chosen = {
        key: [r for r in by_id.get(key, []) if companion_assets.repo_is_install(r, scans)]
        or by_id.get(key, [])
        for key in order
    }

    def still_blocking() -> set[str]:
        gone = {id(repo) for copies in chosen.values() for repo in copies}
        left = [
            _SingleRepoScan([repo for repo in scan.repos or () if id(repo) not in gone])
            for scan in scans
        ]
        required = companion_assets.required_companion_bases(
            left, ignore_repo_ids = target_ids, own_files = own_files
        )
        holders = set().union(*(required.get(key, set()) for key in seen))
        return {name.strip().lower() for name in holders}

    for key in still_blocking() & chosen.keys():
        chosen[key] = by_id.get(key, [])
    if order and still_blocking():
        return []
    return [
        {
            "repo_id": str(repo.repo_id),
            "size_bytes": freed.add(repo),
            "cache_path": str(Path(repo.repo_path)),
        }
        for copies in chosen.values()
        for repo in copies
    ]


def _delete_impact_blocking(
    repo_id: str,
    variant: Optional[str],
    cache_path: Optional[str] = None,
    preferred_path: Optional[str] = None,
) -> dict:
    scans = _account_scans()
    by_id = _repos_by_id(scans)
    # A base listed from its artifact mirror's copy is that copy, not a second user of it.
    mirror_id = (
        cache_inventory.artifact_mirror_delete_id(repo_id, cache_path) if variant is None else None
    )
    stored_id = mirror_id or repo_id
    all_copies = by_id.get(stored_id.strip().lower(), [])
    from hub.utils.gguf_sources import cached_gguf_action_path

    cache_path = cached_gguf_action_path(repo_id, variant, cache_path, preferred_path)
    repos = all_copies
    surviving = []
    if cache_path:
        from hub.utils.hf_cache_state import resolve_delete_target_root

        root = resolve_delete_target_root(
            "model",
            stored_id,
            cache_path,
            {Path(repo.repo_path).parent.resolve() for repo in all_copies},
        )
        if root is None:
            raise HTTPException(status_code = 400, detail = "Invalid cache_path")
        repos = [repo for repo in all_copies if Path(repo.repo_path).parent.resolve() == root]
        surviving = [repo for repo in all_copies if repo not in repos]

    freed = _Freed()
    for repo_info in repos:
        if variant:
            _variant_bytes(repo_info, variant, preferred_path, freed = freed)
        else:
            freed.add(repo_info)

    # Companions are reclaimable only when no runnable checkpoint survives.
    removes_last_checkpoint = not any(
        companion_assets.repo_is_install(repo, scans) for repo in surviving
    )
    if variant:
        for repo_info in repos:
            if _remaining_main_gguf_variants(
                repo_info, excluding = variant, preferred_path = preferred_path
            ):
                removes_last_checkpoint = False
                break

    ignore = [repo_id, stored_id] if removes_last_checkpoint else []
    own_bases = companion_assets.required_companion_bases(
        [_SingleRepoScan(repos)] if repos else [],
    )
    is_base = companion_assets.is_companion_base(repo_id)
    own = own_model_files(scans) if is_base or own_bases else OwnFiles()
    required_after = _required(
        scans, _running_downloads(), ignore_repo_ids = ignore, own_files = own.files
    )
    retained: list[dict] = []
    freeable: list[dict] = []
    own_parts: list[dict] = []
    later = freed.copy()
    from hub.utils.model_part_repos import PartRepos

    part_repos = PartRepos(scans)
    # Leaves out weights of another model of the family, which own_bases does not tell apart.
    needed = companion_assets.required_companion_bases(scans) if ignore else required_after
    offerable = companion_assets.known_companion_base_ids()
    for base_key in sorted(own_bases):
        base_repos = by_id.get(base_key, [])
        if not base_repos:
            continue
        base_bytes = sum(_repo_blob_bytes(r) for r in base_repos)
        display = str(getattr(base_repos[0], "repo_id", base_key))
        holders = sorted(required_after.get(base_key, set()))
        entry = {"repo_id": display, "size_bytes": base_bytes, "needed_by": holders}
        if holders:
            retained.append(entry)
        elif own.unread:
            continue
        # Must match orphan_companions_response's offerability test, since this row points at that list.
        elif base_key in offerable and any(not _repo_holds_denoiser(r) for r in base_repos):
            if base_key in needed and part_repos.belongs_to(base_key, [repo_id, stored_id]):
                parts = [repo for repo in base_repos if not _repo_holds_denoiser(repo)]
                own_parts += [
                    {
                        "repo_id": str(repo.repo_id),
                        "size_bytes": freed.add(repo),
                        "cache_path": str(Path(repo.repo_path)),
                    }
                    for repo in parts
                ]
                for repo in parts:
                    later.add(repo)
            else:
                entry["size_bytes"] = sum(later.add(repo) for repo in base_repos)
                freeable.append(entry)

        # The orphan list is table-only, so never advertise a base known only by a recorded link.
    parts = companion_assets.hosted_supporting_names(stored_id) if variant else ()
    if parts and removes_last_checkpoint:
        holders = sorted(required_after.get(stored_id.strip().lower(), ()))
        left = sum(
            _repo_blob_bytes(r, only = lambda name, _path: name.lower() in parts, freed = not holders)
            for r in repos
        )
        left -= sum(
            _variant_bytes(r, variant, preferred_path, freed = not holders)
            for r in repos
            if not _repo_holds_denoiser(r)
        )
        if left and (holders or not own.unread):
            entry = {"repo_id": stored_id, "size_bytes": left, "needed_by": holders}
            (retained if holders else freeable).append(entry)
    target_ids = [repo_id, stored_id]
    shared = is_base and (
        variant is None or _variant_is_a_required_companion_asset(repo_id, variant, own.files)
    )
    blocked_by = (
        companion_dependents(repo_id, scans, ignore_repo_ids = target_ids, own_files = own.files)
        if shared
        else []
    )
    return {
        "repo_id": repo_id,
        "variant": variant,
        "reclaimed_bytes": freed.total(),
        "own_parts": own_parts,
        "cache_path": cache_path,
        "retained_companions": retained,
        "freeable_companions": freeable,
        "blocked_by": blocked_by,
        "own_files_blocking": sorted({f.name for f in own.files} & set(blocked_by)),
        "delete_with": _delete_with(
            repo_id, blocked_by, scans, by_id, target_ids, own.files, freed.copy()
        ),
        "unread_folders": [*own.unread, *own.unread_parts] if shared else [],
    }


class _SingleRepoScan:
    def __init__(self, repos):
        self.repos = repos


def _folder_delete_impact_blocking(
    repo_id: str, variant: Optional[str], umbrella: str, keys: list[str], cache_path: Optional[str]
) -> dict:
    impacts = [_delete_impact_blocking(umbrella, key, cache_path) for key in keys]

    def merged(field: str) -> list[dict]:
        rows = {row["repo_id"]: row for impact in impacts for row in impact[field]}
        return list(rows.values())

    return {
        "repo_id": repo_id,
        "variant": variant,
        "reclaimed_bytes": sum(impact["reclaimed_bytes"] for impact in impacts)
        + (_shared_folder_extra_bytes(repo_id, keys) if len(keys) > 1 else 0),
        "cache_path": impacts[0]["cache_path"],
        "retained_companions": merged("retained_companions"),
        "freeable_companions": merged("freeable_companions"),
        "blocked_by": sorted({name for impact in impacts for name in impact["blocked_by"]}),
    }


def _shared_folder_extra_bytes(repo_id: str, keys: list[str]) -> int:
    """Shared bytes are freed only with the last variant deleted."""
    from core.inference.audio_cpp_models import resolve, snapshot_dirs

    model = resolve(repo_id, network = False)
    if model is None or not model.repo_id:
        return 0
    from hub.services.models import downloads

    # Delete keeps a variant's extras while a sibling in its directory downloads; match that.
    busy = {
        key.rsplit("/", 1)[0].lower() + "/"
        for key in keys
        if downloads.registry.has_active_peer_variant(
            model.repo_id, key, prefix = key.rsplit("/", 1)[0] + "/"
        )
    }
    deleting = {key.lower() for key in keys}
    listed: dict[str, int] = {}
    kept: set[str] = set()
    for candidate in model.cache_variants:
        files = {f.path for f in candidate.files}
        if candidate.primary and gguf_variant_key(candidate.primary).lower() in deleting:
            for path in files:
                listed[path] = listed.get(path, 0) + 1
        else:
            kept |= files
    total = 0
    seen: set[Path] = set()
    shared = (
        p
        for p, count in listed.items()
        if count > 1 and p not in kept and not any(p.lower().startswith(d) for d in busy)
    )
    for path in sorted(shared):
        for snapshot in snapshot_dirs(model.repo_id):
            try:
                blob = (snapshot / path).resolve(strict = True)
            except OSError:
                continue
            if blob not in seen:
                seen.add(blob)
                total += blob.stat().st_size
    return total


@in_scan_memo
async def delete_impact_response(
    repo_id: str,
    variant: Optional[str] = None,
    cache_path: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> dict:
    from core.inference.audio_cpp_models import cached_folder_target

    folder = await asyncio.to_thread(cached_folder_target, repo_id, (variant or "").strip() or None)
    if folder is not None:
        umbrella, keys = folder
        if not keys:
            raise HTTPException(status_code = 404, detail = "Model not found in cache")
        return await asyncio.to_thread(
            _folder_delete_impact_blocking, repo_id, variant, umbrella, keys, cache_path
        )
    if not _is_valid_repo_id(repo_id):
        raise HTTPException(status_code = 400, detail = "Invalid repo_id format")
    variant = (variant or "").strip() or None
    if variant is not None and not _is_valid_gguf_variant(variant):
        raise HTTPException(status_code = 400, detail = f"Invalid gguf_variant: {variant!r}")
    preferred_path = None
    if variant is not None:
        try:
            from hub.services.models import gguf_variants
            preferred_path = await gguf_variants.cached_gguf_variant_source_path(
                repo_id, variant, hf_token
            )
        except Exception as exc:  # noqa: BLE001 -- local readiness is the offline fallback
            logger.debug(
                "Could not resolve the scoped GGUF source for %s [%s]: %s",
                repo_id,
                variant,
                download_registry.scrub_secrets(str(exc), hf_token = hf_token),
            )
    return await asyncio.to_thread(
        _delete_impact_blocking, repo_id, variant, cache_path, preferred_path
    )


def _orphan_companions_blocking() -> dict:
    scans = _account_scans()
    by_id = _repos_by_id(scans)
    own = own_model_files(scans)
    unread = [*own.unread, *own.unread_parts]
    if own.unread:
        return {"companions": [], "total_bytes": 0, "unread_folders": unread, "withheld": True}
    # A model that this account cannot see needs its files too.
    running = _running_downloads()
    everything = cache_inventory.all_hf_cache_scans()
    required = _required(
        everything, [*running, *_stopped_downloads(everything)], own_files = own.files
    )
    downloading = {repo.repo_id.lower() for repo in running}
    known = companion_assets.known_companion_base_ids()
    # A mirror with a GGUF in ANY root is installed; its copies elsewhere feed that GGUF.
    artifact_ggufs = cache_inventory._artifact_gguf_repo_ids(scans)

    offered: list[tuple] = []
    together = _Freed()
    for base_key in sorted(known & set(by_id)):
        if required.get(base_key) or base_key in artifact_ggufs or base_key in downloading:
            continue
        repos = by_id[base_key]
        # Mirrors are judged by root checkpoints only; transformer/ shards there are not installs.
        folders = not cache_inventory._hosts_artifacts(base_key)
        repos = [
            r
            for r in repos
            if not _repo_holds_denoiser(r, folders = folders)
            and not companion_assets.leftover_is_needed(r, repos)
        ]
        if not repos:
            continue
        # One row per cache root: a delete is scoped to a single cache.
        for repo in repos:
            alone = _Freed()
            alone.add(repo)
            together.add(repo)
            offered.append((repo, alone))
    freed = together.files()
    offered = [(repo, alone) for repo, alone in offered if alone.holds(freed)]
    orphans: list[dict] = []
    for repo, alone in offered:
        # Must be the repo dir: scoped_delete_root rejects a bare cache root.
        try:
            cache_path = str(Path(getattr(repo, "repo_path")))
        except (TypeError, OSError):
            cache_path = None
        orphans.append(
            {
                "repo_id": str(repo.repo_id),
                "size_bytes": alone.total(),
                "cache_path": cache_path,
            }
        )
    only_together = freed.keys() - {key for _repo, alone in offered for key in alone.files()}
    shared: dict[tuple[int, ...], int] = {}
    for key in only_together:
        rows = tuple(i for i, (_repo, alone) in enumerate(offered) if alone.holds({key: 1}))
        shared[rows] = shared.get(rows, 0) + freed[key]
    return {
        "companions": orphans,
        "shared_files": [
            {"companions": list(rows), "size_bytes": size} for rows, size in sorted(shared.items())
        ],
        "total_bytes": together.total(),
        "unread_folders": unread,
    }


@in_scan_memo
async def orphan_companions_response() -> dict:
    return await asyncio.to_thread(_orphan_companions_blocking)
