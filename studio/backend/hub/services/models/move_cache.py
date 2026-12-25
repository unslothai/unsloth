# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Build an independent Hugging Face repository and reclaim only verified cache blobs."""

from __future__ import annotations

import errno
import os
import secrets
import shutil
import stat
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from hub.schemas.inventory import LocalModelInfo
from hub.services.models import deletion, local_inventory
from hub.services.models.move_storage import (
    _NO_HARDLINK_ERRNOS,
    _NO_HARDLINK_WINERRORS,
    _NO_SYMLINK_ERRNOS,
    _NO_SYMLINK_WINERRORS,
    _copy_dir_rebasing_symlinks,
    _identity,
    _is_dir_if_present,
    _is_reparse_link,
    _raise_walk_error,
    _rebased_symlink_target,
    copy_checked,
    remove_tree,
)
from hub.utils.host_paths import scrub_paths
from loggers import get_logger
from utils.paths.path_utils import MOVE_STAGING_PREFIX

logger = get_logger(__name__)
_HUB_PREFIXES = ("models--", "datasets--", "spaces--")


def _collect_other_hub_inodes(src_repo_real: Path) -> Optional[set[tuple[int, int]]]:
    hub_dir = src_repo_real.parent
    referenced: set[tuple[int, int]] = set()
    try:
        siblings = list(hub_dir.iterdir())
    except OSError:
        return None
    walk_failed = False

    def _on_walk_error(_exc: OSError) -> None:
        nonlocal walk_failed
        walk_failed = True

    for sibling in siblings:
        if sibling.name == src_repo_real.name or not sibling.name.startswith(_HUB_PREFIXES):
            continue
        try:
            if not _is_dir_if_present(sibling):
                continue
        except OSError:
            return None
        for sub_name in ("blobs", "snapshots"):
            sub_dir = sibling / sub_name
            try:
                if not _is_dir_if_present(sub_dir):
                    continue
            except OSError:
                return None
            for root, _dirs, files in os.walk(sub_dir, onerror = _on_walk_error):
                if walk_failed:
                    return None
                for fname in files:
                    fpath = Path(root) / fname
                    try:
                        st = os.stat(fpath)
                    except OSError as exc:
                        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                            continue
                        return None
                    if stat.S_ISREG(st.st_mode):
                        referenced.add((st.st_dev, st.st_ino))
            if walk_failed:
                return None
    return referenced


def _has_engram_tables(repo: Path) -> bool:
    from core.inference.engram_tables import cached_engram_tables
    snapshots = repo / "snapshots"
    return _is_dir_if_present(snapshots) and any(
        cached_engram_tables(snapshot) for snapshot in snapshots.iterdir()
    )


def _check_cache_destination(row: LocalModelInfo, src: Path, dst_parent: Path) -> None:
    from hub.utils.hf_cache_state import hf_cache_roots
    from utils.hf_cache_settings import active_hf_hub_cache
    from utils.hidden_models import is_decision_api_model, is_selected_embedder
    from utils.utils import _hf_cache_roots

    repo_id = row.model_id
    if _identity(dst_parent) == _identity(active_hf_hub_cache()):
        return
    if deletion._companion_share_blocks_delete(repo_id):
        raise HTTPException(
            status_code = 409,
            detail = "Other installed models need these shared files. Select 'Leave a symlink in the original folder' to keep them available.",
        )
    if is_decision_api_model(repo_id):
        roots = [active_hf_hub_cache()]
    elif is_selected_embedder(repo_id):
        roots = _hf_cache_roots()
    elif not local_inventory._filter_hidden_models([row]) or _has_engram_tables(src):
        roots = hf_cache_roots()
    else:
        return
    if not any(_identity(dst_parent) == _identity(root) for root in roots):
        raise HTTPException(
            status_code = 409,
            detail = "This model loads from the cache. Select 'Leave a symlink in the original folder' to keep it available.",
        )


def _check_download_state(repo: Path, repo_id: str) -> None:
    from hub.utils import download_manifest, hf_cache_state, inventory_scan

    # Resume state is keyed by cache root. Even a single interrupted quant matters.
    if (
        hf_cache_state.repo_cache_dir_has_incomplete_blobs(repo)
        or download_manifest.has_cancel_marker("model", repo_id, hub_cache = repo.parent)
        or any(download_manifest.iter_variant_markers("model", repo_id, hub_cache = repo.parent))
        or inventory_scan._manifest_partial("model", repo_id, repo_cache_dir = repo)
        or any(
            inventory_scan._manifest_partial("model", repo_id, variant, repo_cache_dir = repo)
            for variant, _ in download_manifest.iter_variant_manifests(
                "model", repo_id, hub_cache = repo.parent
            )
        )
    ):
        raise HTTPException(
            status_code = 409,
            detail = "Finish or remove the incomplete download before moving this model.",
        )


def _materialize_snapshot_blob(blob: Path, entry: Path) -> None:
    try:
        os.link(blob, entry)
    except OSError as exc:
        if (
            exc.errno not in _NO_HARDLINK_ERRNOS
            and getattr(exc, "winerror", None) not in _NO_HARDLINK_WINERRORS
        ):
            raise
        copy_checked(blob, entry)


def _publish_snapshot_blob(blob: Path, entry: Path, active_cache: bool) -> None:
    # Local media loaders require GGUF files to resolve inside the snapshot.
    if not active_cache and entry.suffix.lower() == ".gguf":
        _materialize_snapshot_blob(blob, entry)
        return
    try:
        os.symlink(os.path.relpath(blob, entry.parent), entry)
    except OSError as exc:
        if (
            exc.errno not in _NO_SYMLINK_ERRNOS
            and getattr(exc, "winerror", None) not in _NO_SYMLINK_WINERRORS
        ):
            raise
        _materialize_snapshot_blob(blob, entry)


def _stage_hf_repo_blocking(
    src_repo: Path,
    dst_parent: Path,
    work: Path | None = None,
) -> tuple[Path, Path, Path, list[tuple[Path, tuple[int, int]]]]:
    if not src_repo.exists() and not _is_reparse_link(src_repo):
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    if not src_repo.is_dir():
        raise HTTPException(status_code = 400, detail = "Hugging Face model path is not a directory")

    dst_repo = dst_parent / src_repo.name
    active_cache = _identity(dst_parent) == _identity(
        local_inventory._local_inventory_sources().hf_cache_dir
    )
    src_repo_real = src_repo.resolve()
    staging = (work or dst_parent) / f"{MOVE_STAGING_PREFIX}{src_repo.name}-{secrets.token_hex(6)}"
    staged_blob_by_inode: dict[tuple[int, int], str] = {}
    used_blob_names: set[str] = set()
    external_blobs_to_check: list[tuple[Path, tuple[int, int]]] = []

    try:
        staging.mkdir(mode = 0o700, parents = True, exist_ok = False)
        directory_metadata = [(src_repo, staging)]
        src_blobs = src_repo / "blobs"
        dst_blobs = staging / "blobs"
        if _is_dir_if_present(src_blobs):
            dst_blobs.mkdir(parents = True, exist_ok = True)
            directory_metadata.append((src_blobs, dst_blobs))
            for entry in src_blobs.iterdir():
                dst_blob = dst_blobs / entry.name
                if entry.is_dir() and not _is_reparse_link(entry):
                    shutil.copytree(entry, dst_blob, symlinks = True)
                    continue
                if _is_reparse_link(entry):
                    try:
                        target = entry.resolve(strict = True)
                        st = os.stat(target)
                    except OSError:
                        os.symlink(os.readlink(entry), dst_blob)
                        continue
                    if stat.S_ISREG(st.st_mode):
                        copy_checked(target, dst_blob)
                        inode_key = (st.st_dev, st.st_ino)
                        staged_blob_by_inode.setdefault(inode_key, entry.name)
                        used_blob_names.add(entry.name)
                        if deletion.shared_blob_target is not None:
                            shared = deletion.shared_blob_target(entry, src_repo.parent)
                            if shared is not None and shared == target:
                                external_blobs_to_check.append((target, inode_key))
                    else:
                        os.symlink(os.readlink(entry), dst_blob)
                elif entry.is_file():
                    copy_checked(entry, dst_blob)
                    st = os.stat(entry)
                    staged_blob_by_inode.setdefault((st.st_dev, st.st_ino), entry.name)
                    used_blob_names.add(entry.name)

        src_snapshots = src_repo / "snapshots"
        dst_snapshots = staging / "snapshots"
        if _is_dir_if_present(src_snapshots):
            for root, dirs, files in os.walk(src_snapshots, onerror = _raise_walk_error):
                root_path = Path(root)
                rel_root = root_path.relative_to(src_snapshots)
                dst_root = dst_snapshots / rel_root
                dst_root.mkdir(parents = True, exist_ok = True)
                directory_metadata.append((root_path, dst_root))
                next_dirs: list[str] = []
                for dname in dirs:
                    src_sub = root_path / dname
                    if _is_reparse_link(src_sub):
                        link = dst_root / dname
                        rebased, _ = _rebased_symlink_target(src_sub, src_repo_real, link, staging)
                        os.symlink(rebased, link, target_is_directory = True)
                    else:
                        next_dirs.append(dname)
                dirs[:] = next_dirs
                for fname in files:
                    src_file = root_path / fname
                    dst_file = dst_root / fname
                    if src_file.is_symlink():
                        try:
                            target = src_file.resolve(strict = True)
                            st = os.stat(target)
                        except OSError:
                            os.symlink(os.readlink(src_file), dst_file)
                            continue
                        if stat.S_ISREG(st.st_mode):
                            inode_key = (st.st_dev, st.st_ino)
                            blob_name = staged_blob_by_inode.get(inode_key)
                            if blob_name is None:
                                candidate = target.name or "blob"
                                blob_name = candidate
                                idx = 1
                                while blob_name in used_blob_names:
                                    blob_name = f"{candidate}-{idx}"
                                    idx += 1
                                dst_blobs.mkdir(parents = True, exist_ok = True)
                                copy_checked(target, dst_blobs / blob_name)
                                staged_blob_by_inode[inode_key] = blob_name
                                used_blob_names.add(blob_name)
                            _publish_snapshot_blob(dst_blobs / blob_name, dst_file, active_cache)
                        else:
                            os.symlink(os.readlink(src_file), dst_file)
                    else:
                        st = src_file.stat()
                        blob_name = staged_blob_by_inode.get((st.st_dev, st.st_ino))
                        if blob_name is not None:
                            _publish_snapshot_blob(dst_blobs / blob_name, dst_file, active_cache)
                        else:
                            copy_checked(src_file, dst_file)

        for entry in src_repo.iterdir():
            if entry.name in ("blobs", "snapshots"):
                continue
            dst_entry = staging / entry.name
            if _is_reparse_link(entry):
                rebased_target, resolved = _rebased_symlink_target(
                    entry, src_repo_real, dst_entry, staging
                )
                is_dir = False
                try:
                    is_dir = resolved.is_dir() or entry.is_dir()
                except OSError:
                    is_dir = False
                os.symlink(rebased_target, dst_entry, target_is_directory = is_dir)
            elif entry.is_dir():
                _copy_dir_rebasing_symlinks(
                    entry, dst_entry, src_root = src_repo_real, dst_root = staging
                )
            elif entry.is_file():
                copy_checked(entry, dst_entry)
        for source, dest in reversed(directory_metadata):
            shutil.copystat(source, dest)
    except BaseException:
        remove_tree(staging, ignore_errors = True)
        raise

    return staging, dst_repo, src_repo_real, external_blobs_to_check


def reclaim_unused_blobs(
    src_repo_real: Path, external_blobs_to_check: list[tuple[Path, tuple[int, int]]]
) -> None:
    if external_blobs_to_check:
        still_referenced = _collect_other_hub_inodes(src_repo_real)
        if still_referenced is None:
            logger.warning(
                "Preserving external blobs referenced while moving %s because sibling cache discovery was incomplete",
                scrub_paths(src_repo_real),
            )
        else:
            for ext_path, ext_inode in external_blobs_to_check:
                if ext_inode not in still_referenced:
                    try:
                        # The Hub checks ownership, the reference manifest and the store lock.
                        st = ext_path.stat()
                        if (st.st_dev, st.st_ino) == ext_inode and deletion.sweep_shared_blob:
                            deletion.sweep_shared_blob(ext_path, cache_dir = src_repo_real.parent)
                    except OSError:
                        pass
