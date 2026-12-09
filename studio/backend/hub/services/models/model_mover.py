# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Move local and HF-cached models between registered custom folders."""

from __future__ import annotations

import asyncio
import errno
import os
import secrets
import shutil
import stat
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from loggers import get_logger

from hub.schemas.inventory import LocalModelInfo, MoveLocalModelResponse
from hub.services.models import (
    account_access,
    cache_inventory,
    deletion,
    downloads,
    local_inventory,
    local_model_actions,
)
from hub.storage import scan_folders
from hub.utils.host_paths import scrub_paths
from hub.utils.paths import normalize_path, resolve_cached_repo_id_case
from utils.models.model_config import colocated_split_shards

logger = get_logger(__name__)

MOVABLE_LOCAL_SOURCES = frozenset({"hf_cache", "custom", "models_dir", "lmstudio"})
_HUB_PREFIXES = ("models--", "datasets--", "spaces--")


def _identity(raw: str | os.PathLike) -> str:
    return os.path.normcase(os.path.realpath(os.path.expanduser(str(raw))))


def _hf_repo_dir_for_path(path: Path) -> Optional[Path]:
    for candidate in (path, *path.parents):
        if candidate.name.startswith("models--"):
            return candidate
    return None


async def _listed_row_for_move(
    path: str, row_id: Optional[str] = None
) -> tuple[LocalModelInfo, Path]:
    if not path or not path.strip():
        raise HTTPException(status_code = 400, detail = "path is required")
    wanted = _identity(path)
    requested_repo = _hf_repo_dir_for_path(Path(os.path.expanduser(normalize_path(path.strip()))))
    wanted_repo = _identity(requested_repo) if requested_repo is not None else None

    listing = await local_inventory.list_local_models_response()

    def _matches_row(row: LocalModelInfo) -> bool:
        if not row.path:
            return False
        if row_id is not None and row_id not in (row.id, row.load_id):
            return False
        if _identity(row.path) == wanted:
            return True
        if row.source == "hf_cache":
            row_repo = _hf_repo_dir_for_path(Path(row.path))
            if row_repo is not None:
                row_repo_id = _identity(row_repo)
                if row_repo_id == wanted or (
                    wanted_repo is not None and row_repo_id == wanted_repo
                ):
                    return True
        return False

    matches = [row for row in listing.models if _matches_row(row)]
    if not matches:
        raise HTTPException(status_code = 404, detail = "Model not found on device")

    movable = [row for row in matches if row.source in MOVABLE_LOCAL_SOURCES]
    if not movable:
        source_name = matches[0].source
        raise HTTPException(
            status_code = 400,
            detail = f"Models from '{source_name}' cannot be moved between folders",
        )

    chosen = movable[0]
    if chosen.source == "hf_cache":
        repo_dir = requested_repo or _hf_repo_dir_for_path(Path(chosen.path))
        if repo_dir is None:
            raise HTTPException(
                status_code = 400,
                detail = "Could not locate Hugging Face repository folder to move",
            )
        return chosen, repo_dir
    return chosen, Path(chosen.path)


def _allowed_destination_roots(custom_folders: list[dict]) -> list[Path]:
    sources = local_inventory._local_inventory_sources()
    roots: list[Path] = []
    for folder in custom_folders:
        raw = str(folder.get("path") or "").strip()
        if raw:
            roots.append(Path(normalize_path(raw)).expanduser())
    for hf_root in (sources.hf_cache_dir, *sources.known_hf_caches):
        if hf_root is not None and str(hf_root):
            roots.append(Path(hf_root).expanduser())
    return roots


def _validate_destination_dir(destination_dir: str, custom_folders: list[dict]) -> Path:
    if not destination_dir or not destination_dir.strip():
        raise HTTPException(status_code = 400, detail = "destination_dir is required")
    normalized = os.path.realpath(os.path.expanduser(normalize_path(destination_dir.strip())))
    if scan_folders.is_denied_system_path(normalized):
        raise HTTPException(
            status_code = 400, detail = "Destination folder is inside a protected system path"
        )
    if scan_folders.contains_sensitive_path_component(normalized):
        raise HTTPException(
            status_code = 400, detail = "Credential or configuration directories are not allowed"
        )
    allowed_ids = {_identity(root) for root in _allowed_destination_roots(custom_folders)}
    dst = Path(normalized)
    if _identity(dst) not in allowed_ids:
        raise HTTPException(
            status_code = 400,
            detail = "Destination must be a registered custom folder or Hugging Face cache folder",
        )
    if not dst.exists() or not dst.is_dir():
        raise HTTPException(
            status_code = 400, detail = "Destination folder does not exist or is not a directory"
        )
    if not os.access(dst, os.W_OK):
        raise HTTPException(status_code = 400, detail = "Destination folder is not writable")
    return dst


def _check_load_guards(spellings: tuple[str, ...]) -> Optional[str]:
    blocked = local_model_actions._load_state_blocks_delete(spellings)
    if blocked:
        return blocked.replace("deleting", "moving")
    for path in spellings:
        if deletion._audio_cpp_blocks_delete(path):
            return "Unload the audio model before moving"
    return None


def _reject_protected_or_invalid_target(
    src_target: Path, dst_parent: Path, protected: set[str]
) -> None:
    if src_target.is_symlink():
        raise HTTPException(
            status_code = 400,
            detail = "Cannot move a symbolic link alias; move the target model folder instead",
        )
    resolved = _identity(src_target)
    for root in protected:
        if resolved == root or root.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is a scanned folder itself and cannot be moved",
            )
    if _identity(src_target.parent) == _identity(dst_parent):
        raise HTTPException(status_code = 400, detail = "Model is already in that folder")
    if src_target.is_dir():
        dst_id = _identity(dst_parent)
        if dst_id == resolved or dst_id.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(status_code = 400, detail = "Cannot move a model into itself")


def _prune_empty_parents(start_parent: Path, protected: set[str]) -> None:
    try:
        parent = Path(os.path.realpath(start_parent))
    except OSError:
        return
    while _identity(parent) not in protected and parent != parent.parent:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _collect_other_hub_inodes(src_repo_real: Path) -> set[tuple[int, int]]:
    hub_dir = src_repo_real.parent
    referenced: set[tuple[int, int]] = set()
    try:
        siblings = list(hub_dir.iterdir())
    except OSError:
        return referenced
    for sibling in siblings:
        if sibling.name == src_repo_real.name or not sibling.name.startswith(_HUB_PREFIXES):
            continue
        if not sibling.is_dir():
            continue
        for sub_name in ("blobs", "snapshots"):
            sub_dir = sibling / sub_name
            if not sub_dir.is_dir():
                continue
            for root, _dirs, files in os.walk(sub_dir):
                for fname in files:
                    fpath = Path(root) / fname
                    try:
                        st = os.stat(fpath)
                        if stat.S_ISREG(st.st_mode):
                            referenced.add((st.st_dev, st.st_ino))
                    except OSError:
                        continue
    return referenced


def _move_hf_repo_blocking(
    src_repo: Path, dst_parent: Path, protected: set[str], leave_symlink: bool
) -> tuple[Path, bool]:
    if not src_repo.exists() and not src_repo.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(src_repo, dst_parent, protected)
    if not src_repo.is_dir():
        raise HTTPException(status_code = 400, detail = "Hugging Face model path is not a directory")

    dst_repo = dst_parent / src_repo.name
    if dst_repo.exists() or dst_repo.is_symlink():
        raise HTTPException(
            status_code = 409,
            detail = f"A model folder named '{src_repo.name}' already exists in the destination",
        )

    src_repo_real = src_repo.resolve()
    staging = dst_parent / f".unsloth-move-{src_repo.name}-{secrets.token_hex(6)}"
    staged_blob_by_inode: dict[tuple[int, int], str] = {}
    used_blob_names: set[str] = set()
    external_blobs_to_check: list[tuple[Path, tuple[int, int]]] = []

    def _record_external_blob(resolved_target: Path, inode_key: tuple[int, int]) -> None:
        if resolved_target == src_repo_real or resolved_target.is_relative_to(src_repo_real):
            return
        if resolved_target.is_relative_to(src_repo_real.parent):
            rel_to_hub = resolved_target.relative_to(src_repo_real.parent)
            if rel_to_hub.parts and not rel_to_hub.parts[0].startswith(_HUB_PREFIXES):
                external_blobs_to_check.append((resolved_target, inode_key))

    try:
        staging.mkdir(parents = True, exist_ok = False)
        src_blobs = src_repo / "blobs"
        dst_blobs = staging / "blobs"
        if src_blobs.is_dir():
            dst_blobs.mkdir(parents = True, exist_ok = True)
            for entry in src_blobs.iterdir():
                dst_blob = dst_blobs / entry.name
                if entry.is_dir() and not entry.is_symlink():
                    shutil.copytree(entry, dst_blob, symlinks = True)
                    continue
                if entry.is_symlink():
                    try:
                        target = entry.resolve(strict = True)
                        st = os.stat(target)
                    except OSError:
                        os.symlink(os.readlink(entry), dst_blob)
                        continue
                    if stat.S_ISREG(st.st_mode):
                        shutil.copy2(target, dst_blob)
                        inode_key = (st.st_dev, st.st_ino)
                        staged_blob_by_inode.setdefault(inode_key, entry.name)
                        used_blob_names.add(entry.name)
                        _record_external_blob(target, inode_key)
                    else:
                        os.symlink(os.readlink(entry), dst_blob)
                elif entry.is_file():
                    shutil.copy2(entry, dst_blob)
                    st = os.stat(entry)
                    staged_blob_by_inode.setdefault((st.st_dev, st.st_ino), entry.name)
                    used_blob_names.add(entry.name)

        src_snapshots = src_repo / "snapshots"
        dst_snapshots = staging / "snapshots"
        if src_snapshots.is_dir():
            for root, dirs, files in os.walk(src_snapshots):
                root_path = Path(root)
                rel_root = root_path.relative_to(src_snapshots)
                dst_root = dst_snapshots / rel_root
                dst_root.mkdir(parents = True, exist_ok = True)
                for dname in dirs:
                    src_sub = root_path / dname
                    if src_sub.is_symlink():
                        os.symlink(os.readlink(src_sub), dst_root / dname)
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
                                shutil.copy2(target, dst_blobs / blob_name)
                                staged_blob_by_inode[inode_key] = blob_name
                                used_blob_names.add(blob_name)
                                _record_external_blob(target, inode_key)
                            rel_target = os.path.relpath(dst_blobs / blob_name, dst_root)
                            os.symlink(rel_target, dst_file)
                        else:
                            os.symlink(os.readlink(src_file), dst_file)
                    else:
                        shutil.copy2(src_file, dst_file)

        for entry in src_repo.iterdir():
            if entry.name in ("blobs", "snapshots"):
                continue
            dst_entry = staging / entry.name
            if entry.is_symlink():
                os.symlink(os.readlink(entry), dst_entry)
            elif entry.is_dir():
                shutil.copytree(entry, dst_entry, symlinks = True)
            elif entry.is_file():
                shutil.copy2(entry, dst_entry)

        os.replace(staging, dst_repo)
    except BaseException:
        shutil.rmtree(staging, ignore_errors = True)
        raise

    if external_blobs_to_check:
        still_referenced = _collect_other_hub_inodes(src_repo_real)
        for ext_path, ext_inode in external_blobs_to_check:
            if ext_inode not in still_referenced:
                try:
                    ext_path.unlink(missing_ok = True)
                except OSError:
                    pass

    shutil.rmtree(src_repo)
    symlink_created = False
    if leave_symlink:
        os.symlink(dst_repo.resolve(), src_repo, target_is_directory = True)
        symlink_created = True
    return dst_repo, symlink_created


def _move_file_to_dest(src_file: Path, dst_file: Path) -> None:
    try:
        if os.stat(src_file.parent).st_dev == os.stat(dst_file.parent).st_dev:
            os.replace(src_file, dst_file)
            return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    staging = dst_file.parent / f".unsloth-move-{src_file.name}-{secrets.token_hex(6)}"
    try:
        shutil.copy2(src_file, staging)
        os.replace(staging, dst_file)
    except BaseException:
        staging.unlink(missing_ok = True)
        raise
    src_file.unlink()


def _move_local_artifact_blocking(
    src_target: Path, dst_parent: Path, protected: set[str], leave_symlink: bool
) -> tuple[Path, bool]:
    if not src_target.exists() and not src_target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(src_target, dst_parent, protected)

    if src_target.is_dir():
        dst_dir = dst_parent / src_target.name
        if dst_dir.exists() or dst_dir.is_symlink():
            raise HTTPException(
                status_code = 409,
                detail = f"A model folder named '{src_target.name}' already exists in the destination",
            )
        moved_via_replace = False
        try:
            if os.stat(src_target).st_dev == os.stat(dst_parent).st_dev:
                os.replace(src_target, dst_dir)
                moved_via_replace = True
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
        if not moved_via_replace:
            staging = dst_parent / f".unsloth-move-{src_target.name}-{secrets.token_hex(6)}"
            try:
                shutil.copytree(src_target, staging, symlinks = True)
                os.replace(staging, dst_dir)
            except BaseException:
                shutil.rmtree(staging, ignore_errors = True)
                raise
            shutil.rmtree(src_target)

        symlink_created = False
        if leave_symlink:
            os.symlink(dst_dir.resolve(), src_target, target_is_directory = True)
            symlink_created = True
        else:
            _prune_empty_parents(src_target.parent, protected)
        return dst_dir, symlink_created

    if src_target.is_file():
        shards, _complete = colocated_split_shards(src_target)
        sources = shards or [src_target]
        pairs = [(shard, dst_parent / shard.name) for shard in sources]
        for _src, dst_file in pairs:
            if dst_file.exists() or dst_file.is_symlink():
                raise HTTPException(
                    status_code = 409,
                    detail = f"A file named '{dst_file.name}' already exists in the destination",
                )
        moved_pairs: list[tuple[Path, Path]] = []
        try:
            for src_file, dst_file in pairs:
                _move_file_to_dest(src_file, dst_file)
                moved_pairs.append((src_file, dst_file))
        except BaseException:
            for orig_file, new_file in reversed(moved_pairs):
                if new_file.exists() and not orig_file.exists():
                    try:
                        _move_file_to_dest(new_file, orig_file)
                    except OSError:
                        pass
            raise

        symlink_created = False
        if leave_symlink:
            for orig_file, new_file in pairs:
                os.symlink(new_file.resolve(), orig_file)
            symlink_created = True
        else:
            _prune_empty_parents(src_target.parent, protected)
        return dst_parent / src_target.name, symlink_created

    raise HTTPException(status_code = 404, detail = "Model not found on device")


async def move_local_model_response(
    path: str,
    destination_dir: str,
    row_id: Optional[str] = None,
    leave_symlink: bool = False,
) -> MoveLocalModelResponse:
    account_access.require_installation_owner()
    row, source_target = await _listed_row_for_move(path, row_id)

    try:
        custom_folders = await asyncio.to_thread(local_inventory.list_scan_folders)
    except Exception as e:  # noqa: BLE001 -- fail closed on unreadable scan folders
        logger.warning("Could not read scan folders for model move: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = "Could not read the scanned folders; try again")

    dst_parent = await asyncio.to_thread(_validate_destination_dir, destination_dir, custom_folders)
    protected = await asyncio.to_thread(local_model_actions._protected_roots, custom_folders)

    spellings_list = [
        row.path,
        os.path.realpath(row.path),
        str(source_target),
        os.path.realpath(str(source_target)),
    ]
    if row.model_id:
        spellings_list.append(row.model_id)
    spellings = tuple(dict.fromkeys(spellings_list))

    try:
        blocks = await asyncio.to_thread(_check_load_guards, spellings)
    except Exception as e:
        logger.warning("Load-state verification failed for model move: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = deletion._LOAD_STATE_UNVERIFIABLE_DETAIL)
    if blocks:
        raise HTTPException(status_code = 409, detail = blocks)

    reserved_repo_key: Optional[str] = None
    if row.source == "hf_cache" and row.model_id:
        reserved_repo_key = await asyncio.to_thread(
            resolve_cached_repo_id_case, row.model_id, repo_type = "model"
        )
        if not downloads.registry.begin_delete(reserved_repo_key, None):
            raise HTTPException(
                status_code = 409,
                detail = "Cancel active downloads for this model before moving",
            )

    try:
        # Re-check after download reservation closes the race against a concurrently starting load.
        try:
            blocks = await asyncio.to_thread(_check_load_guards, spellings)
        except Exception as e:
            logger.warning("Load-state recheck failed for model move: %s", scrub_paths(e))
            raise HTTPException(status_code = 503, detail = deletion._LOAD_STATE_UNVERIFIABLE_DETAIL)
        if blocks:
            raise HTTPException(status_code = 409, detail = blocks)

        if row.source == "hf_cache":
            dst_path, symlink_created = await asyncio.to_thread(
                _move_hf_repo_blocking,
                source_target,
                dst_parent,
                protected,
                leave_symlink,
            )
        else:
            dst_path, symlink_created = await asyncio.to_thread(
                _move_local_artifact_blocking,
                source_target,
                dst_parent,
                protected,
                leave_symlink,
            )
    except HTTPException:
        raise
    except OSError as e:
        logger.error("Failed to move %s: %s", scrub_paths(str(source_target)), scrub_paths(e))
        raise HTTPException(status_code = 500, detail = "Failed to move the model files")
    finally:
        if reserved_repo_key is not None:
            downloads.registry.end_delete(reserved_repo_key, None)
        cache_inventory.invalidate_hf_cache_scans()
        try:
            from core.inference.local_model_resolver import invalidate_index
            invalidate_index()
        except Exception:  # noqa: BLE001 -- best-effort resolver invalidation
            pass
        try:
            from core.inference.media_model_index import invalidate_index as invalidate_media_index
            invalidate_media_index()
        except Exception:  # noqa: BLE001 -- best-effort media index invalidation
            pass

    return MoveLocalModelResponse(
        status = "moved",
        source_path = str(source_target),
        destination_path = str(dst_path),
        symlink_created = symlink_created,
    )
