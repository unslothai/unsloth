# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Coordinate inventory lookup, ownership and load gates for a model move."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import threading
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from hub.schemas.inventory import LocalModelInfo, MoveLocalModelResponse
from hub.services.models import (
    account_access,
    cache_inventory,
    deletion,
    downloads,
    local_inventory,
    local_model_actions,
    move_cache,
    move_plan,
)
from hub.services.models.move_storage import _identity
from hub.services.models.move_transaction import MoveTransaction
from hub.storage import scan_folders
from hub.utils.host_paths import scrub_paths
from hub.utils.paths import normalize_path, resolve_cached_repo_id_case
from loggers import get_logger

logger = get_logger(__name__)

MOVABLE_LOCAL_SOURCES = frozenset({"hf_cache", "custom", "models_dir", "lmstudio"})

_move_paths_lock = threading.Lock()
_active_move_paths: set[str] = set()


def _reserved_path_key(path: Path) -> str:
    return os.path.normcase(os.path.join(os.path.realpath(path.parent), path.name))


@contextlib.contextmanager
def _reserve_move_paths(paths: Iterable[Path]):
    keys = {_reserved_path_key(path) for path in paths}
    with _move_paths_lock:
        if any(
            a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)
            for a in keys
            for b in _active_move_paths
        ):
            raise HTTPException(
                status_code = 409,
                detail = "A move is already in progress for this model or destination",
            )
        _active_move_paths.update(keys)
    try:
        yield
    finally:
        with _move_paths_lock:
            _active_move_paths.difference_update(keys)


@contextlib.asynccontextmanager
async def _poll_thread_lock(lock: threading.Lock):
    acquired = False
    try:
        while not lock.acquire(blocking = False):
            await asyncio.sleep(0.02)
        acquired = True
        yield
    finally:
        if acquired:
            lock.release()


@contextlib.asynccontextmanager
async def _hold_model_load_gates():
    """Hold chat/LLM, image/video, and STT load gates across the final check and commit.

    Strict lock order matches chat_media_swap and inference routes:
      1. llama_keepwarm.model_load_gate() (_load_lock)
      2. account_access.media_load_lock
      3. stt_registry._load_lock
    """
    from core.inference import stt_registry
    from core.inference.llama_keepwarm import model_load_gate

    async with (
        model_load_gate(),
        _poll_thread_lock(account_access.media_load_lock),
        _poll_thread_lock(stt_registry._load_lock),
    ):
        yield


def _hf_repo_dir_for_path(path: Path) -> Optional[Path]:
    for candidate in (path, *path.parents):
        if candidate.name.startswith("models--"):
            return candidate
    return None


async def _listed_row_and_paths_for_move(
    path: str, row_id: Optional[str] = None
) -> tuple[LocalModelInfo, Path, tuple[Path, ...]]:
    if not path or not path.strip():
        raise HTTPException(status_code = 400, detail = "path is required")
    wanted = _identity(path)
    requested_repo = _hf_repo_dir_for_path(Path(os.path.expanduser(normalize_path(path.strip()))))
    wanted_repo = _identity(requested_repo) if requested_repo is not None else None

    listing = await local_inventory.list_local_models_response()
    candidate_paths = tuple(
        Path(os.path.expanduser(normalize_path(item.path.strip())))
        for item in listing.models
        if item.path and item.path.strip()
    )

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
    # Management-only cache rows are intentionally absent from the local model list.
    if not matches and requested_repo is not None and wanted_repo == wanted:
        for list_cached in (
            cache_inventory.list_cached_models_response,
            cache_inventory.list_cached_gguf_response,
        ):
            for cached in (await list_cached())["cached"]:
                cache_path = cached.get("cache_path")
                repo_id = cached.get("repo_id")
                if not cache_path or not repo_id or _identity(cache_path) != wanted:
                    continue
                if row_id is not None and row_id not in (repo_id, cached.get("load_id")):
                    continue
                return (
                    LocalModelInfo(
                        id = repo_id,
                        model_id = repo_id,
                        load_id = cached.get("load_id") or repo_id,
                        display_name = repo_id,
                        path = cache_path,
                        source = "hf_cache",
                    ),
                    Path(cache_path),
                    candidate_paths,
                )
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
        return chosen, repo_dir, candidate_paths
    return chosen, Path(chosen.path), candidate_paths


async def _listed_row_for_move(
    path: str, row_id: Optional[str] = None
) -> tuple[LocalModelInfo, Path]:
    chosen, target, _ = await _listed_row_and_paths_for_move(path, row_id)
    return chosen, target


def _hf_cache_destination_roots() -> list[Path]:
    sources = local_inventory._local_inventory_sources()
    roots: list[Path] = []
    for hf_root in (sources.hf_cache_dir, *sources.known_hf_caches):
        if hf_root is not None and str(hf_root):
            roots.append(Path(hf_root).expanduser())
    return roots


def _allowed_destination_roots(
    custom_folders: list[dict], *, allow_hf_cache: bool = True
) -> list[Path]:
    roots: list[Path] = []
    for folder in custom_folders:
        raw = str(folder.get("path") or "").strip()
        if raw:
            roots.append(Path(normalize_path(raw)).expanduser())
    if allow_hf_cache:
        roots.extend(_hf_cache_destination_roots())
    return roots


def _validate_destination_dir(
    destination_dir: str,
    custom_folders: list[dict],
    *,
    allow_hf_cache: bool = True,
) -> Path:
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
    allowed_ids = {
        _identity(root)
        for root in _allowed_destination_roots(custom_folders, allow_hf_cache = allow_hf_cache)
    }
    dst = Path(normalized)
    dst_id = _identity(dst)
    if dst_id not in allowed_ids:
        if not allow_hf_cache:
            hf_ids = {_identity(root) for root in _hf_cache_destination_roots()}
            if dst_id in hf_ids:
                raise HTTPException(
                    status_code = 400,
                    detail = "Only Hugging Face cache models can be moved into the Hugging Face cache folder; choose a custom model folder instead",
                )
            raise HTTPException(
                status_code = 400,
                detail = "Destination must be a registered custom folder",
            )
        raise HTTPException(
            status_code = 400,
            detail = "Destination must be a registered custom folder or Hugging Face cache folder",
        )
    if not dst.exists() or not dst.is_dir():
        raise HTTPException(
            status_code = 400, detail = "Destination folder does not exist or is not a directory"
        )
    if local_inventory._is_model_directory_for_scan(
        dst, entry_limit = local_inventory._MAX_CUSTOM_FOLDER_ENTRIES
    ):
        raise HTTPException(
            status_code = 400, detail = "Choose a destination folder that is not itself a model."
        )
    if not os.access(dst, os.W_OK):
        raise HTTPException(status_code = 400, detail = "Destination folder is not writable")
    return dst


def _stt_repo_for_model(engine: str, model: str) -> Optional[str]:
    if engine == "mtmd":
        from core.inference.stt_mtmd_sidecar import MTMD_STT_MODELS
        spec = MTMD_STT_MODELS.get(model)
        return spec.repo if spec else None
    if engine == "gguf":
        from core.inference.stt_ggml_sidecar import GGML_STT_REPOS
        return GGML_STT_REPOS.get(model)
    if engine == "transformers":
        from core.inference.stt_sidecar import resolve_model_repo
        return resolve_model_repo(model)
    return None


def _stt_blocks_move(path: str) -> bool:
    try:
        from core.inference import stt_registry
    except Exception:  # noqa: BLE001 -- unavailable STT registry is not resident
        return False
    for engine in stt_registry.STT_ENGINES:
        try:
            sidecar = stt_registry.sidecar_for(engine)
            models = [
                getattr(sidecar, "loaded_model", None),
                getattr(sidecar, "loading_model", None),
            ]
        except Exception:  # noqa: BLE001 -- one unavailable engine must not hide others
            continue
        for model in models:
            if not model:
                continue
            model_str = str(model)
            if deletion._loaded_id_matches_repo(model_str, path):
                return True
            try:
                repo = _stt_repo_for_model(engine, model_str)
            except Exception:  # noqa: BLE001 -- keep checking remaining engines
                repo = None
            if repo and deletion._loaded_id_matches_repo(repo, path):
                return True
    return False


def _check_load_guards(spellings: tuple[str, ...]) -> Optional[str]:
    blocked = local_model_actions._load_state_blocks_delete(spellings)
    if blocked:
        return blocked.replace("deleting", "moving")
    for path in spellings:
        if deletion._audio_cpp_blocks_delete(path) or _stt_blocks_move(path):
            return "Unload the audio model before moving"
    return None


async def _recheck_load_guards(spellings: tuple[str, ...], *, context: str) -> None:
    try:
        blocks = await asyncio.to_thread(_check_load_guards, spellings)
    except Exception as e:
        logger.warning("Load-state %s failed for model move: %s", context, scrub_paths(e))
        raise HTTPException(status_code = 503, detail = deletion._LOAD_STATE_UNVERIFIABLE_DETAIL)
    if blocks:
        raise HTTPException(status_code = 409, detail = blocks)


def _invalidate_model_indexes() -> None:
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


async def _move_io(operation, *args, **kwargs):
    # Cancelling to_thread does not stop the worker. Keep reservations and load
    # gates until it finishes, even if the request is cancelled repeatedly.
    worker = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()
        raise


@contextlib.asynccontextmanager
async def _reserve_repository(repo_id: str | None):
    if not repo_id:
        yield
        return
    key = await asyncio.to_thread(resolve_cached_repo_id_case, repo_id, repo_type = "model")
    owner = object()
    claimed, _ = downloads.registry.claim_repository_owner(key, owner)
    if not claimed:
        raise HTTPException(
            status_code = 409, detail = "Wait for active operations on this repository to finish."
        )
    try:
        yield
    finally:
        downloads.registry.release_repository_owner(key, owner)


async def _execute(plan: move_plan.MovePlan, protected, leave_symlink, spellings):
    while True:
        transaction = MoveTransaction(plan, protected, leave_symlink)
        try:
            await _move_io(transaction.stage)
            async with _hold_model_load_gates():
                await _recheck_load_guards(spellings, context = "recheck")
                try:
                    await _move_io(transaction.commit)
                finally:
                    _invalidate_model_indexes()
            return
        except OSError as exc:
            if exc.errno != errno.EXDEV or not plan.same_device or transaction.committed:
                raise
            plan = replace(plan, same_device = False)
        finally:
            await _move_io(transaction.cleanup)


async def move_local_model_response(
    path: str,
    destination_dir: str,
    row_id: Optional[str] = None,
    leave_symlink: bool = False,
) -> MoveLocalModelResponse:
    account_access.require_installation_owner()
    row, source_target, candidate_paths = await _listed_row_and_paths_for_move(path, row_id)

    try:
        custom_folders = await asyncio.to_thread(local_inventory.list_scan_folders)
    except Exception as e:  # noqa: BLE001 -- fail closed on unreadable scan folders
        logger.warning("Could not read scan folders for model move: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = "Could not read the scanned folders; try again")

    dst_parent = await asyncio.to_thread(
        _validate_destination_dir,
        destination_dir,
        custom_folders,
        allow_hf_cache = row.source == "hf_cache",
    )
    protected = await asyncio.to_thread(local_model_actions._protected_roots, custom_folders)

    scan_folders = tuple(
        Path(normalize_path(str(folder.get("path")).strip())).expanduser()
        for folder in custom_folders
        if str(folder.get("path") or "").strip()
    )
    repo_id = None
    if row.source == "hf_cache":
        repo_id = row.model_id or source_target.name.removeprefix("models--").replace("--", "/")
    source_real = str(source_target)
    try:
        async with _reserve_repository(repo_id):
            if repo_id:
                await asyncio.to_thread(move_cache._check_download_state, source_target, repo_id)
            plan = await asyncio.to_thread(
                move_plan.resolve_move,
                row,
                source_target,
                dst_parent,
                protected,
                leave_symlink,
                scan_folders,
                candidate_paths,
            )
            with _reserve_move_paths(plan.reserved_paths):
                paths = (row.path, str(source_target), *(str(path) for path in plan.reserved_paths))
                spellings = tuple(
                    dict.fromkeys(
                        name
                        for name in (
                            *paths,
                            *map(os.path.realpath, paths),
                            row.load_id,
                            repo_id,
                            row.model_id,
                        )
                        if name
                    )
                )
                source_real = await asyncio.to_thread(os.path.realpath, source_target)
                await _recheck_load_guards(spellings, context = "verification")
                await _execute(plan, protected, leave_symlink, spellings)
    except OSError as exc:
        logger.error("Model move failed: %s", scrub_paths(exc))
        raise HTTPException(status_code = 500, detail = "Failed to move the model files") from exc

    if row.source != "hf_cache":
        try:
            from utils.openai_auto_switch_settings import rekey_local_model_overrides
            await asyncio.to_thread(
                rekey_local_model_overrides,
                str(source_target),
                str(plan.primary_destination),
                extra_sources = (source_real, row.path),
                keep_source = leave_symlink,
            )
        except Exception as exc:  # noqa: BLE001 -- do not fail a committed move on override migration
            logger.warning(
                "Could not rekey server-side launch overrides after moving model: %s",
                scrub_paths(exc),
            )

    return MoveLocalModelResponse(
        status = "moved",
        source_path = str(source_target),
        destination_path = str(plan.primary_destination),
        symlink_created = leave_symlink,
    )
