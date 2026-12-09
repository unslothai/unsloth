# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reveal and delete for non-HF-cache local models; only inventory-listed paths accepted, so callers
cannot probe or remove arbitrary files."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

from fastapi import HTTPException
from loggers import get_logger

from hub.schemas.inventory import LocalModelInfo
from hub.services.models import account_access, deletion, local_inventory, ollama
from hub.services.models import common as model_common
from hub.utils.host_paths import scrub_paths

logger = get_logger(__name__)

LOCAL_SOURCES = model_common.LOCAL_DELETE_SOURCES


def _identity(raw: str | os.PathLike) -> str:
    return os.path.normcase(os.path.realpath(os.path.expanduser(str(raw))))


async def _listed_row(
    path: str,
    sources: frozenset[str],
    row_id: str | None = None,
) -> LocalModelInfo:
    if not path or not path.strip():
        raise HTTPException(status_code = 400, detail = "path is required")
    wanted = _identity(path)
    listing = await local_inventory.list_local_models_response()
    matches = [
        row
        for row in listing.models
        if row.source in sources
        and row.path
        and _identity(row.path) == wanted
        # Ollama tags aliasing one blob share a path; the row id tells them apart.
        and (row_id is None or row_id in (row.id, row.load_id))
    ]
    # Only distinct Ollama tags over one blob differ; mixed-format rows of one dir act alike.
    targets = {(row.load_id or row.id) if row.source == "ollama" else None for row in matches}
    if len(targets) > 1:
        raise HTTPException(status_code = 400, detail = "Several models share this path; pass its id")
    if not matches:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    return matches[0]


def _hf_cache_roots() -> set[str]:
    sources = local_inventory._local_inventory_sources()
    roots = (sources.hf_cache_dir, sources.legacy_hf, sources.hf_default, *sources.known_hf_caches)
    return {_identity(root) for root in roots if str(root)}


def _protected_roots(custom_folders: list[dict]) -> set[str]:
    sources = local_inventory._local_inventory_sources()
    roots: list[Path | str] = [
        Path("./models"),
        *sources.lm_dirs,
        *sources.ollama_dirs,
        *sources.hermes_dirs,
        *sources.omlx_dirs,
        *(str(folder.get("path") or "") for folder in custom_folders),
    ]
    return {_identity(root) for root in roots if str(root)} | _hf_cache_roots()


def _is_under_exports_root(target: Path, resolved: str) -> bool:
    from utils.paths.storage_roots import resolve_export_dir, within_account

    if not within_account(target):
        return False
    root = _identity(resolve_export_dir())
    return resolved.startswith(root.rstrip(os.sep) + os.sep)


def _delete_blocking(target: Path, protected: set[str]) -> None:
    is_link = target.is_symlink()
    # A symlink alias is judged by where it sits, not where it points: only the alias is removed.
    resolved = (
        os.path.join(_identity(target.parent), os.path.normcase(target.name))
        if is_link
        else _identity(target)
    )
    # HF cache files go through delete-cached, which coordinates downloads and shared blobs.
    for root in _hf_cache_roots():
        if resolved.startswith(root.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is in the Hugging Face cache; delete it from there",
            )
    # A scan root (or its ancestor) as a row would take the whole scanned folder.
    for root in protected:
        if resolved == root or root.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is a scanned folder itself; remove the folder instead",
            )
    if target.is_dir() and not is_link:
        if _is_under_exports_root(target, resolved):
            from utils.models.model_config import _classify_export_dir, _has_nested_export
            export_type, _, _ = _classify_export_dir(target)
            if _has_nested_export(target, parent_export_type = export_type):
                raise HTTPException(
                    status_code = 409,
                    detail = (
                        "This export folder contains another exported model; "
                        "delete the nested export first"
                    ),
                )
        shutil.rmtree(target)
    elif is_link or target.exists():
        from utils.models.model_config import colocated_split_shards

        # A split GGUF row names its first shard; unlink() leaves a symlinked shard's target.
        shards, _ = colocated_split_shards(target)
        for shard in shards or [target]:
            shard.unlink(missing_ok = True)
    else:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    # LM Studio nests publisher/repo/: drop folders the delete left empty, up to the scan root.
    parent = Path(os.path.realpath(target.parent))
    while _identity(parent) not in protected and parent != parent.parent:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _ollama_ref(row: LocalModelInfo) -> str:
    for candidate in (row.load_id, row.id, row.path):
        if candidate and ollama.is_ollama_manifest_ref(candidate):
            return candidate
    ref = ollama.ollama_manifest_ref_for_path(row.path) or ollama.ollama_mlx_ref_for_path(row.id)
    if not ref:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    return ref


def _load_state_blocks_delete(paths: tuple[str, ...]) -> str | None:
    for path in paths:
        if deletion._llama_cpp_blocks_delete(path, None) or (
            deletion._inference_backend_blocks_delete(path)
        ):
            return "Unload the model before deleting"
        detail = deletion._diffusion_blocks_delete(path) or deletion._video_blocks_delete(path)
        if detail:
            return detail
        if _dictation_holds(path):
            return "Unload the audio model before deleting"
        if _primary_loading(path):
            return "A model load is using this model; wait for it to finish"
    return None


def _primary_loading(path: str) -> bool:
    # deletion._inference_backend_blocks_delete reads loading_models on kept slots only.
    try:
        from core.inference.orchestrator import peek_inference_backend
        primary = peek_inference_backend()
    except Exception as e:  # noqa: BLE001 -- unavailable is not "in use", as in deletion.py
        logger.debug("Inference backend unavailable during a local delete guard: %s", e)
        return False
    loading = getattr(primary, "loading_models", ()) if primary is not None else ()
    return any(deletion._loaded_id_matches_repo(str(m), path) for m in loading or ())


def _dictation_holds(path: str) -> bool:
    try:
        from core.inference.stt_audiocpp_sidecar import get_audio_cpp_stt_sidecar
        sidecar = get_audio_cpp_stt_sidecar()
    except Exception as e:  # noqa: BLE001 -- unavailable is not "in use", as in deletion.py
        logger.debug("Dictation sidecar unavailable during a local delete guard: %s", e)
        return False
    return any(
        isinstance(name, str) and deletion._loaded_id_matches_repo(name, path)
        for name in (sidecar.loaded_model, sidecar.loading_model)
    )


async def reveal_local_model_response(path: str, row_id: str | None = None) -> dict:
    account_access.require_installation_owner()
    from utils.paths.path_utils import reveal_in_file_manager

    row = await _listed_row(path, LOCAL_SOURCES, row_id)
    target = Path(row.path)
    try:
        await asyncio.to_thread(reveal_in_file_manager, target)
    except FileNotFoundError:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    except Exception as e:
        logger.error("Failed to reveal %s: %s", scrub_paths(str(target)), scrub_paths(e))
        raise HTTPException(status_code = 500, detail = "Failed to open file manager")
    return {"status": "ok"}


async def delete_local_model_response(path: str, row_id: str | None = None) -> dict:
    account_access.require_installation_owner()
    row = await _listed_row(path, LOCAL_SOURCES, row_id)
    target = Path(row.path)
    ollama_ref = await asyncio.to_thread(_ollama_ref, row) if row.source == "ollama" else None
    # A load may name the listed or resolved path, or Ollama's manifest ref or link dirs.
    spellings = [row.path, os.path.realpath(row.path)]
    if ollama_ref:
        spellings.append(ollama_ref)
        spellings.extend(str(d) for d in ollama.ollama_model_ref_link_dirs(ollama_ref))
        if ollama.is_ollama_mlx_ref(ollama_ref):
            # A loaded MLX tag is recorded by its checkpoint path.
            spellings.append(row.id)
    spellings = tuple(dict.fromkeys(spellings))
    try:
        blocks = await asyncio.to_thread(_load_state_blocks_delete, spellings)
    except Exception as e:
        logger.warning("Load-state verification failed for a local delete: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = deletion._LOAD_STATE_UNVERIFIABLE_DETAIL)
    if blocks:
        raise HTTPException(status_code = 400, detail = blocks)

    # Not _load_custom_folders: it reads a failure as "no folders", unprotecting every scan root.
    try:
        custom_folders = await asyncio.to_thread(local_inventory.list_scan_folders)
    except Exception as e:  # noqa: BLE001 -- fail closed on any read error
        logger.warning("Could not read scan folders for a local delete: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = "Could not read the scanned folders; try again")
    protected = await asyncio.to_thread(_protected_roots, custom_folders)
    try:
        if ollama_ref:
            await asyncio.to_thread(ollama.delete_ollama_model_ref, ollama_ref)
        else:
            await asyncio.to_thread(_delete_blocking, target, protected)
    except HTTPException:
        raise
    except ollama.OllamaModelBusy as e:
        raise HTTPException(status_code = 400, detail = str(e))
    except ValueError:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    except OSError as e:
        logger.error("Failed to delete %s: %s", scrub_paths(str(target)), scrub_paths(e))
        raise HTTPException(status_code = 500, detail = "Failed to delete the model files")
    finally:
        from core.inference.local_model_resolver import invalidate_index
        from hub.services.models import cache_inventory

        cache_inventory.invalidate_hf_cache_scans()
        invalidate_index()
    return {"status": "deleted"}
