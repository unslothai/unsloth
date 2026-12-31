# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Only inventory-listed paths are accepted, so callers cannot probe or remove arbitrary files."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import HTTPException
from loggers import get_logger

from hub.schemas.inventory import LocalDeletePlanResponse, LocalModelInfo
from hub.services.models import account_access, deletion, local_inventory, ollama
from hub.services.models import common as model_common
from hub.services.models import local_model_files
from hub.utils.host_paths import scrub_paths

logger = get_logger(__name__)

LOCAL_SOURCES = model_common.LOCAL_DELETE_SOURCES
_FOREIGN_SECONDS = 0.5


def _identity(raw: str | os.PathLike) -> str:
    return os.path.normcase(os.path.realpath(os.path.expanduser(str(raw))))


def _row_allowed(
    row: LocalModelInfo, sources: frozenset[str], allow_inactive_hf_cache: bool
) -> bool:
    if row.source in sources:
        return True
    return allow_inactive_hf_cache and row.source == "hf_cache" and row.active_cache is False


def _row_id_matches(row: LocalModelInfo, row_id: str | None) -> bool:
    if row_id is None:
        return True
    if row_id in (row.id, row.load_id, row.inventory_id):
        return True
    if row.source == "ollama":
        return False
    try:
        if not Path(row_id).expanduser().is_absolute():
            return False
        wanted = _identity(row_id)
        return any(
            candidate and _identity(candidate) == wanted for candidate in (row.id, row.load_id)
        )
    except (OSError, RuntimeError, ValueError):
        return False


async def _listed_rows(
    path: str,
    sources: frozenset[str],
    row_id: str | None = None,
    *,
    allow_inactive_hf_cache: bool = False,
) -> tuple[list[LocalModelInfo], list[LocalModelInfo]]:
    """The rows asked for, then every other row of the listing."""
    if not path or not path.strip():
        raise HTTPException(status_code = 400, detail = "path is required")
    wanted = _identity(path)
    listing = await local_inventory.list_local_models_response()
    matches = [
        row
        for row in listing.models
        if _row_allowed(row, sources, allow_inactive_hf_cache)
        and row.path
        and _identity(row.path) == wanted
        # Ollama tags over one blob share a path; the formats of one folder share path and id, not inventory_id.
        and _row_id_matches(row, row_id)
    ]
    targets = {(row.load_id or row.id) if row.source == "ollama" else None for row in matches}
    if len(targets) > 1:
        raise HTTPException(status_code = 400, detail = "Several models share this path; pass its id")
    if not matches:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    asked = {id(row) for row in matches}
    return matches, [row for row in listing.models if id(row) not in asked]


async def _listed_row(
    path: str,
    sources: frozenset[str],
    row_id: str | None = None,
    *,
    allow_inactive_hf_cache: bool = False,
) -> LocalModelInfo:
    return (
        await _listed_rows(path, sources, row_id, allow_inactive_hf_cache = allow_inactive_hf_cache)
    )[0][0]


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
    protected = {_identity(root) for root in roots if str(root)} | _hf_cache_roots()
    from hub.utils.comfy_models import comfy_role_dirs

    # Emptied, these folders stay: without them the parent is no longer recognised as a model folder.
    for root in (Path("./models"), *(str(folder.get("path") or "") for folder in custom_folders)):
        if str(root):
            protected |= comfy_role_dirs(Path(os.path.expanduser(str(root))))
    return protected


def _checked_plan(
    rows: list[LocalModelInfo], others: list[LocalModelInfo], protected: set[str]
) -> local_model_files.DeletePlan:
    target = Path(rows[0].path)
    is_link = target.is_symlink()
    # A symlink is judged by where it sits: only the alias is removed.
    resolved = (
        os.path.join(_identity(target.parent), os.path.normcase(target.name))
        if is_link
        else _identity(target)
    )
    # HF cache deletes must go through delete-cached (downloads, shared blobs).
    for root in _hf_cache_roots():
        if resolved.startswith(root.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is in the Hugging Face cache; delete it from there",
            )
    # A scan root or its ancestor as a row would take the whole folder.
    for root in protected:
        if resolved == root or root.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is a scanned folder itself; remove the folder instead",
            )
    if not is_link and not target.exists():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    here = _identity(target)
    return local_model_files.plan_delete(
        target,
        {row.model_format for row in rows},
        other_formats = {
            row.model_format for row in others if row.path and _identity(row.path) == here
        },
        listed = [Path(row.path) for row in others if row.path],
    )


def _delete_blocking(target: Path, plan: local_model_files.DeletePlan, protected: set[str]) -> None:
    if plan.refusal:
        raise HTTPException(status_code = 409, detail = plan.refusal)
    local_model_files.carry_out(plan)
    if os.path.lexists(target):
        return
    parent = Path(os.path.realpath(target.parent))
    while _identity(parent) not in protected and parent != parent.parent:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _remove_mlx_copies(target: Path) -> None:
    try:
        from core.inference import mlx_diffusion_copies as mlx

        root = mlx.copies_root()
        copies = mlx.list_copies(root, [str(target)])
        if target.suffix.lower() == ".gguf":
            key = mlx.file_key(target.name)
            copies += [
                copy
                for copy in mlx.list_copies(root, [str(target.parent)])
                if mlx.file_key_of(copy) == key
            ]
        for copy in copies:
            mlx.remove_copy(copy)
    except Exception as exc:  # noqa: BLE001 -- the model itself is gone already
        logger.warning("Could not remove the converted copies of a model: %s", scrub_paths(exc))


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

    row = await _listed_row(path, LOCAL_SOURCES, row_id, allow_inactive_hf_cache = True)
    target = Path(row.path)
    try:
        await asyncio.to_thread(reveal_in_file_manager, target)
    except FileNotFoundError:
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    except Exception as e:
        logger.error("Failed to reveal %s: %s", scrub_paths(str(target)), scrub_paths(e))
        raise HTTPException(status_code = 500, detail = "Failed to open file manager")
    return {"status": "ok"}


async def _protected_roots_or_503() -> set[str]:
    # _load_custom_folders reads failure as "no folders", which would unprotect scan roots.
    try:
        custom_folders = await asyncio.to_thread(local_inventory.list_scan_folders)
    except Exception as e:  # noqa: BLE001 -- fail closed on any read error
        logger.warning("Could not read scan folders for a local delete: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = "Could not read the scanned folders; try again")
    return await asyncio.to_thread(_protected_roots, custom_folders)


async def local_delete_plan_response(
    path: str, row_id: str | None = None
) -> LocalDeletePlanResponse:
    """For the question before the delete below."""
    account_access.require_installation_owner()
    rows, others = await _listed_rows(path, LOCAL_SOURCES, row_id)
    if rows[0].source == "ollama":
        # Ollama's manifests decide which layers go; its tags own no folder.
        return LocalDeletePlanResponse()
    protected = await _protected_roots_or_503()
    try:
        plan = await asyncio.to_thread(_checked_plan, rows, others, protected)
    except HTTPException as e:
        return LocalDeletePlanResponse(refusal = str(e.detail))
    except OSError as e:
        logger.warning("Could not read a model before a delete: %s", scrub_paths(e))
        return LocalDeletePlanResponse(refusal = "Studio could not read this folder; try again")
    return LocalDeletePlanResponse(
        file_count = len(plan.files),
        size_bytes = plan.size_bytes,
        kept = plan.kept[:3],
        kept_count = len(plan.kept),
        refusal = plan.refusal,
    )


def _foreign_in_trained(path: str) -> dict:
    from utils.paths.storage_roots import exports_root, outputs_root

    folder = Path(os.path.realpath(path))
    roots = {Path(os.path.realpath(root)) for root in (outputs_root(), exports_root())}
    # Of a link only the link goes.
    if os.path.islink(path) or roots.isdisjoint(folder.parents):
        return {}
    return local_model_files.foreign_files(folder)


async def trained_delete_plan_response(path: str) -> LocalDeletePlanResponse:
    """Roots are the asking account's. A failed or slow read leaves the question as it is."""
    try:
        reading = asyncio.to_thread(_foreign_in_trained, path)
        found = await asyncio.wait_for(reading, _FOREIGN_SECONDS)
    except (OSError, RuntimeError, ValueError, asyncio.TimeoutError):
        found = {}
    return LocalDeletePlanResponse(foreign = list(found.items())[:3], foreign_count = len(found))


async def delete_local_model_response(path: str, row_id: str | None = None) -> dict:
    account_access.require_installation_owner()
    rows, others = await _listed_rows(path, LOCAL_SOURCES, row_id)
    row = rows[0]
    target = Path(row.path)
    ollama_ref = await asyncio.to_thread(_ollama_ref, row) if row.source == "ollama" else None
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

    protected = await _protected_roots_or_503()
    plan = None
    try:
        if ollama_ref:
            await asyncio.to_thread(ollama.delete_ollama_model_ref, ollama_ref)
        else:
            plan = await asyncio.to_thread(_checked_plan, rows, others, protected)
            await asyncio.to_thread(_delete_blocking, target, plan, protected)
            await asyncio.to_thread(_remove_mlx_copies, target)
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
    if plan is None:
        return {"status": "deleted"}
    # Made after the question's plan: a file that arrived in between is in here.
    return {
        "status": "deleted",
        "file_count": len(plan.files),
        "kept": plan.kept[:3],
        "kept_count": len(plan.kept),
    }
