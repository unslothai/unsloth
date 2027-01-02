# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Endpoints mounted at /api/hub/* for the model inventory."""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query

from auth.authentication import (
    allow_ambient_hf_token,
    authenticated_via_api_key,
    get_current_subject,
)
from hub.dependencies import get_hf_token, get_request_hf_token
from hub.utils.host_paths import (
    redact_host_paths,
    redact_inventory_error_detail,
    redact_inventory_host_paths,
    resolve_host_path_reference,
)
from hub.schemas.downloads import (
    ActiveDownloadsResponse,
    CancelDownloadResponse,
    CancelDownloadRequest,
    DownloadProgressResponse,
    DownloadJobStatus,
    DownloadFolderRequest,
    DownloadModelRequest,
    DownloadStartResponse,
    TransportStatusResponse,
)
from hub.services.models import account_access
from hub.utils.hf_tokens import HfTokenArg
from hub.utils.paths import is_valid_repo_id
from hub.utils.shared_files import shared_repo_bytes
from hub.schemas.inventory import (
    AddScanFolderRequest,
    CachedGgufResponse,
    CachedLoraAdaptersResponse,
    CachedModelsResponse,
    CheckpointUpdateResponse,
    ConfirmedCopy,
    DeleteCachedModelResponse,
    LocalDeletePlanResponse,
    DeleteEngramTableResponse,
    DeleteImpactResponse,
    GgufVariantsResponse,
    HiddenModelsResponse,
    LocalGgufVariantsRequest,
    LocalGgufVariantsResponse,
    LocalGgufVariantsTarget,
    LocalModelListResponse,
    ModelsFolderResponse,
    MoveLocalModelRequest,
    MoveLocalModelResponse,
    OrphanCompanionsResponse,
    RemoveScanFolderResponse,
    ScanFolderInfo,
    ScanFoldersResponse,
)
from hub.services.models import (
    cache_inventory,
    companion_cleanup,
    deletion,
    downloads,
    gguf_variants,
    local_inventory,
    local_model_actions,
    model_mover,
)
from loggers import get_logger
from utils.scan_memo import scan_memo

logger = get_logger(__name__)
router = APIRouter()


@router.get("/local", response_model = LocalModelListResponse)
async def list_local_models(
    models_dir: str = Query(
        default = "./models", description = "Directory to scan for local model folders"
    ),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # Inside the try: errors while evaluating an argument would skip redaction.
    try:
        payload = await local_inventory.list_local_models_response(models_dir)
    except HTTPException as error:
        raise HTTPException(
            status_code = error.status_code,
            detail = redact_inventory_error_detail(error.detail, via_api_key = via_api_key),
            headers = error.headers,
        ) from error
    return redact_inventory_host_paths(payload, via_api_key = via_api_key)


@router.get("/unsloth-models", response_model = LocalModelListResponse)
async def list_unsloth_models(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Models fine-tuned or exported in Unsloth, for the Hub's On Device list."""
    payload = await local_inventory.list_unsloth_models_response()
    return redact_inventory_host_paths(payload, via_api_key = via_api_key)


# Plain def, not async: sync SQLite and filesystem work runs in the thread pool, not the loop.
@router.get("/scan-folders", response_model = ScanFoldersResponse)
def get_scan_folders(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    try:
        payload = local_inventory.get_scan_folders_response()
    except HTTPException as error:
        raise HTTPException(
            status_code = error.status_code,
            detail = redact_inventory_error_detail(error.detail, via_api_key = via_api_key),
            headers = error.headers,
        ) from error
    return redact_inventory_host_paths(payload, via_api_key = via_api_key)


@router.post("/scan-folders", response_model = ScanFolderInfo, status_code = 201)
def add_scan_folder_endpoint(
    body: AddScanFolderRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # Redacted even for a caller-named path: the normalised path leaks host layout. Keep inside the try so argument errors are redacted.
    try:
        payload = local_inventory.add_scan_folder_response(body.path, body.recursive)
    except HTTPException as error:
        raise HTTPException(
            status_code = error.status_code,
            detail = redact_inventory_error_detail(error.detail, via_api_key = via_api_key),
            headers = error.headers,
        ) from error
    return redact_inventory_host_paths(payload, via_api_key = via_api_key)


@router.delete("/scan-folders/{folder_id}", response_model = RemoveScanFolderResponse)
def remove_scan_folder_endpoint(
    folder_id: int, current_subject: str = Depends(get_current_subject)
):
    return local_inventory.remove_scan_folder_response(folder_id)


@router.get("/models-folder", response_model = ModelsFolderResponse)
def get_models_folder(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # Inside the try: this route raises with the cache path in the detail.
    try:
        payload = local_inventory.get_models_folder_response()
    except HTTPException as error:
        raise HTTPException(
            status_code = error.status_code,
            detail = redact_inventory_error_detail(error.detail, via_api_key = via_api_key),
            headers = error.headers,
        ) from error
    return redact_inventory_host_paths(payload, via_api_key = via_api_key)


@router.get("/sdxl-checkpoint", response_model = bool)
def is_sdxl_checkpoint(
    repo_id: str = Query(..., min_length = 1, max_length = 192),
    filename: str = Query(..., pattern = r"(?i)^(?:[^/\\.][^/\\]*/)*[^/\\]+\.safetensors$"),
    revision: Optional[str] = Query(None, pattern = r"^[0-9a-f]{40}$"),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    from core.inference.diffusion_hub_evidence import hub_checkpoint_loads_as_sdxl
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(repo_id)
    except HFValidationError:
        raise HTTPException(status_code = 422, detail = "Invalid repository ID") from None
    # A managed account must never read through the installation's ambient token.
    if account_access.managed_account():
        account_access.require_model_allowed(repo_id)
    hf_token = account_access.account_hf_token(hf_token)
    try:
        return hub_checkpoint_loads_as_sdxl(repo_id, filename, hf_token, revision)
    except Exception:
        raise HTTPException(
            status_code = 502, detail = "Could not read the checkpoint header"
        ) from None


@router.get("/gguf-variants", response_model = GgufVariantsResponse)
async def get_gguf_variants(
    repo_id: str = Query(
        ..., description = "HuggingFace repo ID (e.g. 'unsloth/gemma-3-4b-it-GGUF')"
    ),
    prefer_local_cache: bool = Query(False),
    offline: bool = Query(False),
    local_path: Optional[str] = Query(None),
    include_cache_locations: bool = Query(False),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # API-key callers pass ref: handles; resolve them or the lookup hits the active cache. Redact repo_id: a local listing echoes the input.
    return redact_host_paths(
        await gguf_variants.get_gguf_variants_response(
            resolve_host_path_reference(repo_id) or repo_id,
            prefer_local_cache = prefer_local_cache,
            offline = offline,
            local_path = resolve_host_path_reference(local_path) or local_path,
            include_cache_locations = include_cache_locations,
            hf_token = hf_token,
        ),
        via_api_key = via_api_key,
    )


@router.get("/shared-bytes")
async def get_shared_bytes(
    repo_id: str = Query(..., description = "Hugging Face model to download whole"),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
) -> dict[str, int]:
    """How much of this download another model on this PC already has."""
    if not is_valid_repo_id(repo_id):
        raise HTTPException(status_code = 400, detail = "Invalid repo_id format")
    shared, fetched = await asyncio.to_thread(shared_repo_bytes, repo_id, hf_token)
    return {"shared_bytes": shared, "download_bytes": fetched}


_LOCAL_VARIANTS_CONCURRENCY = 4
# A stalled folder (a dead network mount) must not hold back the listings that are ready.
_LOCAL_VARIANTS_TIMEOUT_S = 5.0


@router.post("/gguf-variants/local", response_model = LocalGgufVariantsResponse)
async def get_local_gguf_variants(
    body: LocalGgufVariantsRequest,
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """``GET /gguf-variants`` with ``offline`` for many models at once, sharing one scan's lookups."""
    slots = asyncio.Semaphore(_LOCAL_VARIANTS_CONCURRENCY)

    async def _one(target: LocalGgufVariantsTarget) -> Optional[GgufVariantsResponse]:
        async with slots:
            try:
                return await get_gguf_variants(
                    repo_id = target.repo_id,
                    prefer_local_cache = True,
                    offline = True,
                    local_path = target.local_path,
                    include_cache_locations = True,
                    hf_token = hf_token,
                    current_subject = current_subject,
                    via_api_key = via_api_key,
                )
            except HTTPException:
                return None
            except Exception as exc:  # noqa: BLE001 -- one bad folder must not fail the batch
                logger.debug("Local GGUF listing failed: %s", exc)
                return None

    # Tasks copy the context, so every listing joins this scope.
    with scan_memo():
        tasks = [asyncio.create_task(_one(target)) for target in body.targets]
        try:
            if tasks:
                await asyncio.wait(tasks, timeout = _LOCAL_VARIANTS_TIMEOUT_S)
            results = [task.result() if task.done() else None for task in tasks]
        finally:
            for task in tasks:
                task.cancel()
    return LocalGgufVariantsResponse(results = results)


@router.get("/checkpoint-update", response_model = CheckpointUpdateResponse)
async def get_checkpoint_update(
    repo_id: str = Query(..., max_length = 256),
    load_path: Optional[str] = Query(None, max_length = 4096),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    return await gguf_variants.checkpoint_update_response(repo_id, hf_token, load_path)


@router.post("/download", response_model = DownloadStartResponse, status_code = 202)
async def download_model(
    body: DownloadModelRequest,
    hf_token: Optional[str] = Depends(get_hf_token),
    allow_ambient_token: bool = Depends(allow_ambient_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.download_model_response(
        body,
        hf_token,
        allow_ambient_token = allow_ambient_token,
    )


@router.post("/download-folder")
async def register_download_folder(
    body: DownloadFolderRequest, current_subject: str = Depends(get_current_subject)
) -> dict:
    if not body.download_dir.strip():
        raise HTTPException(status_code = 400, detail = "Choose a folder.")
    await asyncio.to_thread(downloads._download_cache_paths, body.download_dir)
    return {"status": "added"}


@router.post("/download/cancel", response_model = CancelDownloadResponse, status_code = 202)
async def cancel_download_model(
    body: CancelDownloadRequest, current_subject: str = Depends(get_current_subject)
):
    return await downloads.cancel_download_model_response(body)


@router.get("/download-status", response_model = DownloadJobStatus)
async def get_download_status(
    repo_id: str = Query(..., description = "HuggingFace repo ID"),
    gguf_variant: str = Query("", description = "Quantization variant (empty for safetensors)"),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # `error` is raw worker stderr and can contain host paths.
    return redact_host_paths(
        await downloads.get_download_status_response(repo_id, gguf_variant),
        via_api_key = via_api_key,
    )


@router.get("/active-downloads", response_model = ActiveDownloadsResponse)
async def get_active_downloads(
    repo_id: str = Query("", description = "HuggingFace repo ID"),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.get_active_downloads_response(repo_id)


@router.get("/transport-status", response_model = TransportStatusResponse)
async def get_model_transport_status(
    repo_id: str = Query(..., description = "HuggingFace repo ID"),
    gguf_variant: str = Query("", description = "Quantization variant (empty for safetensors)"),
    update_cache_path: Optional[str] = Query(None, max_length = 4096),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return redact_host_paths(
        await downloads.get_model_transport_status_response(
            repo_id,
            gguf_variant,
            hf_token,
            update_cache_path = update_cache_path,
        ),
        via_api_key = via_api_key,
    )


@router.get(
    "/gguf-download-progress",
    response_model = DownloadProgressResponse,
    response_model_exclude_none = True,
)
async def get_gguf_download_progress(
    repo_id: str = Query(..., description = "HuggingFace repo ID"),
    variant: str = Query("", description = "Quantization variant (e.g. UD-TQ1_0)"),
    expected_bytes: int = Query(0, description = "Expected total download size in bytes"),
    engram_precision: str = Query(
        "", max_length = 32, description = "Standalone Engram table the load fetches, if any"
    ),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return redact_host_paths(
        await downloads.get_gguf_download_progress_response(
            repo_id,
            variant = variant,
            expected_bytes = expected_bytes,
            hf_token = hf_token,
            engram_precision = engram_precision.strip(),
        ),
        via_api_key = via_api_key,
    )


@router.get("/download-progress", response_model = DownloadProgressResponse)
async def get_download_progress(
    repo_id: str = Query(..., description = "HuggingFace repo ID"),
    expected_bytes: int = Query(0, description = "Expected total download size in bytes"),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return redact_host_paths(
        await downloads.get_download_progress_response(
            repo_id,
            expected_bytes = expected_bytes,
            hf_token = hf_token,
        ),
        via_api_key = via_api_key,
    )


@router.get("/cached-gguf", response_model = CachedGgufResponse)
async def list_cached_gguf(
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return redact_host_paths(
        await cache_inventory.list_cached_gguf_response(hf_token), via_api_key = via_api_key
    )


@router.get("/cached-lora-adapters", response_model = CachedLoraAdaptersResponse)
async def list_cached_lora_adapters(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # Owner only, like the --lora flag these paths are for.
    account_access.require_installation_owner()
    return redact_inventory_host_paths(
        await cache_inventory.list_cached_lora_adapters_response(), via_api_key = via_api_key
    )


@router.get("/cached-models", response_model = CachedModelsResponse)
async def list_cached_models(
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return redact_host_paths(
        await cache_inventory.list_cached_models_response(hf_token), via_api_key = via_api_key
    )


@router.get("/hidden-models", response_model = HiddenModelsResponse)
async def list_hidden_models(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    import asyncio

    from routes.models import hidden_model_matchers

    needles, exact_ids, exact_paths = await asyncio.to_thread(hidden_model_matchers)
    return redact_host_paths(
        HiddenModelsResponse(needles = needles, exact_ids = exact_ids, exact_paths = exact_paths),
        via_api_key = via_api_key,
    )


@router.post("/delete-impact", response_model = DeleteImpactResponse)
async def delete_impact(
    repo_id: str = Body(...),
    variant: Optional[str] = Body(None),
    cache_path: Optional[str] = Body(None),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """preview a delete without mutation; POST avoids path-shaped repo IDs."""
    # use inventory host-path redaction so API-key callers receive only opaque references
    return redact_host_paths(
        await companion_cleanup.delete_impact_response(
            repo_id,
            variant,
            resolve_host_path_reference(cache_path) or cache_path,
            hf_token,
        ),
        via_api_key = via_api_key,
    )


@router.get("/orphan-companions", response_model = OrphanCompanionsResponse)
async def orphan_companions(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """list unused companion assets; removal still uses the guarded delete."""
    return redact_host_paths(
        await companion_cleanup.orphan_companions_response(), via_api_key = via_api_key
    )


@router.post("/local/reveal")
async def reveal_local_model(
    path: str = Body(...),
    id: Optional[str] = Body(None),
    current_subject: str = Depends(get_current_subject),
):
    """Reveal an on-device model outside the HF cache. `id` picks one of several rows sharing a path."""
    return await local_model_actions.reveal_local_model_response(
        resolve_host_path_reference(path) or path, resolve_host_path_reference(id) or id
    )


@router.post("/local/delete-plan", response_model = LocalDeletePlanResponse)
async def local_delete_plan(
    path: str = Body(...),
    id: Optional[str] = Body(None),
    trained: bool = Body(False, description = "A training output or export, which goes as a whole"),
    current_subject: str = Depends(get_current_subject),
):
    """What /local/delete with the same body would remove, and what it would leave."""
    path = resolve_host_path_reference(path) or path
    if trained is True:  # Called without FastAPI, the default is a Body object.
        return await local_model_actions.trained_delete_plan_response(path)
    return await local_model_actions.local_delete_plan_response(
        path, resolve_host_path_reference(id) or id
    )


@router.delete("/local/delete")
async def delete_local_model(
    path: str = Body(...),
    id: Optional[str] = Body(None),
    current_subject: str = Depends(get_current_subject),
):
    """Delete an on-device model outside the HF cache listed by /local."""
    return await local_model_actions.delete_local_model_response(
        resolve_host_path_reference(path) or path, resolve_host_path_reference(id) or id
    )


@router.post("/local/move", response_model = MoveLocalModelResponse)
async def move_local_model(
    body: MoveLocalModelRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Move an on-device or HF-cached model into another registered folder."""
    try:
        payload = await model_mover.move_local_model_response(
            resolve_host_path_reference(body.path) or body.path,
            resolve_host_path_reference(body.destination_dir) or body.destination_dir,
            row_id = resolve_host_path_reference(body.id) or body.id,
            leave_symlink = body.leave_symlink,
        )
    except HTTPException as error:
        raise HTTPException(
            status_code = error.status_code,
            detail = redact_inventory_error_detail(error.detail, via_api_key = via_api_key),
            headers = error.headers,
        ) from error
    return redact_host_paths(payload, via_api_key = via_api_key)


@router.delete(
    "/delete-cached",
    response_model = DeleteCachedModelResponse,
    response_model_exclude_none = True,
)
async def delete_cached_model(
    repo_id: str = Body(...),
    variant: Optional[str] = Body(None),
    cache_path: Optional[str] = Body(None),
    # Free up space's precondition: refuse with 409 if the repo is no longer an unused asset.
    only_if_orphan: bool = Body(False),
    # The delete-impact `delete_with` rows the user confirmed; the server deletes them first.
    delete_with: list[ConfirmedCopy] = Body(default_factory = list),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    # `cache_ref` is an API-key caller's only id for a copy; omitting it hits the active root.
    return await deletion.delete_model_and_its_parts_response(
        repo_id,
        variant,
        hf_token,
        resolve_host_path_reference(cache_path) or cache_path,
        only_if_orphan,
        [
            (copy.repo_id, resolve_host_path_reference(copy.cache_path) or copy.cache_path)
            for copy in delete_with
        ],
    )


@router.delete("/engram-table", response_model = DeleteEngramTableResponse)
async def delete_engram_table(
    repo_id: str = Body(...),
    precision: str = Body(...),
    current_subject: str = Depends(get_current_subject),
):
    """Delete one downloaded standalone Engram table; a quant's built-in table is refused."""
    return await deletion.delete_engram_table_response(repo_id, precision)
