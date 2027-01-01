# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Endpoints mounted at /api/hub/datasets/*."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Body, Depends, File, Form, Query, UploadFile

from auth.authentication import allow_ambient_hf_token, get_current_subject
from hub.dependencies import get_hf_token, get_request_hf_token
from hub.schemas.datasets import (
    AiAssistMappingRequest,
    AiAssistMappingResponse,
    CachedDatasetsResponse,
    CheckFormatRequest,
    CheckFormatResponse,
    DeleteCachedDatasetResponse,
    FindDatasetRequest,
    FindDatasetResponse,
    HubDatasetOptionsRequest,
    HubDatasetOptionsResponse,
    LinkDatasetRequest,
    LocalDatasetOptionsRequest,
    LocalDatasetOptionsResponse,
    LocalDatasetsResponse,
    UploadDatasetResponse,
)
from hub.utils.hf_tokens import HfTokenArg
from hub.schemas.downloads import (
    ActiveDownloadsResponse,
    CancelDatasetDownloadRequest,
    CancelDatasetDownloadResponse,
    DatasetDownloadJobStatus,
    DatasetDownloadStartResponse,
    DownloadProgressResponse,
    DownloadDatasetRequest,
    TransportStatusResponse,
)
from hub.services.datasets import cache_inventory, downloads, formatting, local, local_options

router = APIRouter()


@router.post("/upload", response_model = UploadDatasetResponse)
async def upload_dataset(
    file: UploadFile | None = File(None),
    native_path_lease: str | None = Form(None, alias = "nativePathLease"),
    current_subject: str = Depends(get_current_subject),
    json_columns: Annotated[bool, Form()] = False,
    csv_delimiter: Annotated[Literal[",", ";"], Form()] = ",",
) -> UploadDatasetResponse:
    return await local.upload_dataset_response(
        file, native_path_lease, json_columns = json_columns, csv_delimiter = csv_delimiter
    )


@router.get("/local", response_model = LocalDatasetsResponse)
def list_local_datasets(
    current_subject: str = Depends(get_current_subject),
) -> LocalDatasetsResponse:
    return local.list_local_datasets_response()


# Sync defs: they read the disk.
@router.post("/local/link", response_model = UploadDatasetResponse)
def link_local_dataset(
    request: LinkDatasetRequest, current_subject: str = Depends(get_current_subject)
) -> UploadDatasetResponse:
    """Trains on a file or folder of this computer where it is."""
    return local.add_local_dataset_response(
        request.path, request.json_columns, request.csv_delimiter
    )


@router.post("/local/find", response_model = FindDatasetResponse)
def find_local_dataset(
    request: FindDatasetRequest, current_subject: str = Depends(get_current_subject)
) -> FindDatasetResponse:
    return FindDatasetResponse(
        path = local.find_local_dataset(request.name, request.size, request.modified_ms)
    )


@router.delete("/local/upload")
def delete_uploaded_dataset(
    dataset_id: str = Body(..., embed = True, alias = "id"),
    current_subject: str = Depends(get_current_subject),
) -> dict:
    return local.delete_uploaded_dataset_response(dataset_id)


@router.get(
    "/cached",
    response_model = CachedDatasetsResponse,
    response_model_exclude_unset = True,
)
async def list_cached_datasets(current_subject: str = Depends(get_current_subject)):
    return await cache_inventory.list_cached_datasets_response()


@router.post("/local-options", response_model = LocalDatasetOptionsResponse)
def get_local_dataset_options(
    request: LocalDatasetOptionsRequest, current_subject: str = Depends(get_current_subject)
) -> LocalDatasetOptionsResponse:
    return local_options.local_dataset_options(request)


@router.post("/hub-options", response_model = HubDatasetOptionsResponse)
def get_hub_dataset_options(
    request: HubDatasetOptionsRequest,
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
) -> HubDatasetOptionsResponse:
    return local_options.hub_dataset_options(request, hf_token)


@router.delete("/cached", response_model = DeleteCachedDatasetResponse)
async def delete_cached_dataset(
    repo_id: str = Body(..., embed = True),
    cache_path: Optional[str] = Body(None, embed = True),
    current_subject: str = Depends(get_current_subject),
):
    return await cache_inventory.delete_cached_dataset_response(repo_id, cache_path)


@router.get("/download-progress", response_model = DownloadProgressResponse)
async def get_dataset_download_progress(
    repo_id: str = Query(..., description = "HuggingFace dataset repo ID, e.g. 'unsloth/LaTeX_OCR'"),
    expected_bytes: int = Query(0, description = "Expected total download size in bytes"),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.get_dataset_download_progress_response(
        repo_id,
        expected_bytes = expected_bytes,
        hf_token = hf_token,
    )


@router.post("/download", response_model = DatasetDownloadStartResponse, status_code = 202)
async def download_dataset(
    body: DownloadDatasetRequest,
    hf_token: Optional[str] = Depends(get_hf_token),
    allow_ambient_token: bool = Depends(allow_ambient_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.download_dataset_response(
        body,
        hf_token,
        allow_ambient_token = allow_ambient_token,
    )


@router.post("/download/cancel", response_model = CancelDatasetDownloadResponse, status_code = 202)
async def cancel_dataset_download(
    body: CancelDatasetDownloadRequest, current_subject: str = Depends(get_current_subject)
):
    return await downloads.cancel_dataset_download_response(body)


@router.get("/download-status", response_model = DatasetDownloadJobStatus)
async def get_dataset_download_status(
    repo_id: str = Query(..., description = "HuggingFace dataset repo ID"),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.get_dataset_download_status_response(repo_id)


@router.get("/active-downloads", response_model = ActiveDownloadsResponse)
async def get_active_dataset_downloads(
    repo_id: str = Query("", description = "HuggingFace dataset repo ID"),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.get_active_dataset_downloads_response(repo_id)


@router.get("/transport-status", response_model = TransportStatusResponse)
async def get_dataset_transport_status(
    repo_id: str = Query(..., description = "HuggingFace dataset repo ID"),
    current_subject: str = Depends(get_current_subject),
):
    return await downloads.get_dataset_transport_status_response(repo_id)


@router.post("/check-format", response_model = CheckFormatResponse)
def check_format(
    request: CheckFormatRequest,
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    return formatting.check_format_response(request, hf_token)


@router.post("/ai-assist-mapping", response_model = AiAssistMappingResponse)
def ai_assist_mapping(
    request: AiAssistMappingRequest,
    hf_token: HfTokenArg = Depends(get_request_hf_token),
    current_subject: str = Depends(get_current_subject),
):
    return formatting.ai_assist_mapping_response(request, hf_token)
