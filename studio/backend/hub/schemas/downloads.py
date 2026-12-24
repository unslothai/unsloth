# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pydantic schemas for the Hub download manager (/api/hub/downloads/*)."""

from pydantic import BaseModel, Field
from typing import List, Literal, Optional


DownloadJobState = Literal["idle", "running", "cancelling", "cancelled", "complete", "error"]


class DownloadModelRequest(BaseModel):
    """Body for POST /api/hub/download.

    The HuggingFace token travels in the internal Hub token header.
    """

    repo_id: str = Field(
        ...,
        description = "HuggingFace repo ID, e.g. 'unsloth/Qwen3-4B-GGUF'",
    )
    gguf_variant: Optional[str] = Field(
        None,
        description = "Quantization label (e.g. 'Q4_K_M'). Required for GGUF repos.",
    )
    engram_precision: Optional[str] = Field(
        None,
        max_length = 32,
        pattern = r"^[A-Za-z0-9_]*$",
        description = "With gguf_variant: fetch the repo's standalone Engram table of this "
        "precision in place of the quant's own table shard (see LoadRequest.engram_precision).",
    )
    use_xet: bool = Field(
        True,
        description = "Legacy transport flag, superseded by transport_mode. Kept so an older "
        "frontend or a scripted caller keeps working.",
    )
    transport_mode: Optional[Literal["auto", "xet", "http"]] = Field(
        None,
        description = "Transport preference. 'auto' (the default in the UI) lets the backend pick "
        "per machine: it knows this host's RAM, its hf_xet build, and whether Xet has "
        "been failing here. 'xet'/'http' force one. Omitted -> use_xet decides.",
    )
    scope_id: Optional[str] = Field(
        None,
        description = "Marks a partial-by-design download of `files` only (e.g. 'diffusion', "
        "whose loader reads a scoped subset of a repo). Keyed separately from the full "
        "snapshot of the same repo, so neither one's manifest describes the other.",
    )
    files: List[str] = Field(
        default_factory = list,
        description = "Exact files to fetch. Required with scope_id, ignored without it.",
    )
    download_dir: Optional[str] = Field(
        None,
        max_length = 4096,
        description = "Folder to download into instead of the Models folder. It is used like a "
        "Models folder (files land under its hub/ subfolder) and is added to Custom Folders. "
        "Omitted -> the Models folder.",
    )

    update_cache_path: Optional[str] = Field(
        None,
        max_length = 4096,
        description = "An installed copy's path or cache reference (a GGUF variant, or a whole safetensors checkpoint when no variant is given). Pins updates to its known cache.",
    )


class CancelDownloadRequest(BaseModel):
    repo_id: str = Field(..., description = "HuggingFace repo ID")
    gguf_variant: Optional[str] = Field(
        None,
        description = "GGUF variant label; omit for safetensors snapshots",
    )
    generation: Optional[int] = Field(
        None,
        description = "Download generation tag from a prior start; passing it scopes the cancel to that exact run.",
    )


class DownloadJobStatus(BaseModel):
    """Live state of a background download job."""

    state: DownloadJobState = Field(
        ...,
        description = "Current download job state.",
    )
    error: Optional[str] = Field(None, description = "Error message if state == 'error'")
    generation: int = Field(
        0,
        description = "Current run generation; an adopting client stores it so a later cancel is scoped to this exact run.",
    )
    attempt: int = Field(
        1,
        description = "Worker attempt within this generation; a retry that restarts the file bumps it so a client drops the old run's progress.",
    )


class DownloadStartResponse(BaseModel):
    job_key: str
    state: str
    accepted: bool
    # True when this start attached to a job already running rather than starting one.
    attached: bool = False
    generation: int
    # The transport the job is really on, which can differ from the one the client asked for.
    transport: Optional[str] = None
    # Set when a job fell back from Xet to HTTP: cancelling leaves a restart-only partial.
    cancel_transport: Optional[str] = None


class CancelDownloadResponse(BaseModel):
    job_key: str
    state: str


class ActiveDownload(BaseModel):
    """One in-flight download for a repo. ``variant`` is null for safetensors."""

    repo_id: Optional[str] = None
    variant: Optional[str] = None
    transport: Optional[str] = None
    cancel_transport: Optional[str] = None
    owner: Optional[str] = None
    load_attached: Optional[bool] = None
    state: str
    files: Optional[List[str]] = Field(
        None,
        description = (
            "For a SCOPED job (variant '@name'), the exact file list it is fetching; null for a "
            "full-snapshot or variant download. Every file set of one repo shares the scope slot, "
            "so an adopting client needs this to tell whether a live job is its own transfer or a "
            "sibling checkpoint's."
        ),
    )
    generation: int = Field(
        0,
        description = "Current run generation; an adopting client stores it so a later cancel is scoped to this exact run.",
    )
    engram_precision: Optional[str] = Field(
        None,
        description = (
            "The standalone Engram table this GGUF job fetches in place of the quant's own; "
            "null when it fetches the quant's own"
        ),
    )


class ActiveDownloadsResponse(BaseModel):
    downloads: List[ActiveDownload]


class TransportCapability(BaseModel):
    available: bool
    reason: Optional[str] = None


class TransportCapabilities(BaseModel):
    http: TransportCapability
    xet: TransportCapability
    auto_resolves_to: Literal["xet", "http"] = "xet"
    auto_reason: Optional[str] = None
    # False when huggingface_hub refetches interrupted files from zero; no transport can byte-resume, so the UI must not label one.
    partials_resumable: bool = True
    # A download speed limit puts every download that fits under the HTTPS ceiling on HTTP.
    speed_limited: bool = False


class TransportStatusResponse(BaseModel):
    has_partial: bool
    last_transport: Optional[str] = None
    resumable: bool


class DownloadProgressResponse(BaseModel):
    progress_scope: Optional[Literal["active_files"]] = None
    downloaded_bytes: int
    # Finalized-blob bytes only, so a partial is not mistaken for finished.
    completed_bytes: int = 0
    complete_on_disk: bool = Field(
        False,
        description = (
            "True only when the backend verified a usable completed snapshot/variant on disk."
        ),
    )
    expected_bytes: int
    progress: float
    cache_path: Optional[str] = None
    # Redacted reading is "", never null, so the discriminator survives.
    cache_ref: Optional[str] = None
    cache_measured: bool = Field(
        True,
        description = (
            "False when the cache could not be scanned at all (an unreadable root). The "
            "reading is then unknown, not empty: cache_path is null either way, and "
            "hydration must not retire a persisted job on a scan that never happened."
        ),
    )
    target_present: Optional[bool] = Field(
        None,
        description = (
            "Whether this TARGET (variant) has anything in the cache, as opposed to the "
            "shared repo directory existing. Null where it cannot be established."
        ),
    )


class DownloadDatasetRequest(BaseModel):
    """Body for POST /api/hub/datasets/download.

    The HuggingFace token travels in the internal Hub token header.
    """

    repo_id: str = Field(..., description = "HuggingFace dataset repo ID")
    use_xet: bool = Field(
        True,
        description = "Legacy transport flag, superseded by transport_mode. Kept so an older "
        "frontend or a scripted caller keeps working.",
    )
    transport_mode: Optional[Literal["auto", "xet", "http"]] = Field(
        None,
        description = "Transport preference. 'auto' (the default in the UI) lets the backend pick "
        "per machine: it knows this host's RAM, its hf_xet build, and whether Xet has "
        "been failing here. 'xet'/'http' force one. Omitted -> use_xet decides.",
    )


class CancelDatasetDownloadRequest(BaseModel):
    repo_id: str = Field(..., description = "HuggingFace dataset repo ID")
    generation: Optional[int] = Field(None, description = "Download generation")


class DatasetDownloadJobStatus(BaseModel):
    """Live state of a background dataset download job."""

    state: DownloadJobState = Field(
        ...,
        description = "Current dataset download job state.",
    )
    error: Optional[str] = Field(None, description = "Error message if state == 'error'")
    generation: int = Field(
        0,
        description = "Current run generation; an adopting client stores it so a later cancel is scoped to this exact run.",
    )
    attempt: int = Field(
        1,
        description = "Worker attempt within this generation; a retry that restarts the file bumps it so a client drops the old run's progress.",
    )


class DatasetDownloadStartResponse(BaseModel):
    repo_id: str
    state: str
    accepted: bool
    # Attached to a job already running, rather than starting one (see above).
    attached: bool = False
    generation: int
    transport: Optional[str] = None
    cancel_transport: Optional[str] = None


class CancelDatasetDownloadResponse(BaseModel):
    repo_id: str
    state: str
