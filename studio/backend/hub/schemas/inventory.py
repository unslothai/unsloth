# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pydantic Hub inventory schemas, kept independent of upstream models/models.py by design."""

from pydantic import Field, PrivateAttr, model_validator
from typing import Dict, List, Literal, Optional, Tuple

from core.inference.audio_workflows import inventory_audio_workflows
from utils.lazy_model import BaseModel


ModelFormat = Literal["gguf", "safetensors", "adapter", "checkpoint", "unknown"]
ModelRuntime = Literal["llama_cpp", "transformers", "adapter", "unknown"]
LocalModelSource = Literal[
    "models_dir", "hf_cache", "lmstudio", "omlx", "ollama", "hermes", "custom", "unsloth"
]
LocalArtifactKind = Literal[
    "diffusers_pipeline",
    "diffusers_modular_pipeline",
    "diffusers_dual_pipeline",
    "transformers_model",
    "single_file_checkpoint",
    "gguf",
    "adapter",
    "unknown",
]


class EngramTableDetail(BaseModel):
    """A standalone Engram table a GGUF repo publishes (engram/*-engram-<PRECISION>.gguf_file)."""

    precision: str = Field(..., description = "Precision label from the file name, e.g. 'Q8_0'")
    filename: str = Field(..., description = "Repo path of the table file")
    size_bytes: int = Field(0, description = "File size in bytes")
    downloaded: bool = Field(False, description = "Whether the table is in the local HF cache")
    deletable: bool = Field(
        False,
        description = "Whether a standalone copy is cached; a quant's built-in table never is",
    )


class GgufVariantDetail(BaseModel):
    """A single GGUF quantization variant in a HuggingFace repo."""

    is_strata_ple: bool = False
    filename: str = Field(..., description = "GGUF filename (e.g., 'gemma-3-4b-it-Q4_K_M.gguf')")
    quant: str = Field(..., description = "Quantization label or internal GGUF variant key")
    cache_path: Optional[str] = Field(
        None, description = "Owning cache repository for this complete variant"
    )
    # Declared so the redacted ref survives response-model serialization.
    cache_ref: Optional[str] = Field(
        None, description = "Opaque stand-in for cache_path, stable for the server's life"
    )
    display_label: Optional[str] = Field(
        None, description = "Optional user-facing label when quant is an internal key"
    )
    size_bytes: int = Field(0, description = "File size in bytes")
    download_size_bytes: int = Field(0, description = "Total bytes needed to download this variant")
    estimated_resident_gb: Optional[float] = Field(
        None,
        description = "audio.cpp only: GiB of GPU memory the load check requires for this variant; "
        "0: it runs on a card PyTorch does not use, so there is no check",
    )
    audio_tools: Optional[List[str]] = Field(
        None, description = "audio.cpp only: the Audio page tools this variant serves"
    )
    lookup_table_bytes: int = Field(
        0,
        description = "Bytes of lazily read lookup tables (per-layer embeddings / Engram) "
        "llama.cpp streams from disk by default. Part of size_bytes; 0 when none or unknown.",
    )
    task_default: bool = Field(
        False,
        description = "MiniMax-H3 only: the file a load starts with for this row's task on this PC",
    )
    pending_drafter_filename: Optional[str] = Field(
        None,
        description = (
            "The sole missing MTP/DSpark/DFlash companion when the main GGUF and any "
            "vision projector are already cached. Lets the download UI name the artifact "
            "it is actually transferring instead of presenting it as the whole model."
        ),
    )
    pending_drafter_size_bytes: int = Field(
        0, description = "Remote size of pending_drafter_filename"
    )
    download_remaining_bytes: Optional[int] = Field(
        None,
        description = (
            "Bytes still to fetch: the total minus what is already on disk and reusable. "
            "Set on a partial variant, and on one that shares files with another model on "
            "this PC; null otherwise or when the plan cannot be resolved."
        ),
    )
    downloaded: bool = Field(
        False,
        description = (
            "Whether this variant is already in the local HF cache: with its own Engram "
            "table, or with a cached standalone one in its place (engram_ready)"
        ),
    )
    update_available: bool = Field(
        False, description = "Whether a newer main GGUF blob is available on Hugging Face"
    )
    partial: bool = Field(
        False,
        description = "Whether this variant has an in-progress (.incomplete) blob in cache",
    )
    cleanable: bool = Field(
        False,
        description = (
            "Row exists only to offer deleting an empty leftover <quant>/ folder; the "
            "listing has no such weights, so it never proves a load would find any"
        ),
    )
    partial_transport: Optional[str] = Field(
        None,
        description = (
            'Transport recorded for the partial state ("http" or '
            '"xet"), or null if not partial / unknown.'
        ),
    )
    partial_resumable: bool = Field(
        False,
        description = (
            "Whether THIS partial can be continued byte for byte, which is what picks "
            "Resume over Continue. False for a Xet partial, and for an HTTP one no "
            "installed writer can reopen."
        ),
    )
    engram_precision: Optional[str] = Field(
        None,
        description = (
            "Precision of the Engram table this quant ships in its own split shard, when "
            "the repo publishes standalone tables to swap it for; None otherwise"
        ),
    )
    engram_ready: List[str] = Field(
        default_factory = list,
        description = (
            "Engram table precisions this quant loads with without downloading anything: "
            "its own when downloaded, and each cached standalone table when every other "
            "file is cached"
        ),
    )
    dependency_key: Optional[str] = Field(
        None,
        description = (
            "Opaque grouping key: variants sharing a key share one companion "
            "download footprint (text encoders, VAE, tokenizer, configs), so a "
            "footprint resolved for one of them is correct for all of them. The "
            "companion set is NOT repository-wide -- one repo can hold GGUFs of "
            "different diffusion families, and FLUX.2-klein picks its text "
            "encoder per checkpoint size -- so a client must group by this key "
            "rather than per repo. Null means unknown (no family resolved); "
            "clients should then treat the repo as a single group."
        ),
    )


class CheckpointUpdateResponse(BaseModel):
    """Whether a downloaded root checkpoint (no variants) has newer weights on the Hub."""

    repo_id: str
    update_available: bool = Field(
        False,
        description = "A weight file on the Hub's main differs from, or is missing in, the cached copy",
    )


class GgufVariantsResponse(BaseModel):
    """Response for listing GGUF quantization variants in a HuggingFace repo."""

    repo_id: str = Field(..., description = "HuggingFace repo ID")
    variants: List[GgufVariantDetail] = Field(
        default_factory = list, description = "Available GGUF variants"
    )
    has_vision: bool = Field(
        False, description = "Whether the model has vision support (mmproj files)"
    )
    default_variant: Optional[str] = Field(
        None, description = "Recommended default quantization variant"
    )
    audio_tool_variants: Optional[Dict[str, str]] = Field(
        None,
        description = "The variant to start with on each Audio page tool an audio.cpp repo serves",
    )
    resolved_locally: bool = Field(
        False,
        description = "Whether this answer came from resolving repo_id as a local path",
    )
    dependencies_resolved: bool = Field(
        False,
        description = "Whether Hub metadata was available to resolve the variant's required companion files",
    )
    drafter_kinds: Optional[List[str]] = Field(
        None,
        description = (
            "Separate-file drafters ('dspark', 'dflash') published in the repo or cached beside "
            "it; None when the Hub's file list was not available"
        ),
    )
    loadable_variants: Optional[List[str]] = Field(
        None,
        description = (
            "Quants the load resolver resolves for this identifier; None when unanswered "
            "(remote answers, or a server that predates the field)"
        ),
    )
    loadable: Optional[bool] = Field(
        None,
        description = "Whether a variantless load resolves GGUF weights; None when unanswered",
    )
    variant_format: Optional[str] = Field(
        None,
        description = (
            "'mlx' when the variants are precision folders of an MLX repo rather than GGUF "
            "quants; None for GGUF"
        ),
    )
    engram_tables: List[EngramTableDetail] = Field(
        default_factory = list,
        description = (
            "Standalone Engram tables a load can use in place of a quant's own "
            "(engram_precision), most precise first"
        ),
    )
    engram_supported: Optional[bool] = Field(
        None,
        description = (
            "Whether this server's llama.cpp loads a standalone Engram table (--ple); "
            "None when the repo publishes none or the build could not be probed"
        ),
    )
    extras_pending: bool = Field(
        False,
        description = (
            "Lookup table and Engram details were still being read; ask again shortly to get them"
        ),
    )


class LocalGgufVariantsTarget(BaseModel):
    repo_id: str = Field(..., max_length = 4096, description = "HuggingFace repo ID or local path")
    local_path: Optional[str] = Field(None, max_length = 4096)


class LocalGgufVariantsRequest(BaseModel):
    targets: List[LocalGgufVariantsTarget] = Field(..., max_length = 256)


class LocalGgufVariantsResponse(BaseModel):
    results: List[Optional[GgufVariantsResponse]] = Field(
        ...,
        description = "One entry per target, in order; None where it failed or was not ready in time",
    )


class LocalModelCapabilities(BaseModel):
    can_train: bool = False
    train_block_reason: Optional[str] = None
    can_chat: bool = False
    can_delete: bool = False
    can_download: bool = False
    requires_variant: bool = False
    supports_lora: bool = False
    supports_vision: bool = False


class LocalModelInfo(BaseModel):
    """Discovered local model candidate."""

    is_strata_ple: bool = False
    _scan_root: Optional[str] = PrivateAttr(None)
    _scan_model_id: Optional[str] = PrivateAttr(None)
    _scan_holds_parts: bool = PrivateAttr(False)
    _scan_native_context_length: Optional[int] = PrivateAttr(None)
    # {quant: capabilities}, keyed None for a standalone file
    _scan_chat_capabilities: dict[Optional[str], dict] = PrivateAttr(default_factory = dict)
    _scan_unfinished: bool = PrivateAttr(False)
    _scan_gguf_unfinished: bool = PrivateAttr(False)
    _scan_one_file_of: Optional[str] = PrivateAttr(None)

    id: str = Field(..., description = "Identifier to use for loading/training")
    inventory_id: Optional[str] = Field(
        None, description = "Stable semantic inventory row identifier"
    )
    load_id: Optional[str] = Field(
        None, description = "Identifier/path to pass to load or train APIs"
    )
    display_name: str = Field(..., description = "Display label")
    path: str = Field(..., description = "Local path where model data was discovered")
    size_bytes: int = Field(0, description = "Observed model artifact size in bytes")
    total_size_bytes: Optional[int] = Field(
        None,
        description = "With the text encoder and other files it uses from other repositories, for a "
        "Hub repository that is one whole model file",
    )
    elsewhere_size_bytes: Optional[int] = Field(
        None, description = "The part of total_size_bytes that lies in other repositories"
    )
    one_file_ready: bool = Field(
        False,
        description = "One file of this Hub repository is a whole model and every other file it "
        "loads is here. The row stays partial, because it has no config to load the folder by.",
    )
    model_format: ModelFormat = Field("unknown", description = "Model file format")
    artifact_kind: LocalArtifactKind = Field(
        "unknown",
        description = "Structural contract, e.g. a Diffusers pipeline root vs a Transformers dir",
    )
    runtime: ModelRuntime = Field("unknown", description = "Expected runtime backend")
    format_variant: Optional[str] = Field(
        None, description = "Format variant label, for example a GGUF quant"
    )
    capabilities: LocalModelCapabilities = Field(
        default_factory = LocalModelCapabilities,
        description = "Declared capabilities for this inventory row",
    )
    source: LocalModelSource = Field(
        ...,
        description = "Discovery source",
    )
    model_id: Optional[str] = Field(
        None,
        description = "HF repo id for cached models, e.g. org/model",
    )
    active_cache: Optional[bool] = Field(
        None,
        description = "Whether this HF entry belongs to the current download cache.",
    )
    task: Optional[str] = Field(
        None,
        description = (
            "Inferred pipeline task. The task-scoped pickers filter On Device rows on it and the "
            "chat picker routes a diffusion pick by it, so a row without one is dropped from "
            "those lists."
        ),
    )
    audio_type: Optional[str] = Field(
        None,
        description = "Detected output-audio architecture or codec used by Audio runtime policy",
    )
    audio_workflows: Optional[List[str]] = Field(
        None,
        description = "Audio page workflows (speak, clone, music, transcribe) this row serves; null when not audio",
    )
    audio_tools: Optional[List[str]] = Field(
        None, description = "audio.cpp only: the Audio page tools this row's files serve"
    )
    media_family: Optional[str] = Field(
        None, description = "Family the Images or Video page would load this row as, e.g. krea-2"
    )
    problem: Optional[str] = Field(
        None, description = "Why this picture or video model cannot run, in words for the person"
    )
    base_model: Optional[str] = Field(
        None,
        description = "Base model from adapter_config.json when this is an adapter",
    )
    base_model_source: Optional[Literal["huggingface", "local", "unknown"]] = Field(
        None,
        description = "Whether the adapter base model is a HF repo id or local path",
    )
    adapter_type: Optional[str] = Field(
        None,
        description = "Adapter type from adapter_config.json, e.g. LORA",
    )
    training_method: Optional[str] = Field(
        None,
        description = "Training method hint from adapter_config.json",
    )
    updated_at: Optional[float] = Field(
        None,
        description = "Unix timestamp of latest observed update",
    )
    partial: bool = Field(
        False,
        description = "True when this hf_cache entry has incomplete blobs",
    )
    partial_transport: Optional[str] = Field(
        None,
        description = (
            'Transport recorded for the partial state ("http" or '
            '"xet"), or null if not partial / unknown.'
        ),
    )
    partial_resumable: bool = Field(
        False,
        description = "Whether THIS partial can be continued byte for byte.",
    )
    # Mirrors CachedModelRepo.companion_prefetch: the Hub merges both listings.
    companion_prefetch: bool = Field(
        False,
        description = (
            "Pipeline repo holding only what a GGUF load borrowed (VAE, text encoder): partial "
            "for loading, not an unfinished download."
        ),
    )
    part_of: Optional[str] = Field(
        None,
        description = "The model whose files this repository holds, such as its FP8 weights, when "
        "the rest of that model is not here",
    )
    missing_parts: List[Literal["model", "text_encoder", "vae", "settings"]] = Field(
        default_factory = list,
        description = "What part_of still needs before it can run",
    )

    @model_validator(mode = "after")
    def derive_audio_workflows(self):
        if self.audio_workflows is None:
            self.audio_workflows = inventory_audio_workflows(self.task, self.audio_type)
        return self


class LocalModelListResponse(BaseModel):
    """Response schema for listing local/cached models."""

    models_dir: str = Field(..., description = "Directory scanned for custom local models")
    hf_cache_dir: Optional[str] = Field(
        None,
        description = "HF cache root that was scanned",
    )
    lmstudio_dirs: List[str] = Field(
        default_factory = list,
        description = "LM Studio model directories that were scanned",
    )
    ollama_dirs: List[str] = Field(
        default_factory = list,
        description = "Ollama model directories that were scanned",
    )
    hermes_dirs: List[str] = Field(
        default_factory = list,
        description = "Hermes model directories that were scanned",
    )
    models: List[LocalModelInfo] = Field(
        default_factory = list,
        description = "Discovered local/cached models",
    )


class CachedRepoBase(BaseModel):
    """Shared shape for a cached HF repo row surfaced under On Device."""

    repo_id: str
    size_bytes: int = 0
    total_size_bytes: Optional[int] = Field(
        None,
        description = "What a picture, video or audio model uses here, also in other repositories. Delete frees size_bytes.",
    )
    elsewhere_size_bytes: Optional[int] = Field(
        None, description = "The part of total_size_bytes in other repositories."
    )
    cache_path: Optional[str] = None
    # Opaque stand-in for ``cache_path``, stable for the server's life and not reversible.
    cache_ref: Optional[str] = None
    last_modified: Optional[float] = None
    partial: bool = False
    partial_transport: Optional[str] = None
    partial_resumable: bool = False
    inventory_id: Optional[str] = None
    load_id: Optional[str] = None
    model_format: ModelFormat = "unknown"
    artifact_kind: LocalArtifactKind = "unknown"
    runtime: ModelRuntime = "unknown"
    format_variant: Optional[str] = None
    capabilities: LocalModelCapabilities = Field(default_factory = LocalModelCapabilities)
    # Pickers drop rows without a task.
    task: Optional[str] = None
    audio_type: Optional[str] = None
    # Audio page workflows the row serves, from the task first: audio.cpp music rows carry no audio_type.
    audio_workflows: Optional[List[str]] = None
    audio_tools: Optional[List[str]] = None

    @model_validator(mode = "after")
    def derive_audio_workflows(self):
        if self.audio_workflows is None:
            self.audio_workflows = inventory_audio_workflows(self.task, self.audio_type)
        return self


class CachedGgufRepo(CachedRepoBase):
    model_format: ModelFormat = "gguf"
    has_variant_state: bool = Field(
        False,
        description = (
            "Whether a download manifest or cancel marker exists for some quant. A sibling "
            "cancelled before any file landed changes nothing else on this row, so callers "
            "watching for on-disk change need this to notice it."
        ),
    )
    umbrella_folder: bool = False
    has_unfinished_variant: bool = Field(
        False, description = "The audio.cpp umbrella row only: some folder's download was stopped"
    )


class CachedGgufResponse(BaseModel):
    cached: List[CachedGgufRepo] = Field(default_factory = list)
    scan_confirmed: bool = True


class CachedLoraAdapter(BaseModel):
    """A downloaded adapter GGUF, for llama-server's ``--lora``."""

    repo_id: str
    filename: str
    path: str


class CachedLoraAdaptersResponse(BaseModel):
    adapters: List[CachedLoraAdapter] = Field(default_factory = list)


class CachedModelRepo(CachedRepoBase):
    audio_type: Optional[str] = None
    quant_method: Optional[str] = None
    pipeline_tag: Optional[str] = None
    library_name: Optional[str] = None
    tags: Optional[List[str]] = None
    # Diffusion repo with no model_index.json is a single-file checkpoint; pickers must not offer it as a pipeline load unless curated.
    single_file: bool = False
    # sd.cpp companion mirror is never picked but keeps a row, as tens of GB must be seen and deleted.
    companion: bool = False
    companion_prefetch: bool = False
    # Only flag keeping unrecognised pipelines out of chat; declared or response_model drops it.
    diffusers: bool = False


class CachedModelsResponse(BaseModel):
    cached: List[CachedModelRepo] = Field(default_factory = list)
    scan_confirmed: bool = True


class HiddenModelsResponse(BaseModel):
    needles: List[str] = Field(default_factory = list)
    exact_ids: List[str] = Field(default_factory = list)
    exact_paths: List[str] = Field(default_factory = list)


class AddScanFolderRequest(BaseModel):
    """Request body for adding a custom scan folder."""

    path: str = Field(
        ...,
        description = "Absolute or relative folder path, or a model weight file path",
    )
    recursive: Optional[bool] = Field(
        None,
        description = "Also scan sub-folders. Omitted keeps the stored setting of an already registered folder.",
    )


class ScanFolderInfo(BaseModel):
    """A registered custom model scan folder."""

    id: int = Field(..., description = "Database row ID")
    path: str = Field(..., description = "Normalized absolute path")
    created_at: str = Field(..., description = "ISO 8601 creation timestamp")
    recursive: bool = Field(False, description = "Sub-folders are scanned too")
    status: str = Field(
        default = "ok",
        description = "Last scan result: ok, permission_denied, missing, unreadable, partial, or slow",
    )


class ScanFoldersResponse(BaseModel):
    folders: List[ScanFolderInfo] = Field(default_factory = list)


class RemoveScanFolderResponse(BaseModel):
    ok: bool


class LocalDeletePlanResponse(BaseModel):
    """What deleting an On Device row removes. Names are relative to the row's folder."""

    file_count: int = 0
    size_bytes: int = 0
    kept: List[str] = Field(default_factory = list, description = "The first few files that stay")
    kept_count: int = 0
    refusal: Optional[str] = Field(None, description = "Why the delete would be refused")
    foreign: List[Tuple[str, Optional[int]]] = []
    foreign_count: int = 0


class DeleteCachedModelResponse(BaseModel):
    status: str
    repo_id: str
    variant: Optional[str] = None
    also_deleted: Optional[List[str]] = Field(
        None, description = "Repositories with this model's own files that went with it"
    )


class DeleteEngramTableResponse(BaseModel):
    status: str
    repo_id: str
    precision: str
    deleted_bytes: int = 0


class CompanionAssetInfo(BaseModel):
    """A companion base repo (text encoders, VAE, tokenizer, configs) in the cache."""

    repo_id: str
    size_bytes: int = Field(0, description = "Real on-disk blob bytes, deduped per blob")
    needed_by: List[str] = Field(
        default_factory = list,
        description = "Installed models that still need it; empty means it is reclaimable",
    )


class CachedCopyInfo(BaseModel):
    repo_id: str
    size_bytes: int = 0
    cache_path: Optional[str] = None
    # Opaque stand-in for ``cache_path``, stable for the server's life and not reversible.
    cache_ref: Optional[str] = None


class ConfirmedCopy(BaseModel):
    repo_id: str
    # A path or its ``cache_ref``.
    cache_path: Optional[str] = None


class DeleteImpactResponse(BaseModel):
    """What a pending delete would actually do, so the confirm dialog can say it."""

    cache_path: Optional[str] = Field(
        None, description = "Cache repository folder targeted by this delete"
    )
    # Opaque stand-in for ``cache_path``, filled in by the host-path boundary for API-key callers.
    cache_ref: Optional[str] = None

    repo_id: str
    variant: Optional[str] = None
    reclaimed_bytes: int = Field(0, description = "Bytes this delete frees, from the cache scan")
    retained_companions: List[CompanionAssetInfo] = Field(
        default_factory = list,
        description = "Shared assets that stay because another installed model needs them",
    )
    freeable_companions: List[CompanionAssetInfo] = Field(
        default_factory = list,
        description = "Shared assets that become orphaned by this delete and can then be removed",
    )
    own_parts: List[CachedCopyInfo] = Field(
        default_factory = list,
        description = "Repositories with this model's own files, such as its FP8 weights, that go "
        "with it; their bytes are in reclaimed_bytes",
    )
    blocked_by: List[str] = Field(
        default_factory = list,
        description = "Installed models that make this delete impossible (shared-asset guard)",
    )
    own_files_blocking: List[str] = Field(
        default_factory = list,
        description = "The entries of blocked_by that are files in the user's own folders",
    )
    unread_folders: List[str] = Field(
        default_factory = list,
        description = "Model folders that cannot be read now; a model there may need these files",
    )
    delete_with: List[CachedCopyInfo] = Field(
        default_factory = list,
        description = "Installed copies that must go with this one, in the order the server deletes them",
    )


class SharedFilesInfo(BaseModel):
    companions: List[int] = Field(description = "Positions in the list of companions")
    size_bytes: int = Field(description = "Freed only when all of them are deleted")


class OrphanCompanionsResponse(BaseModel):
    companions: List[CachedCopyInfo] = Field(default_factory = list)
    shared_files: List[SharedFilesInfo] = Field(
        default_factory = list,
        description = "Files on the disk once for several companions; not in their size_bytes",
    )
    total_bytes: int = 0
    unread_folders: List[str] = Field(
        default_factory = list,
        description = "Model folders that cannot be read now, so their models are not counted",
    )
    withheld: bool = Field(
        False,
        description = "Nothing is offered, because a whole folder of unread_folders cannot be read",
    )


class ModelsFolderResponse(BaseModel):
    """The directory where downloaded models are stored (the active HF hub
    cache, honoring ``HF_HOME`` / ``HF_HUB_CACHE``)."""

    path: str = Field(
        ...,
        description = "Path to the model download directory.",
    )


class MoveLocalModelRequest(BaseModel):
    """Request body for moving an on-device model between registered folders."""

    path: str = Field(..., description = "Current local or HF cache path of the model")
    destination_dir: str = Field(
        ..., description = "Target registered custom folder or active HF cache root"
    )
    id: Optional[str] = Field(None, description = "Optional inventory/load row identifier")
    leave_symlink: bool = Field(
        False,
        description = "Leave a symbolic link at the original path pointing to the moved model",
    )


class MoveLocalModelResponse(BaseModel):
    """Result of moving an on-device model between registered folders."""

    status: str = Field(..., description = "Move status ('moved')")
    source_path: str = Field(..., description = "Original path before the move")
    destination_path: str = Field(..., description = "Final moved path inside destination folder")
    symlink_created: bool = Field(
        False, description = "Whether a compatibility symlink was left at the original path"
    )
