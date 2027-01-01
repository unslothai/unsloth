# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pydantic schemas for Model Management API"""

from pydantic import Field
from typing import Optional, List, Dict, Any, Literal

from hub.schemas.inventory import (
    AddScanFolderRequest as HubAddScanFolderRequest,
    GgufVariantDetail as HubGgufVariantDetail,
    GgufVariantsResponse as HubGgufVariantsResponse,
)
from utils.lazy_model import BaseModel

ModelType = Literal["text", "vision", "audio", "embeddings", "decision"]


class CheckpointInfo(BaseModel):
    """Information about a discovered checkpoint directory."""

    display_name: str = Field(..., description = "User-friendly checkpoint name (folder name)")
    path: str = Field(..., description = "Full path to the checkpoint directory")
    loss: Optional[float] = Field(None, description = "Training loss at this checkpoint")


class ModelCheckpoints(BaseModel):
    """A training run and its associated checkpoints."""

    name: str = Field(..., description = "Training run folder name")
    checkpoints: List[CheckpointInfo] = Field(
        default_factory = list,
        description = "List of checkpoints for this training run (final + intermediate)",
    )
    base_model: Optional[str] = Field(
        None,
        description = "Base model name from adapter_config.json or config.json",
    )
    peft_type: Optional[str] = Field(
        None,
        description = "PEFT type (e.g. LORA) if adapter training, None for full fine-tune",
    )
    lora_rank: Optional[int] = Field(
        None,
        description = "LoRA rank (r) if applicable",
    )
    adapter_params: Optional[int] = Field(
        None,
        description = "Parameter count of the adapter weights (safetensors header); None if unknown",
    )
    adapter_bytes: Optional[int] = Field(
        None,
        description = "On-disk size of the adapter weights file; None if unknown",
    )
    is_quantized: bool = Field(
        False,
        description = "Whether the model uses BNB quantization (e.g. bnb-4bit)",
    )
    adapter_features: Optional[Dict[str, Optional[bool]]] = Field(
        None,
        description = "Compact adapter capabilities parsed from the adapter "
        "config (dora / full_state / moe_target_parameters / non_uniform); "
        "None for non-adapter runs. A None VALUE means unverified (e.g. "
        "full_state without a weight-header probe).",
    )
    gguf_base: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "For a run trained on a GGUF: the GGUF's repo (None outside the HF cache), file name "
        "and quant; None otherwise.",
    )
    qat_scheme: Optional[str] = Field(
        None,
        description = "QAT scheme a Studio LoRA run trained with (e.g. 'int4'); its checkpoints can be "
        "exported quantized in it. None otherwise.",
    )


class CheckpointListResponse(BaseModel):
    """Response for listing available checkpoints in an outputs directory."""

    outputs_dir: str = Field(..., description = "Directory that was scanned")
    models: List[ModelCheckpoints] = Field(
        default_factory = list,
        description = "List of training runs with their checkpoints",
    )


class ExportSizeResponse(BaseModel):
    """Model fp16/bf16-equivalent size; size fields are null when unknown."""

    model: str = Field(..., description = "Model id or path the estimate was computed for")
    fp16_bytes: Optional[int] = Field(
        None,
        description = "Estimated FP16/BF16-equivalent on-disk size in bytes, or null if unknown",
    )
    total_params: Optional[int] = Field(
        None,
        description = "Estimated total parameter count (fp16_bytes // 2), or null if unknown",
    )
    source: str = Field(
        "unavailable",
        description = "How the estimate was derived (e.g. safetensors, config, local, vllm, unavailable)",
    )


class ModelDetails(BaseModel):
    """Model configuration and metadata; used for both list and detail views"""

    id: str = Field(..., description = "Model identifier")
    model_name: Optional[str] = Field(
        None, description = "Model identifier (alias for id, for backward compatibility)"
    )
    name: Optional[str] = Field(None, description = "Display name for the model")
    config: Optional[Dict[str, Any]] = Field(None, description = "Model configuration dictionary")
    is_vision: bool = Field(False, description = "Whether model is a vision model")
    is_embedding: bool = Field(
        False, description = "Whether model is an embedding/sentence-transformer model"
    )
    is_decision: bool = Field(False, description = "Whether model is a decision model")
    decision_layout: Optional[Literal["laya", "clef", "llm"]] = Field(
        None,
        description = "Decision model layout: Laya, Cloudflare Clef, or llm for an LLM trained with a new Clef head",
    )
    decision_checkpoints: Optional[List[Dict[str, Any]]] = Field(
        None, description = "Checkpoints a decision model repo offers for training"
    )
    is_lora: bool = Field(False, description = "Whether model is a LoRA adapter")
    is_gguf: bool = Field(False, description = "Whether model is a GGUF model (llama.cpp format)")
    is_mlx: bool = Field(
        False, description = "Whether model is served via the MLX backend (Apple Silicon)"
    )
    is_audio: bool = Field(False, description = "Whether model is a TTS audio model")
    audio_type: Optional[str] = Field(None, description = "Audio codec type: snac, csm, bicodec, dac")
    audio_type_known: bool = Field(
        True,
        description = (
            "Whether audio_type is a definitive answer. False means the repo's "
            "tokenizer_config.json could not be read (gated, offline, upstream error), so a "
            "null audio_type means unknown rather than 'not an audio model'. Defaults True "
            "so callers that never set it keep the old meaning."
        ),
    )
    has_audio_input: bool = Field(False, description = "Whether model accepts audio input (ASR)")
    model_type: Optional[ModelType] = Field(
        None, description = "Collapsed model modality: text, vision, audio, embeddings or decision"
    )
    base_model: Optional[str] = Field(None, description = "Base model if this is a LoRA adapter")
    max_position_embeddings: Optional[int] = Field(
        None, description = "Maximum context length supported by the model"
    )
    model_size_bytes: Optional[int] = Field(
        None, description = "Total size of model weight files in bytes"
    )
    bnb_4bit: bool = Field(
        False, description = "Whether the checkpoint the worker loads is bitsandbytes 4-bit"
    )
    load_repo_4bit: Optional[str] = Field(
        None, description = "Repo Unsloth loads in place of this one in 4-bit (None: this one)"
    )
    load_repo_16bit: Optional[str] = Field(
        None, description = "Repo Unsloth loads in place of this one in 16-bit (None: this one)"
    )
    training_gguf_file: Optional[str] = Field(
        None,
        description = "For a cached GGUF repo: the .gguf (path inside the snapshot) a LoRA run would train",
    )
    training_gguf_quant: Optional[str] = Field(None, description = "That GGUF's quant, e.g. Q4_K_M")


class LoRAInfo(BaseModel):
    """LoRA adapter or exported model information"""

    display_name: str = Field(..., description = "Display name for the LoRA")
    adapter_path: str = Field(..., description = "Path to the LoRA adapter or exported model")
    base_model: Optional[str] = Field(None, description = "Base model identifier")
    source: Optional[str] = Field(None, description = "'training' or 'exported'")
    export_type: Optional[str] = Field(
        None, description = "'lora', 'merged', or 'gguf' (for exports)"
    )
    size_bytes: Optional[int] = Field(None, description = "Bytes the model takes on disk")
    audio_type: Optional[str] = Field(
        None,
        description = (
            "Codec of the adapter's base model ('snac', 'bicodec', 'dac', 'csm', "
            "'whisper', 'audio_vlm') when it fine-tunes an audio model, else null. "
            "The Audio page needs this to offer a trained checkpoint: a scan row "
            "carries no modality otherwise, so an audio adapter reads as a text one."
        ),
    )
    adapter_features: Optional[Dict[str, Optional[bool]]] = Field(
        None,
        description = "Compact adapter capabilities parsed from the adapter "
        "config (dora / full_state / moe_target_parameters / non_uniform); "
        "None when no adapter config was found. A None VALUE means "
        "unverified.",
    )
    is_decision: bool = Field(
        False,
        description = "A Decision API model (Clef or Laya), served from Settings > API, not a chat model",
    )
    is_embedding: bool = Field(
        False, description = "A Sentence Transformers run or export in safetensors, not a chat model"
    )
    gguf_base: Optional[str] = Field(
        None,
        description = "Set when adapter_path is a LoRA adapter GGUF whose base GGUF was found: "
        "that base's path. Chat loads adapter_path directly and llama.cpp applies the adapter "
        "to this base.",
    )
    gguf_adapter: Optional[str] = Field(
        None,
        description = "Absolute path of the LoRA adapter GGUF this row holds (a GGUF training "
        "run or a LoRA Only > GGUF export), whether or not its base was found. Chat can attach "
        "it to a matching base GGUF with llama-server --lora.",
    )


class LoRAScanResponse(BaseModel):
    """Response schema for scanning trained LoRA adapters"""

    loras: List[LoRAInfo] = Field(default_factory = list, description = "List of found LoRA adapters")
    outputs_dir: str = Field(..., description = "Directory that was scanned")


class ModelListResponse(BaseModel):
    """Response schema for listing models"""

    models: List[ModelDetails] = Field(default_factory = list, description = "List of models")
    default_models: List[str] = Field(default_factory = list, description = "List of default model IDs")


# Subclassed so a new hub listing field reaches the model picker, which reads /api/models/gguf-variants.
class GgufVariantDetail(HubGgufVariantDetail):
    """A single GGUF quantization variant in a HuggingFace repo."""

    context_length: Optional[int] = Field(
        None, description = "Native context limit from this variant's cached source"
    )


class GgufVariantsResponse(HubGgufVariantsResponse):
    """Response for listing GGUF quantization variants in a HuggingFace repo."""

    variants: List[GgufVariantDetail] = Field(
        default_factory = list, description = "Available GGUF variants"
    )
    context_length: Optional[int] = Field(
        None,
        description = "Native max context from GGUF metadata; set once a variant is downloaded",
    )


LocalModelSource = Literal[
    "models_dir", "hf_cache", "lmstudio", "omlx", "ollama", "hermes", "custom", "unsloth"
]


class LocalModelInfo(BaseModel):
    """Discovered local model candidate."""

    is_strata_ple: bool = False
    id: str = Field(..., description = "Identifier to use for loading/training")
    inventory_id: Optional[str] = Field(
        None, description = "Names one format of a folder that holds two, e.g. for a delete"
    )
    display_name: str = Field(..., description = "Display label")
    path: str = Field(..., description = "Local path where model data was discovered")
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
        description = "Whether an HF model belongs to the current download cache.",
    )
    partial: bool = Field(
        False,
        description = "Whether the cached model has an incomplete download.",
    )
    model_format: Optional[str] = Field(
        None,
        description = "Detected weights format ('gguf' when known). Lets the UI "
        "classify scanned folders whose name lacks a -GGUF suffix.",
    )
    updated_at: Optional[float] = Field(
        None,
        description = "Unix timestamp of latest observed update",
    )
    task: Optional[str] = Field(
        None,
        description = "HF pipeline task inferred from a GGUF's architecture "
        "('text-to-image' for diffusion, 'text-generation' otherwise). Lets the "
        "Images picker show only diffusion GGUFs.",
    )
    audio_type: Optional[str] = Field(
        None,
        description = "Detected output-audio architecture or codec used by Audio runtime policy",
    )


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
    hermes_dirs: List[str] = Field(
        default_factory = list,
        description = "Hermes model directories that were scanned",
    )
    models: List[LocalModelInfo] = Field(
        default_factory = list,
        description = "Discovered local/cached models",
    )


class AddScanFolderRequest(HubAddScanFolderRequest):
    """Request body for adding a custom scan folder."""

    # /api/hub/scan-folders reduces a weight file to its folder; /api/models/scan-folders rejects it.
    path: str = Field(..., description = "Absolute or relative directory path to scan for models")


class BrowseEntry(BaseModel):
    """A directory entry surfaced by the folder browser."""

    name: str = Field(..., description = "Entry name (basename, not full path)")
    has_models: bool = Field(
        False,
        description = (
            "Hint that the directory likely contains models "
            "(*.gguf, *.safetensors, config.json, or HF-style "
            "`models--*` subfolders). Used by the UI to highlight "
            "promising candidates; the scanner itself is authoritative."
        ),
    )
    hidden: bool = Field(
        False,
        description = "Name starts with a dot (e.g. `.cache`)",
    )


class BrowsePlace(BaseModel):
    path: str
    label: str
    kind: str = Field(
        ..., description = "`home`, `user`, `drive` or `models`: picks the icon and group"
    )


class BrowseFile(BaseModel):
    name: str
    size_bytes: int


class BrowseFoldersResponse(BaseModel):
    """Response schema for the folder browser endpoint."""

    current: str = Field(..., description = "Absolute path of the directory just listed")
    parent: Optional[str] = Field(
        None,
        description = (
            "Parent directory of `current`, or null if `current` is the "
            "filesystem root. The frontend uses this to render an `Up` row."
        ),
    )
    entries: List[BrowseEntry] = Field(
        default_factory = list,
        description = (
            "Subdirectories of `current`. Sorted with model-bearing "
            "directories first, then alphabetically case-insensitive; "
            "hidden entries come last within each group."
        ),
    )
    suggestions: List[str] = Field(
        default_factory = list,
        description = (
            "Handy starting points (home, HF cache, already-registered "
            "scan folders). Rendered as quick-pick chips above the list."
        ),
    )
    files: List[BrowseFile] = Field(
        default_factory = list,
        description = "Files of the types asked for with `files`, by name.",
    )
    places: List[BrowsePlace] = Field(
        default_factory = list,
        description = "The suggestions again, each with a short label and a kind.",
    )
    truncated: bool = Field(
        False,
        description = (
            "True when the listing was capped because the directory had "
            "more subfolders than the server is willing to enumerate in "
            "one request. The UI should show a hint telling the user to "
            "narrow their path."
        ),
    )
    model_files_here: int = Field(
        0,
        description = (
            "Count of GGUF/safetensors files immediately inside "
            "``current``. Used by the UI to surface a hint on leaf "
            "model directories (which otherwise look `empty` because "
            "they contain only files, no subdirectories)."
        ),
    )
