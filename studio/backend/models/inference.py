# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pydantic schemas for the Inference API."""

from __future__ import annotations

from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
import base64
import os
import re
import time
import uuid
from collections import deque
from typing import Annotated, Any, Dict, Literal, Optional, List, Union

from pydantic import (
    AfterValidator,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    StrictFloat,
    StrictInt,
    Tag,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError

from core.inference.audio_cpp_models import FILE_OPTIONS
from core.inference.engine_specs import EngineChoice, EngineName
from core.inference.audio_workflows import status_audio_workflows
from core.inference.diffusion_conditioning import MAX_REQUEST_IMAGES, MAX_REQUEST_SIDE
from core.inference.llama_server_args import (
    BATCH_MAX,
    BATCH_MIN,
    CACHE_RAM_MAX_MIB,
    CTX_CHECKPOINTS_MAX,
    PARALLEL_MAX,
    PARALLEL_MIN,
)
from core.inference.runtime_context import MAX_REQUESTABLE_CONTEXT
from utils.lazy_model import BaseModel
from utils.upload_limits import VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES
from utils.valid_unicode import valid_unicode
from core.inference.video_families import MAX_VIDEO_NUM_FRAMES
from picker.schemas import MAX_CHAT_TEMPLATE_BYTES
from models.providers import ProviderReasoningConfig, normalize_provider_extra_headers
from utils.device_sync_settings import sniff_image_type
from utils.reasoning_budget import validate_reasoning_budget_message

# A 24 MB reference audio as a base64 data URL, with room for its header.
_VIDEO_REFERENCE_AUDIO_MAX_CHARS = ((24 * 1024 * 1024 + 2) // 3) * 4 + 64 * 1024


def strip_named_quant(request):
    variant = request.gguf_variant
    if not variant and ":" in request.model_path:
        from core.inference.openai_auto_download import looks_like_quant

        # A listed repo:QUANT handle loads that quant.
        named = request.model_path.rsplit(":", 1)[1]
        variant = named if looks_like_quant(named) else None
    if variant and request.model_path.lower().endswith(f":{variant.lower()}"):
        from hub.utils.paths import is_valid_repo_id
        repo = request.model_path[: -len(variant) - 1]
        if "/" in repo and is_valid_repo_id(repo):
            if hasattr(request, "gguf_variant") and not request.gguf_variant:
                request.gguf_variant = variant
            if "_submitted_model_path" in type(request).__private_attributes__:
                request._submitted_model_path = request.model_path
            request.model_path = repo
    return request


def resolve_inventory_handle(value: str) -> str:
    """Decides nothing about authorization."""
    if not isinstance(value, str) or not value.startswith("ref:"):
        return value
    try:
        from hub.utils.host_paths import note_resolved_handle, resolve_host_path_reference
    except Exception:  # noqa: BLE001 -- a resolver that cannot import must not fail loads
        return value
    resolved = resolve_host_path_reference(value)
    if not resolved:
        return value
    # Remembered for this request so the ANSWER carries the handle, not the path.
    note_resolved_handle(value, resolved)
    return resolved


def fp8_repo_as_its_model(request: Any) -> Any:
    if request.gguf_filename or request.model_kind not in (None, "pipeline"):
        return request
    if not request.model_path.strip().lower().endswith("-fp8"):
        return request
    if isinstance(request, VideoLoadRequest):
        from core.inference.video_families import fp8_repo_model
        found = fp8_repo_model(request.model_path)
        if (
            found
            and found[1]
            and (request.transformer_quant or "").strip().lower() in ("none", "off")
        ):
            found = "Lightricks/LTX-2.3", found[1]
    else:
        from core.inference.diffusion_families import fp8_repo_model
        base = fp8_repo_model(request.model_path)
        found = (base, None) if base else None
    if found:
        request.display_repo_id = request.display_repo_id or request.model_path.strip()
        request.model_path, filename = found
        if filename:
            request.gguf_filename, request.model_kind = filename, "single_file"
    return request


MlxOffload = Optional[Union[Literal["auto", "off"], float]]


def _mlx_offload_amount(value: Any) -> Any:
    if value is None or value in ("auto", "off"):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError("must be 'auto', 'off' or the fraction to keep on disk, in (0, 1]")
    return float(value)


class LoadRequest(BaseModel):
    """Request to load a model for inference"""

    engine_parallelism: Literal["tensor", "pipeline", "data"] = "tensor"
    engine_precision: Literal["auto", "bf16", "fp16", "int4", "int8", "fp8"] = "auto"
    engine_kv_cache_dtype: Literal["auto", "fp8"] = Field(
        "auto",
        description = "Managed engine KV cache dtype; 'fp8' halves KV cache memory (vLLM --kv-cache-dtype).",
    )
    engine_seed: Optional[int] = Field(
        None, ge = 0, le = 2**31 - 1, description = "Managed engine seed (vLLM --seed)."
    )
    engine_gpu_memory_utilization: Optional[float] = Field(
        None,
        ge = 0.05,
        le = 0.99,
        description = "Upper bound on the share of each selected GPU the managed engine may claim "
        "(vLLM --gpu-memory-utilization). Unset lets Unsloth size it from free memory.",
    )
    engine_mtp: Literal["auto", "on", "off"] = Field(
        "auto", description = "Strata's draft layer (strata launch --mtp)."
    )
    strata_local_only: bool = Field(
        False, description = "Use only local model weights for a Strata catalog load."
    )
    engine_parallel_requests: Optional[int] = Field(
        None,
        ge = 1,
        le = 64,
        description = "Requests Strata answers at once (strata launch --parallel). Unset lets Strata fit it.",
    )
    engine: EngineChoice = Field(
        "auto",
        description = "Inference engine to use. 'auto' selects Unsloth's default backend; "
        "'vllm' and 'sglang' require an installed optional engine.",
    )
    model_path: str = Field(..., description = "Model identifier or local path")
    # Sent as Manual without a layer count and planned as Auto.
    _planned_from_manual: bool = PrivateAttr(default = False)
    _gguf_companion_roots: tuple[str, ...] = PrivateAttr(default = ())
    # `()` also means "do not widen", so this marks unset vs explicitly empty.
    _gguf_companion_roots_set: bool = PrivateAttr(default = False)
    # Auto-switch only: the owner-override alias, so the managed path-flag check reads the same row.
    _override_alias_id: Optional[str] = PrivateAttr(default = None)
    _settings_key: Optional[str] = PrivateAttr(default = None)
    # The catalog id a load by path should keep advertising (Open WebUI /models/load).
    _advertised_id: Optional[str] = PrivateAttr(default = None)
    _submitted_model_path: Optional[str] = PrivateAttr(default = None)
    load_request_id: Optional[str] = Field(
        None,
        min_length = 1,
        max_length = 128,
        pattern = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$",
        description = "Opaque client attempt ID for scoped in-flight cancellation",
    )

    expected_resident: Optional[tuple[str, Optional[str]]] = Field(
        None,
        description = "Only load if the model identifier and GGUF variant still match the picker.",
    )
    require_idle: bool = Field(
        False, description = "Refuse this load if the chat server is occupied at admission."
    )
    force_reload: bool = Field(
        False,
        description = "Start a fresh runtime even when the active settings already match",
    )
    use_saved_settings: bool = Field(
        False,
        description = "Take every load setting this request leaves unset from the model's saved launch settings",
    )
    alongside: bool = Field(
        False,
        description = "Keep the loaded model and serve this one next to it",
    )
    force_alongside: bool = Field(
        False,
        description = "Load alongside even when it only partly fits the free GPU memory",
    )
    native_path_lease: Optional[str] = Field(
        None, description = "Frontend-visible signed native path grant"
    )
    hf_token: Optional[str] = Field(None, description = "HuggingFace token for gated models")
    max_seq_length: int = Field(
        0,
        ge = 0,
        le = MAX_REQUESTABLE_CONTEXT,
        description = (
            "Maximum sequence length. Send 0 to let a backend that sizes its own window "
            "(llama.cpp, MLX or the Strata engine) choose the context itself."
        ),
    )
    max_seq_length_auto_derived: bool = Field(
        False,
        description = "max_seq_length is the previous load's fitted context, not a user choice",
    )
    load_in_4bit: bool = Field(True, description = "Load model in 4-bit quantization")
    mlx_preserve_dtype: bool = Field(
        False, description = "Use the saved dtype of a dense local MLX checkpoint"
    )
    is_lora: bool = Field(False, description = "Whether this is a LoRA adapter")
    gguf_variant: Optional[str] = Field(
        None, description = "GGUF quantization variant (e.g. 'Q4_K_M')"
    )
    trust_remote_code: bool = Field(
        False,
        description = "Allow loading models with custom code (e.g. NVIDIA Nemotron). Only enable for repos you trust.",
    )
    approved_remote_code_fingerprint: Optional[str] = Field(
        None,
        description = "sha256 fingerprint from the remote-code scan, pinning user approval of this exact custom-code version.",
    )
    chat_template_override: Optional[str] = Field(
        None,
        description = "Custom Jinja2 chat template to use instead of the model's default",
    )

    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)
    _strip_named_quant = model_validator(mode = "after")(strip_named_quant)

    @field_validator("engram_precision", mode = "before")
    @classmethod
    def normalize_blank_engram_precision(cls, value):
        # Only a blank string means the quant's own table; any other non-string is refused below.
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("chat_template_override")
    @classmethod
    def normalize_blank_chat_template_override(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        # Char count is a lower bound on UTF-8 bytes: cheap early reject.
        if len(value) > MAX_CHAT_TEMPLATE_BYTES:
            raise ValueError(f"Chat template exceeds the {MAX_CHAT_TEMPLATE_BYTES}-byte limit.")
        if value.strip() == "":
            return None
        if len(value.encode("utf-8")) > MAX_CHAT_TEMPLATE_BYTES:
            raise ValueError(f"Chat template exceeds the {MAX_CHAT_TEMPLATE_BYTES}-byte limit.")
        return value

    cache_type_kv: Optional[str] = Field(
        None,
        description = (
            "KV cache data type for both K and V "
            "(e.g. 'f16', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1', 'iq4_nl', 'f32')"
        ),
    )
    mlx_kv_quant: Optional[str] = Field(
        None,
        description = (
            "MLX KV cache quantization: 'auto' for an unquantized cache, '8'/'6'/'5'/'4'/'3'/'2' "
            "for an mx.quantize width, or 'tq-4'/'tq-3.5'/'tq-3'/'tq-2' for TurboQuant. MLX names a "
            "width rather than a llama.cpp dtype, so this is separate from cache_type_kv. Ignored "
            "by non-MLX backends; a model whose cache layout cannot be quantized reports the reason "
            "instead of applying it."
        ),
    )
    mlx_kv_bits: Optional[float] = Field(
        None, description = "Superseded by mlx_kv_quant; read only when mlx_kv_quant is omitted."
    )

    @model_validator(mode = "after")
    def derive_mlx_kv_quant(self):
        """A bare width only ever meant mx.quantize; null is how a client spells Auto."""

        if "mlx_kv_quant" not in self.model_fields_set and self.mlx_kv_bits is not None:
            from core.inference.mlx_inference import encode_mlx_kv_quant
            self.mlx_kv_quant = encode_mlx_kv_quant(self.mlx_kv_bits)
        return self

    mlx_int8_prefill: bool = Field(
        False,
        description = (
            "Experimental, MLX only: run quantized projections with int8 activations on Apple "
            "neural accelerators for faster prompt processing. Lossy: outputs change and "
            "accuracy drops. Applied only when the model supports it; the status reports the "
            "reason otherwise."
        ),
    )
    mlx_ane_prefill: bool = Field(
        False,
        description = (
            "Experimental, MLX only: run part of each MLP on the Apple Neural Engine alongside the "
            "GPU for faster prompt processing. Lossy: the Neural Engine uses int8 weights, so "
            "outputs change slightly. Applied only when the model supports it and the split is "
            "measured faster here; the status reports the reason otherwise."
        ),
    )
    mlx_fast_verify: bool = Field(
        False,
        description = (
            "Experimental, MLX only: verify a drafter's tokens on faster kernels during speculative "
            "decoding. Changes decode output slightly against plain greedy decoding, repeatably. "
            "Applied only when the load attaches a drafter and the model supports it; the status "
            "reports the reason otherwise. Decided at load: changing it reloads the model."
        ),
    )
    mlx_ple_offload: MlxOffload = Field(
        None,
        description = (
            "MLX only: the fraction of the per-layer embedding (PLE) tables read from the "
            "checkpoint on disk instead of held in memory, 'off', or 'auto' (also null): read "
            "from disk only when the load would otherwise leave less than half the memory past "
            "the weights for context. Applied only to a model with PLE tables; the status "
            "reports the reason otherwise."
        ),
    )
    mlx_expert_offload: MlxOffload = Field(
        None,
        description = (
            "MLX only: the fraction of each MoE layer's routed experts read from the checkpoint "
            "on disk on demand instead of held in memory, 'off', or 'auto' (also null): as "
            "mlx_ple_offload, after the PLE tables. Slower decode; applied only to quantized "
            "routed experts."
        ),
    )
    _mlx_offload_amounts = field_validator("mlx_ple_offload", "mlx_expert_offload", mode = "before")(
        _mlx_offload_amount
    )
    # Untyped so pydantic can't coerce JSON true to 1; npu_flm_args.py validates (400).
    npu_power_mode: Optional[str] = Field(
        None,
        description = (
            "AMD NPU only: FastFlowLM power mode, one of default, powersaver, balanced, "
            "performance or turbo. Null or default leaves FastFlowLM's own. Changing it reloads."
        ),
    )
    npu_prefill_chunk_len: Optional[Any] = Field(
        None,
        description = (
            "AMD NPU only: tokens FastFlowLM reads per prefill step, capped at the context length. "
            "Null leaves FastFlowLM's default. Changing it reloads."
        ),
    )
    npu_img_pre_resize: Optional[Any] = Field(
        None,
        description = (
            "AMD NPU vision models only: FastFlowLM image pre-resize level, 0 (original size) to 4. "
            "Null leaves FastFlowLM's default. Changing it reloads."
        ),
    )

    gpu_ids: Optional[List[int]] = Field(
        None,
        description = (
            "GPU placement pool, for example [0, 1]. Omit or pass [] to use "
            "automatic selection. CUDA/ROCm values are physical GPU indices; "
            "Vulkan values are ggml device ordinals. Explicit selection is not "
            "supported on XPU, and physical IDs are unsupported when the parent "
            "visibility mask uses "
            "non-numeric or subdevice entries, including CUDA_VISIBLE_DEVICES "
            "with MIG or unresolvable UUID entries and ZE_AFFINITY_MASK with subdevice tokens "
            "(for example '0.0,0.1') or FLAT-hierarchy tile handles. For GGUF "
            "models the fitter may pin the smallest subset of this pool that fits."
        ),
    )
    speculative_type: Optional[str] = Field(
        None,
        description = (
            "Speculative decoding mode for GGUF models. Canonical values: "
            "'auto' (platform-aware: DSpark when the model ships a sidecar, "
            "else DFlash when it ships one, else MTP on MTP GGUFs, ngram-mod "
            "fallback for sub-3B models without a Radeon GPU (ROCm) that holds the head too), "
            "'mtp' (force draft-mtp only on both GPU and CPU), "
            "'dspark' (force a draft-dspark sidecar), "
            "'dflash' (force a draft-dflash sidecar), "
            "'ngram' (force ngram-mod only), 'mtp+ngram' (force "
            "ngram-mod+draft-mtp chain on both platforms), 'off' (disabled). "
            "Legacy values 'default' (-> auto), 'draft-mtp' (-> mtp), "
            "'draft-dspark' (-> dspark), 'draft-dflash' (-> dflash), "
            "'ngram-mod' (-> ngram), and 'ngram-simple' (kept as-is) are "
            "still accepted. MLX models read 'auto', 'mtp', 'dflash', 'dspark', 'eagle3', "
            "'ngram' and 'off'; every drafter kind also copies repeated text (n-gram), "
            "so 'mtp+ngram' reads as 'mtp'. On MLX, 'auto' attaches the first "
            "cached drafter (an MTP head or assistant, then DFlash2, DFlash, DSpark, EAGLE-3) that "
            "costs no context, on loads served through mlx-vlm. Ignored for other non-GGUF models."
        ),
    )
    spec_draft_n_max: Optional[int] = Field(
        None,
        ge = 1,
        le = 16,
        description = (
            "Max draft tokens per step for MTP, DSpark or DFlash speculative "
            "decoding (--spec-draft-n-max). Defaults to 2 on GPU and 3 on "
            "CPU/Mac when unset (upstream-bench sweet spot for dense Qwen3.6 "
            "MTP quants, and the measured sweet spot for DFlash too). Only "
            "applied when speculative_type resolves to 'mtp', 'mtp+ngram', "
            "'dspark' or 'dflash'. On MLX, up to the drafter's trained depth (3 for "
            "MTP heads and assistants) every step drafts exactly this many (or takes an "
            "n-gram copy expected to yield more), even when "
            "plain decoding would be faster; above it, or for n-gram copies alone, it "
            "is a ceiling and the controller decides when to draft."
        ),
    )
    spec_draft_model: Optional[str] = Field(
        None,
        max_length = 1024,
        description = (
            "MLX only: a companion drafter (DFlash, DFlash2, DSpark, EAGLE-3 or Gemma "
            "assistant) to speculate with, as a local directory or an already-cached "
            "repo id; never downloaded. Tried before the model's own MTP head and the "
            "cached companions discovery would pick."
        ),
    )
    n_parallel: Optional[int] = Field(
        None,
        ge = PARALLEL_MIN,
        le = PARALLEL_MAX,
        description = (
            f"Replies this load may decode at once ({PARALLEL_MIN}..{PARALLEL_MAX}). "
            "For GGUF these are llama-server's --parallel slots, and the VRAM "
            "fitter may launch fewer to keep the model fully on GPU; omit for the "
            "server-wide default set at launch. Elsewhere it is a ceiling, not a promise: "
            "a runtime that decodes replies together commits its memory to this width and "
            "spends it on both the replies to one turn and the concurrent chats joining a "
            "batch already decoding, while one that does not answers every reply on its "
            "own whatever this says. The load reply's parallel_slots is what it came to."
        ),
    )
    n_batch: Optional[int] = Field(
        None,
        ge = BATCH_MIN,
        le = BATCH_MAX,
        description = (
            "Logical prompt batch size for llama-server (--batch-size) for "
            f"this load ({BATCH_MIN}..{BATCH_MAX}). Omit for the llama.cpp "
            "default (2048). On MLX it caps the tokens one batched prefill forward "
            "takes across replies (never below one reply); omit to prefill every "
            "waiting reply together. Ignored for other non-GGUF models."
        ),
    )
    n_ubatch: Optional[int] = Field(
        None,
        ge = BATCH_MIN,
        le = BATCH_MAX,
        description = (
            "Physical prompt micro-batch size for llama-server (--ubatch-size) "
            f"for this load ({BATCH_MIN}..{BATCH_MAX}). Omit for the llama.cpp "
            "default (512), raised to a projector's own per-image ceiling when "
            "its images would abort the server at 512: 1120 for Gemma 4, and "
            "2048 for a projector whose family cannot be read. Every other "
            "vision model keeps the 512 default. "
            "llama.cpp caps it at the batch size. Larger values speed up prompt "
            "processing at the cost of compute-buffer VRAM. On MLX it is the "
            "prefill step, tokens per prefill forward (default 2048); an "
            "expert-offload plan's own chunk caps it. Ignored for other "
            "non-GGUF models."
        ),
    )
    load_mode: Optional[Literal["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"]] = Field(
        None,
        description = (
            "How llama-server reads the weights off disk (--load-mode). 'auto' "
            "memory-maps unless a device cannot, 'mmap' forces the mapping, "
            "'mlock' keeps the model in RAM rather than letting it swap or "
            "compress, 'mmap+mlock' does both, 'dio' uses DirectIO where "
            "available and 'none' asks for no special mode. Omit for the "
            "llama.cpp default. The Model Memory settings own host placement, so "
            "'Keep model in GPU memory' replaces this with mmap+mlock and "
            "'Don't reserve system RAM' drops a mode that would hold a full host "
            "copy. Ignored for non-GGUF models."
        ),
    )
    spec_draft_cache_type: Optional[str] = Field(
        None,
        description = (
            "KV cache dtype for the DRAFT model's context "
            "(--spec-draft-type-k / --spec-draft-type-v), for example 'q8_0'. "
            "Separate from cache_type_kv, which is the target model's. Only "
            "reaches the command line when the load attaches a separate draft "
            "model; omit for the llama.cpp default (f16). Ignored for non-GGUF "
            "models."
        ),
    )
    ctx_checkpoints: Optional[int] = Field(
        None,
        ge = 0,
        le = CTX_CHECKPOINTS_MAX,
        description = (
            "Context checkpoints kept per slot (--ctx-checkpoints), which let a "
            "sliding-window model rewind instead of re-processing the prompt. "
            "Omit for the llama.cpp default (32); 0 disables them. "
            "Each costs host memory, and a model without a sliding window "
            "ignores it. Ignored for non-GGUF models."
        ),
    )
    open_chat_tokens: Optional[int] = Field(
        None,
        ge = 0,
        description = (
            "Tokens the open chat already holds. With an automatic context, a launch that would "
            "trade context for a faster drafter is skipped when the chat would not fit. Ignored for "
            "non-GGUF models."
        ),
    )
    cache_ram: Optional[int] = Field(
        None,
        ge = -1,
        le = CACHE_RAM_MAX_MIB,
        description = (
            "Host memory in MiB llama-server may spend caching prompt state it "
            "has evicted from a slot (--cache-ram). Omit for the llama.cpp "
            "default (8192); 0 disables the cache and -1 lifts the limit. "
            "On MLX it sizes the prompt cache, which shares memory with the model: "
            "omit (or -1) for 15% of the GPU working set, 0 disables it. "
            "Ignored for other non-GGUF models."
        ),
    )
    tensor_parallel: bool = Field(
        False,
        description = (
            "Split the model across GPUs by tensor (--split-mode tensor) "
            "instead of by layer for GGUF models. Only affects multi-GPU "
            "setups, where it can make generation significantly faster. "
            "No effect on a single GPU. Ignored for non-GGUF models."
        ),
    )
    disable_vision: bool = Field(
        False,
        description = (
            "Load a vision-capable GGUF without its multimodal projector, as a "
            "text-only model. Frees the VRAM the projector would hold, at the cost "
            "of image input, which is off for the session; text generation is "
            "unaffected. On MLX, stops image input and frees the vision weights "
            "(an adapter or audio-input model keeps them). Ignored for models with no "
            "vision input, and for other non-GGUF models."
        ),
    )
    engram_precision: Optional[str] = Field(
        None,
        max_length = 32,
        pattern = r"^[A-Za-z0-9_]*$",
        description = (
            "Load a Hub GGUF quant with the repo's standalone Engram table of this "
            "precision (engram/*-engram-<PRECISION>.gguf_file, e.g. 'Q8_0') in place "
            "of the table the quant ships with. The table is downloaded on first use; "
            "the quant's own table shard is then not needed. None or empty keeps the "
            "quant's table. A precision the repo does not publish is an error."
        ),
    )
    audio_device: Optional[Literal["auto", "cpu", "gpu"]] = Field(
        None,
        description = (
            "Native audio (TTS / music) models only: where to hold the weights. "
            "'cpu' keeps them in CPU RAM rather than the GPU -- slower generation, "
            "but it leaves VRAM for other models and runs checkpoints too large for "
            "the card. 'gpu' prefers the accelerator; 'auto' (default) detects. "
            "Ignored for every non-audio model, and for GGUF audio: llama.cpp "
            "placement comes from gpu_memory_mode and gpu_layers, which are decided "
            "before anything can know a GGUF is audio. Send gpu_memory_mode='manual' "
            "with gpu_layers=0 and speculative_type='off' to hold a GGUF TTS in RAM."
        ),
    )
    gpu_memory_mode: Literal["auto", "manual"] = Field(
        "auto",
        description = (
            "GPU memory strategy for GGUF models. 'auto' (default): Unsloth "
            "selects GPUs and caps context to fit VRAM. 'manual': you own the "
            "offload. Leave gpu_layers at -1 (Auto) to hand memory management to "
            "llama.cpp's --fit (no device masking, no context auto-reduce, no "
            "gpu-layer/tensor-split planning), which uses every GPU; with one GPU, or "
            "one picked, such a load is planned as 'auto'. Set gpu_layers >= 0 to pin "
            "layers and n_cpu_moe yourself (--fit off), with tensor_parallel still "
            "applying (split by free VRAM unless tensor_split is set, no planner). "
            "Ignored for non-GGUF."
        ),
    )
    gpu_layers: int = Field(
        -1,
        ge = -1,
        description = (
            "Manual mode only: number of layers to offload to the GPU "
            "(--gpu-layers, with --fit off). A value >= the model's layer count "
            "offloads all of them. -1 = Auto: hand layer + context sizing to "
            "llama.cpp's --fit, or with one GPU plan as gpu_memory_mode 'auto'. "
            "Ignored unless gpu_memory_mode is 'manual'."
        ),
    )
    cpu_fallback: bool = Field(
        False,
        description = (
            "Replay a previously recovered automatic Vulkan load in its managed CPU-only "
            "runtime. Used when restoring that model after a failed switch."
        ),
    )
    n_cpu_moe: int = Field(
        0,
        ge = 0,
        description = (
            "Manual mode only: keep the first N MoE expert layers on the CPU "
            "(--n-cpu-moe) to save VRAM on MoE models. 0 = none, N = number of "
            "MoE layers offloaded (the backend offsets past any leading dense "
            "layers). Ignored unless gpu_memory_mode is 'manual' with gpu_layers >= 0."
        ),
    )
    tensor_split: Optional[List[float]] = Field(
        None,
        description = (
            "Relative share of the model per GPU (--tensor-split), in the order of "
            "the GPUs in use, e.g. [2, 1] for 2:1. Omit it to let llama.cpp use its "
            "default, which splits by free VRAM. Values are relative, so [1, 1] "
            "forces an even split and [3, 1] and [75, 25] mean the same thing. "
            "In manual mode (gpu_layers >= 0) the list is passed through as-is. In "
            "auto mode it applies only with tensor_parallel, and only when the "
            "placement planner did not size the split itself; a ratio that does not "
            "fit the planner's per-GPU budget is dropped rather than forwarded. "
            "Ignored entirely when gpu_memory_mode is 'manual' with gpu_layers < 0."
        ),
    )

    @field_validator(
        "n_batch", "n_ubatch", "ctx_checkpoints", "cache_ram", "reasoning_budget", mode = "before"
    )
    @classmethod
    def _no_booleans(cls, value: Any) -> Any:
        # bool is an int, so reject it here; an Annotated BeforeValidator would leak Field bounds into OpenAPI.
        if isinstance(value, bool):
            raise ValueError("Expected a number, got a boolean.")
        return value

    @field_validator("tensor_split")
    @classmethod
    def _reject_degenerate_tensor_split(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        # Bad splits are dropped at launch but compared raw in reload dedupe (reload loop).
        if not value:
            return value
        import math

        if any((not math.isfinite(v)) or v < 0 for v in value):
            raise ValueError("tensor_split entries must be finite and non-negative")
        if sum(value) <= 0:
            raise ValueError("tensor_split must have a positive total")
        return value

    llama_extra_args: Optional[List[str]] = Field(
        None,
        description = (
            "Extra arguments forwarded verbatim to llama-server for GGUF models. "
            "One token per list entry, e.g. ['--top-k', '20', '--seed', '42']. "
            "Unsloth-managed flags (model identity, port, context length, GPU placement, "
            "auth, UI/server mode) are rejected. Ignored for non-GGUF models."
        ),
    )
    reasoning_budget: int = Field(
        -1,
        ge = -1,
        le = 2_147_483_647,
        description = "llama-server reasoning token budget (-1 = model/default behavior).",
    )
    reasoning_budget_message: str = Field(
        "",
        description = "Message emitted by llama-server when the reasoning budget is exhausted.",
    )

    @field_validator("reasoning_budget_message")
    @classmethod
    def _validate_reasoning_budget_message(cls, value: str) -> str:
        return validate_reasoning_budget_message(value)

    force_cancel_active: bool = Field(
        False,
        description = (
            "Stop chats still generating instead of refusing with 409. A load "
            "replaces the llama-server every open conversation decodes on."
        ),
    )


class UnloadRequest(BaseModel):
    """Request to unload a model"""

    model_path: str = Field(..., description = "Model identifier to unload")
    cancel_load_request_id: Optional[str] = Field(
        None,
        min_length = 1,
        max_length = 128,
        pattern = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$",
        description = ("Cancel only this in-flight load attempt; never unload a resident model"),
    )
    force_cancel_active: bool = Field(
        False,
        description = (
            "Stop chats still generating instead of refusing with 409. An "
            "unload takes away the llama-server they are decoding on."
        ),
    )
    # Unresolved handle matches no resident model and falsely reports success.
    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)


class SearchImagesLookupRequest(BaseModel):
    subjects: list[str] = Field(
        ...,
        min_length = 1,
        max_length = 5,
        description = "Specific things to fetch one picture each for.",
    )


def validate_stt_context_length(value: Any) -> int:
    """A zero selects Auto; fixed lengths are multiples of 256, since llama-server pads n_ctx to that."""
    if type(value) is not int or (value != 0 and not (1024 <= value <= 65536 and value % 256 == 0)):
        raise ValueError(
            "Voice context length must be 0 (Auto) or a multiple of 256 from 1024 to 65536."
        )
    return value


class SttContextSettings(BaseModel):
    context_length: int = Field(
        0,
        ge = 0,
        le = 65536,
        description = (
            "Qwen3-ASR on llama.cpp only: 0 (Auto) sizes context for the recording; "
            "a multiple of 256 from 1024 to 65536 fixes the context limit. Ignored by other STT engines."
        ),
    )

    _validate_context_length = field_validator("context_length", mode = "before")(
        validate_stt_context_length
    )


class TranscribeRequest(SttContextSettings):
    """Speech-to-text request for the dictation STT sidecar."""

    audio: str = Field(..., description = "Base64-encoded audio (any common format)")
    model: Optional[str] = Field(None, description = "STT model id; defaults server-side")
    language: Optional[str] = Field(None, description = "BCP-47 language, or 'auto'/None to detect")
    fast: bool = Field(
        False,
        description = "Use low-latency single-candidate decoding for dictation",
    )
    engine: Optional[str] = Field(
        None,
        description = "STT engine: 'transformers', 'gguf' (whisper.cpp), 'mtmd' (llama.cpp) "
        "or 'audiocpp' (audio.cpp); without one, the engine that has the model on the disk",
    )
    device: Optional[Literal["auto", "cpu", "gpu"]] = Field(
        None,
        description = (
            "Where to hold the model: 'cpu' keeps it in CPU RAM, 'gpu' prefers the "
            "accelerator, 'auto' (default) detects. Applies when this request has to "
            "load the model; a resident model on another device is reloaded to honour it."
        ),
    )


class SttLoadRequest(SttContextSettings):
    """Warm the STT sidecar with a model without transcribing."""

    model: Optional[str] = Field(None, description = "STT model id; defaults server-side")
    engine: Optional[str] = Field(
        None,
        description = "STT engine: 'transformers', 'gguf' (whisper.cpp), 'mtmd' (llama.cpp) "
        "or 'audiocpp' (audio.cpp); without one, the engine that has the model on the disk",
    )
    device: Optional[Literal["auto", "cpu", "gpu"]] = Field(
        None,
        description = (
            "Where to hold the model: 'cpu' keeps it in CPU RAM rather than the GPU, "
            "'gpu' prefers the accelerator, 'auto' (default) detects."
        ),
    )
    gguf_variant: Optional[str] = Field(
        None,
        description = (
            "Variant of an audio GGUF dictation model (engine 'audiocpp'): a quant or a named "
            "sub-variant such as 'tiny'. Omitted picks the model's default."
        ),
    )
    download_id: Optional[str] = Field(
        None,
        description = "Opaque identity of the download attempt being cancelled",
    )

    @model_validator(mode = "after")
    def _fold_audio_gguf_variant(self):
        # The audio.cpp sidecar takes ``id:variant``, so every route must build the same string.
        engine = (self.engine or "").strip().lower()
        model = (self.model or "").strip()
        variant = (self.gguf_variant or "").strip()
        if (
            variant
            and model
            and ":" not in model
            and (
                engine in ("audiocpp", "audio_cpp", "audio.cpp")
                or model.lower().startswith(("audio-cpp/", "audiocpp-"))
            )
        ):
            self.model = f"{model}:{variant}"
        return self


class ValidateModelRequest(BaseModel):
    """Check whether an identifier resolves to a ModelConfig; does NOT load weights."""

    engine_parallelism: Literal["tensor", "pipeline", "data"] = "tensor"
    engine_precision: Literal["auto", "bf16", "fp16", "int4", "int8", "fp8"] = "auto"
    engine_kv_cache_dtype: Literal["auto", "fp8"] = Field(
        "auto",
        description = "Managed engine KV cache dtype; 'fp8' halves KV cache memory (vLLM --kv-cache-dtype).",
    )
    engine_seed: Optional[int] = Field(
        None, ge = 0, le = 2**31 - 1, description = "Managed engine seed (vLLM --seed)."
    )
    engine_gpu_memory_utilization: Optional[float] = Field(
        None,
        ge = 0.05,
        le = 0.99,
        description = "Upper bound on the share of each selected GPU the managed engine may claim "
        "(vLLM --gpu-memory-utilization). Unset lets Unsloth size it from free memory.",
    )
    engine_mtp: Literal["auto", "on", "off"] = Field(
        "auto", description = "Strata's draft layer (strata launch --mtp)."
    )
    engine_parallel_requests: Optional[int] = Field(
        None,
        ge = 1,
        le = 64,
        description = "Requests Strata answers at once (strata launch --parallel). Unset lets Strata fit it.",
    )
    engine: EngineChoice = "auto"
    model_path: str = Field(..., description = "Model identifier or local path")
    _planned_from_manual = PrivateAttr(default = False)
    # The same inventory handle the picker was shown; see `resolve_inventory_handle`.
    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)
    _strip_named_quant = model_validator(mode = "after")(strip_named_quant)
    native_path_lease: Optional[str] = Field(
        None, description = "Frontend-visible signed native path grant"
    )
    hf_token: Optional[str] = Field(None, description = "HuggingFace token for gated models")
    llama_extra_args: Optional[List[str]] = Field(
        None,
        description = (
            "Pass-through llama-server args the follow-up /load will send. Sized with, "
            "not validated here: a --ctx-size or cache override changes the memory this "
            "preflight estimates, so omitting it would approve a different command from "
            "the one that runs."
        ),
    )
    gguf_variant: Optional[str] = Field(
        None, description = "GGUF quantization variant (e.g. 'Q4_K_M')"
    )
    # Intended load settings so the coexistence check matches the follow-up /load.
    max_seq_length: int = Field(0, ge = 0, le = MAX_REQUESTABLE_CONTEXT)
    load_in_4bit: bool = Field(True)
    mlx_preserve_dtype: bool = False
    cache_type_kv: Optional[str] = Field(None)
    chat_template_override: Optional[str] = None
    tensor_parallel: bool = Field(False)
    # Follow-up /load opens no projector when set, so do not charge for one.
    disable_vision: bool = Field(False)
    gpu_ids: Optional[List[int]] = Field(None)
    # Sized with too: preflighting a CPU load would refuse one that takes no VRAM.
    audio_device: Optional[Literal["auto", "cpu", "gpu"]] = Field(
        None,
        description = (
            "Native audio placement intended for the follow-up load. 'cpu' skips "
            "the GPU-memory preflight, which that load would not use."
        ),
    )
    gpu_memory_mode: Literal["auto", "manual"] = Field(
        "auto",
        description = (
            "GGUF GPU-memory strategy intended for the follow-up load. Manual "
            "placement bypasses the training coexistence estimate: Auto layers "
            "delegate fitting to llama.cpp, while explicit layers are user-owned. With "
            "one GPU, Auto layers are planned as 'auto' and get its estimate."
        ),
    )
    gpu_layers: int = Field(
        -1,
        ge = -1,
        description = (
            "Layer count intended for the follow-up load, so the coexistence estimate "
            "sizes like /load. Only 0 changes the verdict: a zero-layer DiffusionGemma "
            "split places no layers on any device, so it cannot compete with training "
            "for VRAM. -1 (Auto) keeps the previous behaviour for callers that omit it."
        ),
    )
    tensor_split: Optional[List[float]] = Field(
        None,
        description = (
            "Per-GPU share (--tensor-split) intended for the follow-up load. Manual "
            "mode promotes an explicit -ts from llama_extra_args into this field "
            "before stripping the raw flag, so the preflight strips exactly the "
            "tokens /load strips and judges the command /load will run (#11330). "
            "No sizing here reads the ratio itself: _guard_chat_load_against_training "
            "and _estimate_gguf_required_gb budget per device, not per share."
        ),
    )
    n_parallel: Optional[int] = Field(
        None,
        ge = PARALLEL_MIN,
        le = PARALLEL_MAX,
        description = (
            "Parallel decode slots intended for the follow-up load, so the "
            "coexistence estimate sizes the KV cache like /load. Omit for the "
            "server-wide --parallel default."
        ),
    )
    n_batch: Optional[int] = Field(
        None,
        ge = BATCH_MIN,
        le = BATCH_MAX,
        description = (
            "Batch size (--batch-size) intended for the follow-up load, so the "
            "coexistence estimate sizes the compute buffer like /load."
        ),
    )
    n_ubatch: Optional[int] = Field(
        None,
        ge = BATCH_MIN,
        le = BATCH_MAX,
        description = (
            "Micro-batch size (--ubatch-size) intended for the follow-up load, "
            "so the coexistence estimate sizes the compute buffer like /load."
        ),
    )
    speculative_type: Optional[str] = Field(
        None,
        description = (
            "Speculative mode intended for the follow-up load. The estimate is "
            "mode-dependent -- the drafter it charges differs by kind, and a "
            "DSpark sidecar is ~11 GB -- so omitting it makes this preflight "
            "disagree with /load in both directions."
        ),
    )
    spec_draft_n_max: Optional[int] = Field(
        None,
        ge = 1,
        le = 16,
        description = "Draft depth intended for the follow-up load; sizes the draft KV.",
    )
    spec_draft_cache_type: Optional[str] = Field(
        None,
        description = (
            "Draft KV cache dtype intended for the follow-up load. Sent so this "
            "preflight strips the same inherited draft-cache flags /load would, "
            "and so approves the command the load actually runs. The coexistence "
            "estimate prices the drafter's weights but not its KV, so the value "
            "itself does not move the number."
        ),
    )
    ctx_checkpoints: Optional[int] = Field(
        None,
        ge = 0,
        le = CTX_CHECKPOINTS_MAX,
        description = (
            "Checkpoints (--ctx-checkpoints) intended for the follow-up load, so "
            "the coexistence estimate sizes the SWA cache like /load. Each one is "
            "a per-slot snapshot that scales with the slot's context, so a load "
            "asking for them needs materially more memory than one that does not."
        ),
    )
    reasoning_budget: int = Field(-1, ge = -1, le = 2_147_483_647)
    reasoning_budget_message: str = ""

    @field_validator("reasoning_budget_message")
    @classmethod
    def _validate_reasoning_budget_message(cls, value: str) -> str:
        return validate_reasoning_budget_message(value)

    include_context_length: bool = Field(
        False,
        description = "Also read the native context length from the local GGUF header. "
        "Opt-in so the normal load preflight doesn't pay for a cache scan it doesn't need.",
    )
    include_chat_template: bool = Field(
        False,
        description = "Also read the embedded chat template from the local GGUF header, so a "
        "native (picked / drag-drop) file's default template can be shown before it is loaded. "
        "Opt-in and, like include_context_length, a metadata-only probe that skips the training "
        "guard. Only the leased file's own embedded template is read, never sibling sidecars.",
    )

    _no_booleans = field_validator(
        "n_batch", "n_ubatch", "ctx_checkpoints", "reasoning_budget", mode = "before"
    )(LoadRequest._no_booleans.__func__)

    _reject_degenerate_tensor_split = field_validator("tensor_split")(
        LoadRequest._reject_degenerate_tensor_split.__func__
    )


class ManagedEngineOffer(BaseModel):
    """Optional engines that can run a checkpoint the Default engine cannot."""

    quantization: str = Field(..., description = "quant_method from the checkpoint's config.json")
    engines: List[EngineName] = Field(
        ..., description = "Engines this host can run, in the order to offer them"
    )
    names: Dict[str, str] = Field(
        default_factory = dict, description = "Display name of each offered engine"
    )


class TransformersUpgradeInfo(BaseModel):
    """A model architecture no installed transformers ships, but a newer release does."""

    model_type: str = Field(
        ..., description = "config.json model_type unknown to every installed transformers"
    )
    pypi_version: Optional[str] = Field(
        None, description = "Latest transformers release on PyPI at check time"
    )
    supported_in_pypi: bool = Field(
        False,
        description = "True if the latest PyPI release ships this model_type; Unsloth can "
        "install it into a persistent sidecar after user consent.",
    )
    supported_in_main: bool = Field(
        False,
        description = "True if transformers GitHub main ships this model_type; with main_version "
        "set, Unsloth can install main into the persistent sidecar after user consent.",
    )
    main_version: Optional[str] = Field(
        None, description = "transformers main __version__ (a .devN string) at check time"
    )

    @property
    def installable(self) -> bool:
        """The consent dialog can install it: the PyPI release, else transformers main."""
        return bool(
            (self.supported_in_pypi and self.pypi_version)
            or (self.supported_in_main and self.main_version)
        )


class TransformersUpgradeCheckRequest(BaseModel):
    """Ask whether loading a model needs a newer transformers than any installed overlay."""

    model_name: str = Field(
        ...,
        min_length = 1,
        max_length = 1024,
        description = "Model identifier, local path or checkpoint directory to check.",
    )
    hf_token: Optional[str] = Field(
        None, description = "HuggingFace token, so gated repos resolve their config.json"
    )
    # Cache pin: a pinned snapshot's config.json can name a different architecture.
    prefer_local_cache: bool = Field(
        False,
        description = "Inspect the cached snapshot rather than the Hub repo, when one is pinned.",
    )
    model_local_path: Optional[str] = Field(
        None,
        max_length = 4096,
        description = "Cache directory the caller selected for this model, if any.",
    )
    model_snapshot_path: Optional[str] = Field(
        None,
        max_length = 4096,
        description = "Exact snapshot the load is pinned to; takes precedence over "
        "model_local_path, as it does for the remote-code scan.",
    )
    model_snapshot_repo_id: Optional[str] = Field(
        None,
        max_length = 1024,
        description = "Repository the pinned snapshot belongs to, when it differs from model_name.",
    )
    resume_run_id: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Run this check precedes a resume of. Lets the answer say whether "
        "installing would strand that checkpoint's exact 4-bit resume.",
    )

    # This route swallows a failed lookup, so training would die at model load.
    _resolve_the_handle = field_validator(
        "model_name", "model_local_path", "model_snapshot_path", "model_snapshot_repo_id"
    )(resolve_inventory_handle)


class TransformersUpgradeCheckResponse(BaseModel):
    """Upgrade + quantization preflight for a load that does not run /validate.

    /validate answers this for a chat load as part of a much larger check (GGUF
    placement, VRAM coexistence, security review). Training needs the same two answers
    on their own, before starting a worker that would die at model load with an
    unrecognized-architecture error.
    """

    model_name: str = Field(..., description = "The identifier that was checked")
    requires_transformers_upgrade: bool = Field(
        False,
        description = "True when the architecture is unknown to every installed transformers "
        "but a newer transformers ships it; the caller should raise the install consent "
        "dialog before starting the load.",
    )
    transformers_upgrade: Optional[TransformersUpgradeInfo] = Field(
        None,
        description = "Details for the consent dialog; set only when "
        "requires_transformers_upgrade is true.",
    )
    requires_trust_remote_code: bool = Field(
        False,
        description = "Whether the repo ships code a load would run (any auto_map), so the "
        "remote-code consent applies.",
    )
    custom_code_fallback: Optional[bool] = Field(
        None,
        description = "Whether the model can load on the CURRENT transformers through its own "
        "repo code, so a declined (or unavailable) install still has a path forward. A tokenizer- "
        "or processor-only auto_map cannot build a missing architecture.",
    )
    latest_tier_active: bool = Field(
        False,
        description = "Whether the latest-transformers sidecar already routes this model.",
    )
    forces_16bit: bool = Field(
        False,
        description = "Whether a run started now would load 16-bit rather than bnb 4-bit: true "
        "when the latest sidecar already routes the model, and when an install-only upgrade "
        "would put it there. Lets the UI state the real precision before the run starts.",
    )
    sidecar_keeps_4bit: bool = Field(
        False,
        description = "Whether a load on the latest sidecar stays bnb 4-bit for this model: an "
        "architecture validated in 4-bit there, or a checkpoint already quantized with "
        "bitsandbytes. When true, installing the offered release does not switch the run to 16-bit.",
    )
    install_breaks_exact_resume: bool = Field(
        False,
        description = "Set only for a resume_run_id: installing the offered release would "
        "activate the latest sidecar, which permanently refuses that checkpoint's attested "
        "4-bit model load mode. The caller must not offer the install when the run can "
        "start without it.",
    )


class ValidateModelResponse(BaseModel):
    """Result of model validation.

    valid == True means from_identifier() succeeded and GGUF/LoRA/vision flags are available.
    """

    valid: bool = Field(..., description = "Whether the model identifier looks valid")
    message: str = Field(..., description = "Human-readable validation message")
    identifier: Optional[str] = Field(None, description = "Resolved model identifier")
    resident: bool = Field(
        False,
        description = (
            "Whether the weights this identifier names are the ones already loaded. Decided "
            "from the files, so an Ollama tag answers for whichever of its spellings loaded it."
        ),
    )
    display_name: Optional[str] = Field(None, description = "Display name derived from identifier")
    is_gguf: bool = Field(False, description = "Whether this is a GGUF model (llama.cpp)")
    is_diffusion: bool = Field(
        False, description = "Whether this is a block-diffusion model (DiffusionGemma)"
    )
    diffusion_unknown: bool = Field(
        False,
        description = "Whether the diffusion check came back inconclusive: the GGUF is not "
        "downloaded yet (or its header is unreadable) and its name does not carry the "
        "DiffusionGemma family, so is_diffusion == False here means 'not known to be "
        "diffusion', NOT 'known to be an ordinary GGUF'. Callers that choose a GPU-layer "
        "split before the load must treat this as possibly-diffusion.",
    )
    is_lora: bool = Field(False, description = "Whether this is a LoRA adapter")
    is_vision: bool = Field(False, description = "Whether this is a vision-capable model")
    requires_trust_remote_code: bool = Field(
        False,
        description = "Whether the model defaults require trust_remote_code to be enabled for loading.",
    )
    custom_code_fallback: Optional[bool] = Field(
        None,
        description = "With requires_transformers_upgrade: whether the model's own repo code can "
        "load it on the current transformers instead of installing.",
    )
    requires_security_review: bool = Field(
        False,
        description = "Whether Hugging Face's security scan flagged unsafe files (e.g. a "
        "malicious pickle), so the load is hard-blocked pending review.",
    )
    gguf_review: Optional[Dict[str, Any]] = Field(
        None,
        description = "What the GGUF file check flagged in a downloaded file, so the UI can ask before the load.",
    )
    context_length: Optional[int] = Field(
        None,
        description = "Native training context length, read from the GGUF header when the file "
        "is already downloaded locally; None for non-GGUF, gated, or not-yet-downloaded models.",
    )
    layer_count: Optional[int] = Field(
        None,
        description = "Total layer count (GGUF block_count), the manual gpu-layers ceiling, read "
        "from the header alongside context_length; None when not read.",
    )
    moe_layer_count: Optional[int] = Field(
        None,
        description = "MoE expert-layer count (the manual --n-cpu-moe ceiling), read from the GGUF "
        "header alongside context_length; 0 for dense models, None when not read.",
    )
    chat_template: Optional[str] = Field(
        None,
        description = "Embedded GGUF chat template, read from the header when include_chat_template "
        "is set (native lease-backed picks); None for non-GGUF, over-cap, or not-read templates.",
    )
    requires_transformers_upgrade: bool = Field(
        False,
        description = "True when the model's architecture is unknown to every installed "
        "transformers but a newer transformers ships it; the UI should offer the "
        "install-transformers consent dialog (a PyPI release, else transformers main).",
    )
    transformers_upgrade: Optional[TransformersUpgradeInfo] = Field(
        None,
        description = "Details for the transformers-upgrade dialog; set only when "
        "requires_transformers_upgrade is true.",
    )
    mlx_loads_base_model: Optional[str] = Field(
        None,
        description = "On an MLX host, the full-precision repo that will be downloaded and "
        "loaded in place of the requested unsloth bnb-4bit repo (or of a LoRA's bnb base), "
        "because MLX cannot read bitsandbytes weights. None when the pick loads as asked.",
    )
    managed_engine_offer: Optional[ManagedEngineOffer] = Field(
        None,
        description = "Set when the Default engine cannot run this checkpoint's quantization "
        "but an optional engine can on this host; the UI offers to load it there.",
    )


class EstimateMemoryRequest(BaseModel):
    """Settings a Load-Model panel is about to submit, priced before it submits them.

    Every field mirrors the load request it previews, so the estimate answers for the
    command that would actually run. No model is loaded and no tensor data is read: a
    GGUF is priced from its header, an MLX repo from safetensors headers and the shapes
    of a graph that is built and never evaluated.
    """

    model_path: str = Field(..., description = "Model identifier or local path")
    gguf_variant: Optional[str] = Field(
        None, description = "GGUF quantization to price (e.g. Q4_K_M); the picked variant."
    )
    engram_precision: Optional[str] = Field(
        None,
        max_length = 32,
        pattern = r"^[A-Za-z0-9_]*$",
        description = "Standalone Engram table precision to price, if selected.",
    )
    hf_token: Optional[str] = Field(None, description = "Token for gated repositories")
    native_path_lease: Optional[str] = Field(
        None,
        description = "Lease for a picked / drag-dropped .gguf, as /validate takes one.",
    )
    n_ctx: Optional[int] = Field(
        None,
        ge = 0,
        description = "Context length to price (--ctx-size). 0 or omitted prices the "
        "model's native context, which is what an Auto load asks for.",
    )
    load_in_4bit: bool = Field(
        True,
        description = "Quantize an unquantized checkpoint to 4 bits on load, as "
        "/load does by default. Priced because it is the difference between a "
        "checkpoint's shards and what those shards go resident as. A checkpoint "
        "carrying its own quantization is priced at its shards, and asking for 4 "
        "bits on top can make it unsizable, because the real load refuses that.",
    )
    cache_type_kv: Optional[str] = Field(
        None,
        description = "KV cache dtype to price. The biggest lever on this estimate at "
        "long contexts, so omitting it prices a load nobody asked for.",
    )
    n_parallel: Optional[int] = Field(
        None,
        ge = PARALLEL_MIN,
        le = PARALLEL_MAX,
        description = "Serving slots (--parallel); scales both the cache and the buffers.",
    )
    n_batch: Optional[int] = Field(None, ge = BATCH_MIN, le = BATCH_MAX)
    n_ubatch: Optional[int] = Field(None, ge = BATCH_MIN, le = BATCH_MAX)
    ctx_checkpoints: Optional[int] = Field(None, ge = 0, le = CTX_CHECKPOINTS_MAX)
    cache_ram: Optional[int] = Field(
        None,
        ge = -1,
        le = CACHE_RAM_MAX_MIB,
        description = "MLX prompt cache in MiB, as on /load; it comes out of what the context fits in.",
    )
    speculative_type: Optional[str] = Field(
        None, description = "Speculative mode; decides which drafter's weights are charged."
    )
    spec_draft_model: Optional[str] = Field(
        None,
        max_length = 1024,
        description = "MLX companion drafter intended for the follow-up load, as on /load.",
    )
    spec_draft_n_max: Optional[int] = Field(
        None,
        ge = 1,
        le = 16,
        description = "Draft depth. Sizes the drafter's rollback state, so it moves the "
        "estimate for every mode that loads a separate drafter.",
    )
    spec_draft_cache_type: Optional[str] = Field(
        None,
        description = "Draft KV cache dtype. The drafter keeps its own cache, and at a "
        "long context that is GB, not a rounding error.",
    )
    tensor_parallel: bool = Field(False, description = "Whether tensor mode is requested")
    disable_vision: bool = Field(
        False, description = "Vision off, so an image projector's bytes are not charged."
    )
    gpu_memory_mode: Optional[str] = Field(
        None, description = "'auto' or 'manual'; manual splits the weights by gpu_layers."
    )
    gpu_layers: Optional[int] = Field(
        None, ge = 0, description = "Layers pinned to the GPU under manual placement."
    )
    n_cpu_moe: Optional[int] = Field(
        None,
        ge = 0,
        description = "Expert layers held on the CPU (--n-cpu-moe). Not priced; echoed "
        "back so the panel can say the GPU figure reads high.",
    )
    selected_gpu_ids: Optional[List[int]] = Field(
        None,
        description = "GPUs the load is pinned to. Tensor mode replicates its compute "
        "buffers per device, so the pinned count changes the footprint.",
    )
    tensor_split: Optional[List[float]] = Field(
        None, description = "Relative shares in launch device order for a fixed manual layer split."
    )
    _reject_degenerate_tensor_split = field_validator("tensor_split")(
        LoadRequest._reject_degenerate_tensor_split.__func__
    )
    llama_extra_args: Optional[List[str]] = Field(
        None,
        description = "Pass-through llama-server flags. Read, not just carried: -c, "
        "-nkvo, --swa-full and the cache-type flags all move this estimate.",
    )

    load_mode: Optional[Literal["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"]] = Field(
        None,
        description = (
            "As /load's load_mode. Decides whether an oversized load on an integrated GPU "
            "is memory-mapped at launch, which leaves its lookup tables on disk."
        ),
    )

    max_seq_length: Optional[int] = Field(
        None,
        ge = 0,
        le = 1048576,
        description = "Context an MLX load would open at. Separate from n_ctx because "
        "the two backends take the length from different fields -- /load reads n_ctx "
        "for GGUF and max_seq_length for everything else -- and pricing one from the "
        "other quotes a context the load will not use.",
    )
    mlx_kv_quant: Optional[str] = Field(
        None,
        description = "MLX KV cache quantization in /load's vocabulary ('auto', '8', 'tq-4', ...). "
        "A TurboQuant choice is priced at full width, as the load fits it.",
    )
    mlx_kv_bits: Optional[int] = Field(
        None,
        description = "Superseded by mlx_kv_quant; read only when mlx_kv_quant is omitted. Not derived "
        "from cache_type_kv: that is llama.cpp's setting, it survives in the config of "
        "a model that never used it, and reading it here would quantize an estimate "
        "for a load whose cache stays full width.",
    )
    mlx_ple_offload: MlxOffload = Field(None, description = "As /load's mlx_ple_offload.")
    mlx_expert_offload: MlxOffload = Field(None, description = "As /load's mlx_expert_offload.")
    _mlx_offload_amounts = field_validator("mlx_ple_offload", "mlx_expert_offload", mode = "before")(
        _mlx_offload_amount
    )

    _no_booleans = field_validator(
        "n_batch",
        "n_ubatch",
        "ctx_checkpoints",
        "cache_ram",
        "n_ctx",
        "max_seq_length",
        mode = "before",
    )(LoadRequest._no_booleans.__func__)
    # Unresolved, the handle reads as a Hub id and the panel is told the estimate is unavailable.
    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)


class Int8PrefillAvailabilityRequest(BaseModel):
    """A model whose run settings may offer MLX int8 prefill."""

    model_path: str = Field(..., description = "Model identifier or local path")
    hf_token: Optional[str] = Field(None, description = "Token for gated repositories")

    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)


class Int8PrefillAvailabilityResponse(BaseModel):
    """Whether a load of this model could run MLX int8 prefill, judged from its downloaded files."""

    available: bool
    reason: Optional[str] = Field(
        None,
        description = "Cause when available is false: 'not_downloaded', 'unsupported_model', "
        "'unsupported_zoo', or unsloth_zoo's own reason ('nax_unavailable', "
        "'no_eligible_projections', 'probe_failed').",
    )


class AnePrefillAvailabilityRequest(BaseModel):
    """A model whose run settings may offer MLX Neural Engine prefill."""

    model_path: str = Field(..., description = "Model identifier or local path")
    hf_token: Optional[str] = Field(None, description = "Token for gated repositories")

    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)


class AnePrefillAvailabilityResponse(BaseModel):
    """Whether a load of this model could run MLX Neural Engine prefill, judged from its downloaded files."""

    available: bool
    reason: Optional[str] = Field(
        None,
        description = "Cause when available is false: 'not_downloaded', 'unsupported_model', "
        "'unsupported_zoo', 'probe_failed', or unsloth_zoo's own reason ('no_neural_engine', "
        "'no_eligible_mlps').",
    )


class FastVerifyAvailabilityRequest(BaseModel):
    """A model whose run settings may offer MLX Fast Verify."""

    model_path: str = Field(..., description = "Model identifier or local path")
    hf_token: Optional[str] = Field(None, description = "Token for gated repositories")

    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)


class FastVerifyAvailabilityResponse(BaseModel):
    """Whether a load of this model could run MLX Fast Verify, judged from its downloaded files."""

    available: bool
    reason: Optional[str] = Field(
        None,
        description = "Cause when available is false: 'not_downloaded', 'unsupported_model', "
        "'unsupported_zoo', or unsloth_zoo's own reason ('no_lane_kernel', "
        "'no_eligible_projections', 'probe_failed').",
    )


class MlxDraftersRequest(BaseModel):
    model_path: str = Field(..., description = "Model identifier or local path of the target")

    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)


class MlxDrafter(BaseModel):
    repo_id: str = Field(..., description = "Cached Hugging Face repo, usable as spec_draft_model")
    kind: str = Field(..., description = "'mtp', 'dflash', 'dspark' or 'eagle3'")
    named: bool = Field(
        True,
        description = "Whether the repo is named for this model. False: it fits the model's "
        "architecture only (another generation or a fine-tune), so Auto does not use it.",
    )


class MlxDraftersResponse(BaseModel):
    """Cached drafters an MLX load of the target could name: those named for it first, in Auto's order."""

    drafters: list[MlxDrafter] = Field(default_factory = list)


class MlxOffloadEstimate(BaseModel):
    """What an MLX load reads from disk instead of holding in memory, "auto" decided."""

    ple: Optional[float] = Field(
        None, description = "Fraction of the PLE tables read from disk; null for none"
    )
    experts: Optional[float] = Field(
        None, description = "Fraction of the routed experts read from disk; null for none"
    )
    offloadable: list[Literal["ple", "experts"]] = Field(
        default_factory = list, description = "What the load can read from disk at all"
    )


GpuSplitBasis = Literal["free_memory", "tensor_split"]


class GpuLayerEstimate(BaseModel):
    """Target model tensors and live cache for one card in a manual layer split."""

    gpu_id: int
    layer_count: int = Field(description = "Number of transformer blocks on this GPU.")
    output_layer: bool = Field(description = "Whether the output layer is on this GPU.")
    weights_bytes: int
    cache_bytes: Optional[int] = Field(
        description = "Resident KV and recurrent state, or null if their placement is unknown."
    )


class EstimateMemoryResponse(BaseModel):
    """Itemized memory an inference load would occupy, or why it could not be sized."""

    available: bool = Field(..., description = "Whether a breakdown could be produced at all.")
    reason: Optional[str] = Field(
        None,
        description = "Cause when available is false: 'not_gguf', 'not_downloaded', "
        "'unsupported_source' or 'unsizable'.",
    )
    weights_bytes: int = Field(
        0,
        description = "Resident weights, projector and drafter. The size of the files "
        "for a GGUF load; for MLX, what those files go resident AS, which is smaller "
        "wherever the load casts or quantizes them.",
    )
    kv_bytes: int = Field(0, description = "KV cache at the requested context and slots")
    kv_checkpoint_bytes: int = Field(
        0,
        description = "Context checkpoints in host RAM: included in kv_bytes and total_bytes, "
        "excluded from gpu_bytes.",
    )
    compute_bytes: int = Field(0, description = "Compute / graph buffers, flat plus context-linear")
    drafter_runtime_bytes: int = Field(
        0,
        description = "A separate drafter's own KV cache and rollback state, on top of "
        "its file in weights_bytes. Included in total_bytes, and in gpu_bytes unless the "
        "drafter is CPU-pinned. Reported separately so the itemization accounts for it.",
    )
    drafter_runtime_gpu_bytes: int = Field(
        0,
        description = "The share of drafter_runtime_bytes that lands on the GPU. Not a "
        "placement flag, because the term is not placed as one piece: under MTP the "
        "target-side verification state follows the TARGET cache (so --no-kv-offload "
        "moves it) while the draft cache follows the drafter (so --spec-draft-ngl 0 "
        "moves that instead), and the two can go different ways in the same load.",
    )
    projector_runtime_bytes: int = Field(
        0,
        description = "The vision encoder's buffers, about 0.4x the projector file on top "
        "of it. Included in total_bytes, and in gpu_bytes unless --no-mmproj-offload "
        "keeps the projector in host RAM.",
    )
    drafter_kv_unsized: bool = Field(
        False,
        description = "True when a drafter is charged whose cache could not be sized: "
        "--spec-draft-hf names a repository whose header is not on this disk. Its weights "
        "are in weights_bytes but its context-scaled cache is missing, so total_bytes is a "
        "lower bound.",
    )
    adapters_unsized: bool = Field(
        False,
        description = "True when a pass-through --lora / --lora-scaled / --control-vector / "
        "--control-vector-scaled names a file that could not be stat'd. llama.cpp loads every "
        "one of them into resident tensors on top of the base model, so those bytes are "
        "missing from total_bytes and it is a lower bound.",
    )
    total_bytes: int = Field(0, description = "Weights + KV + compute, wherever they land")
    gpu_bytes: int = Field(
        0, description = "The share of total_bytes that lands on the GPU under this offload"
    )
    per_gpu: Optional[list[GpuLayerEstimate]] = Field(
        None,
        description = "Target weights and live cache by GPU when layer placement can be estimated.",
    )
    per_gpu_basis: Optional[GpuSplitBasis] = Field(
        None, description = "Whether this split uses a free-memory snapshot or an explicit ratio."
    )
    kv_estimable: bool = Field(
        True,
        description = "False when the GGUF header lacks the attention dims needed to "
        "size the cache. kv_bytes is then 0 meaning UNKNOWN and total_bytes is a lower "
        "bound; rendering it as a confident total is what this flag exists to prevent.",
    )
    kv_on_gpu: bool = Field(
        True, description = "False under --no-kv-offload, which moves the cache to host RAM"
    )
    n_ctx: int = Field(0, description = "Context length the estimate actually priced")
    context_fitted: Optional[int] = Field(
        None,
        description = "The window MLX would fit to this machine's memory for a load that "
        "names no Context Length, which is then what n_ctx prices. Null when the load names "
        "one, when the machine holds the model's own window, or when the footprint of the "
        "load cannot be described.",
    )
    context_is_pinned: bool = Field(
        True,
        description = "False only when the loader will shrink n_ctx to fit, so the "
        "context-linear share of gpu_bytes is an upper bound rather than a reservation.",
    )
    gpu_floor_bytes: Optional[int] = Field(
        None,
        description = "gpu_bytes at the shortest context the loader's fit settles for; "
        "past it the launch offloads layers instead. Set only when context_is_pinned is false.",
    )
    floor_can_offload: bool = Field(
        False,
        description = "Whether a load still over the card at the floor moves layers to the "
        "CPU. False when the layer count is fixed or the fitter is off, where it may fail.",
    )
    cache_type_kv: Optional[str] = Field(
        None, description = "KV dtype the estimate priced, after flags and fallbacks resolve"
    )
    n_parallel: int = Field(1, description = "Slots the estimate priced, after the launch clamps")
    layer_count: Optional[int] = Field(None, description = "GGUF block_count, when readable")
    gpu_layers: Optional[int] = Field(
        None, description = "Layers charged to the GPU; null under automatic placement"
    )
    moe_offload_unmodelled: bool = Field(
        False,
        description = "True when a tensor override (-ot, --n-cpu-moe) could not be placed: "
        "no readable tensor table, or a pattern Python cannot read. The GPU figure may be off.",
    )
    lookup_table_bytes: int = Field(
        0,
        description = "Lookup-only tables (per-layer embeddings / Engram) in the model "
        "file. Never in gpu_bytes; excluded from weights_bytes and total_bytes when "
        "lookup_table_on_disk is true.",
    )
    lookup_table_on_disk: bool = Field(
        False,
        description = "True when llama.cpp streams those tables from disk (its default "
        "lazy mode), so only the rows in use are paged in.",
    )
    mlx_offload: Optional[MlxOffloadEstimate] = Field(
        None,
        description = "MLX: what the load reads from disk instead of memory, priced in "
        "weights_bytes; null when not MLX.",
    )


class MemoryEstimate(BaseModel):
    """The canonical answer to "what would this load occupy".

    Unsloth grew two routes that answer this -- ``POST /inference/estimate-memory``
    for the Load Model panel and ``GET /models/kv-cache-estimate`` for the Hub
    memory bar. They share the ``_gguf_memory_breakdown`` planner, so their
    arithmetic already agrees; this is the shared CONTRACT, so their vocabulary
    agrees too. Both legacy routes are projections of this model and keep their
    own shapes exactly.

    The one thing this model deliberately does not have is a field called
    ``weights_bytes``. That name means different things on the two legacy routes
    -- every resident file on one, the quant file alone on the other -- and it is
    the same type on both, so nothing catches a caller reading the wrong one.
    It is replaced here by two fields that each say which they are, and it is
    absent rather than redefined so that no future reader can pick it up and
    guess. See ``core/inference/memory_contract.py`` for the projections.
    """

    available: bool = Field(..., description = "Whether a breakdown could be produced at all.")
    reason: Optional[str] = Field(
        None,
        description = "Cause when available is false: 'not_gguf', 'not_downloaded', "
        "'unsupported_source' or 'unsizable'.",
    )

    quant_file_bytes: int = Field(
        0,
        description = "The selected GGUF quant file ALONE, as it sits on disk. This is "
        "the figure a download size or a weights segment should be drawn from, because "
        "it is the number the user already saw beside the model.",
    )
    resident_files_bytes: int = Field(
        0,
        description = "Every file this launch makes resident: the quant file PLUS "
        "whichever projector and drafter it opens. Always >= quant_file_bytes. This is "
        "the figure an itemized footprint should be drawn from.",
    )

    kv_bytes: int = Field(0, description = "KV cache at the requested context and slots")
    kv_checkpoint_bytes: int = Field(
        0, description = "The host-RAM part of kv_bytes: per-slot context checkpoints"
    )
    compute_bytes: int = Field(0, description = "Compute / graph buffers, flat plus context-linear")
    drafter_runtime_bytes: int = Field(
        0, description = "A separate drafter's own KV cache and rollback state"
    )
    drafter_runtime_gpu_bytes: int = Field(
        0, description = "The share of drafter_runtime_bytes that lands on the GPU"
    )
    projector_runtime_bytes: int = Field(
        0, description = "The vision encoder's buffers, on top of the projector file"
    )
    drafter_kv_unsized: bool = Field(
        False, description = "A charged drafter's cache could not be sized, so totals are a floor"
    )
    adapters_unsized: bool = Field(
        False, description = "A pass-through adapter could not be stat'd, so totals are a floor"
    )

    total_bytes: int = Field(0, description = "Weights + KV + compute, wherever they land")
    gpu_bytes: Optional[int] = Field(
        None,
        description = "The share of total_bytes that lands on the GPU. Optional because "
        "None and 0 are DIFFERENT answers here: None is 'the planner did not run', while "
        "0 is 'this launch puts nothing on the card', which inherited placement such as "
        "LLAMA_ARG_DEVICE=none really does produce. Collapsing the two sends a caller "
        "back to summing segments and drawing VRAM pressure for a load that touches no "
        "card at all.",
    )
    per_gpu: Optional[list[GpuLayerEstimate]] = None
    per_gpu_basis: Optional[GpuSplitBasis] = None
    gpu_floor_bytes: Optional[int] = Field(
        None,
        description = "gpu_bytes at the shortest context the route prices: the Hub's 256, "
        "which leaves what no context reduction frees (drafter weights, flat compute "
        "buffers, recurrent rollback state), and the Load Model panel's loader fit floor, "
        "past which the launch offloads layers instead. None when it was not computed.",
    )
    floor_can_offload: bool = Field(
        False,
        description = "Whether a load still over the card at the floor moves layers to the "
        "CPU rather than keep a placement llama.cpp's fitter refuses to change.",
    )

    kv_estimable: bool = Field(True, description = "False when the header could not size the cache")
    kv_on_gpu: bool = Field(True, description = "Whether the target cache sits on the GPU")
    n_ctx: int = Field(0, description = "Context length the estimate actually priced")
    native_context: Optional[int] = Field(
        None, description = "The model's own trained context length, when readable"
    )
    cache_type_kv: Optional[str] = Field(
        None,
        description = (
            "KV cache width the estimate priced, in the vocabulary of whichever backend "
            "would load it: llama.cpp spellings such as f16 or q8_0 for a GGUF load, and "
            "a dtype abbreviation or an N-bit width for an MLX one. An MLX cache whose "
            "entries do not all end up at one width names each of them, the one carrying "
            "the most of the cache first, as in bf16/4-bit"
        ),
    )
    n_parallel: int = Field(1, description = "Slots the estimate priced, after the launch clamps")
    layer_count: Optional[int] = Field(None, description = "GGUF block_count, when readable")
    gpu_layers: Optional[int] = Field(None, description = "Layers placed on the GPU, when known")
    moe_offload_unmodelled: bool = Field(
        False, description = "A tensor override could not be placed, so the GPU figure may be off"
    )
    lookup_table_bytes: int = Field(
        0, description = "Lookup-only tables in the model file, never charged to the GPU"
    )
    lookup_table_on_disk: bool = Field(
        False, description = "Those tables are streamed from disk, not resident"
    )
    mlx_offload: Optional[MlxOffloadEstimate] = Field(
        None, description = "MLX: what the load reads from disk; null when not MLX"
    )
    context_fitted: Optional[int] = Field(
        None,
        description = "The window MLX would fit to this machine's memory for a load that "
        "names no Context Length, and which n_ctx then prices. Null wherever the served "
        "window was not chosen for this machine.",
    )
    context_is_pinned: bool = Field(
        True,
        description = "False only when the loader is free to shrink the context. A caller "
        "that softens its verdict for an auto-fitted row has to stop softening here.",
    )
    inherited_device_pin: bool = Field(
        False,
        description = "An inherited LLAMA_ARG_DEVICE confines the launch to the cards it "
        "names, so a budget aggregated over the visible inventory describes a pool the "
        "launch will not open.",
    )
    spec_unpriced: bool = Field(
        False, description = "A speculative term was charged that could not be sized"
    )


class InstallLatestTransformersRequest(BaseModel):
    """Consented request to install the latest transformers release into a sidecar."""

    version: str = Field(
        ...,
        min_length = 1,
        max_length = 64,
        description = "Exact transformers version to install; must match the current "
        "latest PyPI release reported by /validate.",
    )
    force_cancel_active: bool = Field(
        False,
        description = (
            "Stop chats still generating instead of refusing with 409. The install "
            "is a step of the model swap that raised the same prompt, so a client "
            "that already got consent for that swap can carry it through here."
        ),
    )
    auto: bool = Field(
        False,
        description = (
            "Install without the user's confirmation. Allowed only for the current PyPI "
            "release whose package scan is clean; anything else answers requires_consent "
            "and installs nothing."
        ),
    )


class InstallLatestTransformersResponse(BaseModel):
    """Result of the consented latest-transformers sidecar install."""

    success: bool = Field(..., description = "Whether the sidecar was provisioned")
    version: str = Field(..., description = "The requested transformers version")
    message: str = Field(..., description = "Human-readable result")
    model_unloaded: bool = Field(
        False,
        description = "Whether the active chat model was unloaded before the swap "
        "(reported even on failure, so the client can restore its state)",
    )
    latest_version: Optional[str] = Field(
        None,
        description = "On a version-mismatch failure: the release that superseded "
        "the requested one, so the client can retry with it",
    )
    latest_main_version: Optional[str] = Field(
        None, description = "On a version-mismatch failure: transformers main's current version"
    )
    requires_consent: bool = Field(
        False,
        description = "An automatic install was not attempted; ask the user (message says why)",
    )
    scan_status: Optional[str] = Field(
        None,
        description = "Package scan verdict for a PyPI install: clean, review or flagged "
        "(flagged installs are refused)",
    )


class GenerateRequest(BaseModel):
    """Request for text generation (legacy /generate/stream endpoint)"""

    messages: List[dict] = Field(..., description = "Chat messages in OpenAI format")
    system_prompt: str = Field("", description = "System prompt")
    temperature: float = Field(0.6, ge = 0.0, le = 2.0, description = "Sampling temperature")
    top_p: float = Field(0.95, ge = 0.0, le = 1.0, description = "Top-p sampling")
    top_k: int = Field(20, ge = -1, le = 100, description = "Top-k sampling")
    min_p: float = Field(0.0, ge = 0.0, le = 1.0, description = "Min-p sampling")
    max_new_tokens: int = Field(2048, ge = 1, le = 4096, description = "Maximum tokens to generate")
    repetition_penalty: float = Field(1.0, ge = 1.0, le = 2.0, description = "Repetition penalty")
    presence_penalty: float = Field(0.0, ge = 0.0, le = 2.0, description = "Presence penalty")
    image_base64: Optional[str] = Field(None, description = "Base64 encoded image for vision models")


class MlxOffloadPart(BaseModel):
    applied: Optional[float] = Field(None, description = "Fraction read from disk; null for none")
    requested: Optional[Union[str, float]] = Field(None, description = "As the load asked for it")
    reason: Optional[str] = Field(None, description = "Why a requested offload is not applied")


class MlxOffloadStatus(BaseModel):
    """The PLE tables and routed experts an MLX load reads from disk instead of memory."""

    ple: MlxOffloadPart
    experts: MlxOffloadPart
    disk_bytes: Optional[int] = Field(
        None, description = "Weight bytes the loaded model reads from the checkpoint on demand"
    )


class _InferenceRuntimeFields(BaseModel):
    """Runtime fields shared by load and status responses."""

    gguf_lora: Optional[str] = Field(
        None,
        description = "File name of the LoRA adapter GGUF llama.cpp applies on top of the "
        "loaded base GGUF (llama-server --lora), or null when the GGUF runs alone.",
    )
    engine_parallelism: Literal["tensor", "pipeline", "data"] = "tensor"
    engine_precision: Literal["auto", "bf16", "fp16", "int4", "int8", "fp8"] = "auto"
    engine_kv_cache_dtype: Literal["auto", "fp8"] = "auto"
    engine_seed: Optional[int] = None
    engine_gpu_memory_utilization: Optional[float] = None
    engine_mtp: Literal["auto", "on", "off"] = "auto"
    engine_parallel_requests: Optional[int] = None
    engine: EngineChoice = Field(
        "auto",
        description = "Active inference engine. 'auto' denotes Unsloth's default backend; "
        "'vllm' and 'sglang' denote optional managed engines.",
    )

    is_vision: bool = Field(False, description = "Whether model is a vision model")
    is_diffusion: bool = Field(
        False, description = "Whether model is a block-diffusion model (DiffusionGemma)"
    )
    diffusion_requested_ngl: Optional[int] = Field(
        None,
        description = "GPU-layer count the diffusion runner was ASKED for, when that differs "
        "from what it applied: an unsloth_zoo shim without --ngl drops the split and runs "
        "Auto, so gpu_layers reports -1 while this reports the standing request. None for "
        "non-diffusion models and whenever the ask and the applied split agree.",
    )
    is_audio: bool = Field(False, description = "Whether model is a TTS audio model")
    audio_type: Optional[str] = Field(
        None,
        description = "Audio codec or native generation architecture.",
    )
    has_audio_input: bool = Field(False, description = "Whether model accepts audio input (ASR)")
    speaks: bool = Field(
        False, description = "Whether model can answer a spoken question in its own voice"
    )
    chat_audio: bool = Field(False, description = "Whether an MLX model hears clips in its chat")
    audio_family: Optional[str] = Field(
        None, description = "Loader family of an audio GGUF model (e.g. kokoro_tts, minimax_music3)."
    )
    audio_options: Optional[List[Dict[str, Any]]] = Field(
        None,
        description = (
            "Request options an audio GGUF model accepts: {name, type (bool|int|float|string|enum), "
            "description, default, min, max, values, required}. Send chosen values as audio_options."
        ),
    )
    audio_workflows: Optional[List[str]] = Field(
        None,
        description = (
            "Audio page workflows (speak, clone, music, transcribe) the loaded model serves; [] "
            "for a model that is not an audio model. Derived from is_audio and audio_type when "
            "not given."
        ),
    )
    audio_tools: Optional[List[str]] = Field(
        None,
        description = (
            "Audio page tools (speak, clone, design, edit, convert, music, sounds, separate, clean) "
            "the loaded audio.cpp model runs; None for other engines, whose workflows name them."
        ),
    )
    audio_reference_text: Optional[Literal["required", "optional", "unused"]] = Field(
        None,
        description = (
            "For a model that clones: whether a request needs the reference clip's transcript. "
            "None for a model that does not clone."
        ),
    )
    audio_required_inputs: Optional[List[str]] = Field(
        None,
        description = (
            "Request fields the model refuses to run without (Maya1: ['instruct'], a voice "
            "description sent as instructions)."
        ),
    )
    audio_request_inputs: Optional[List[str]] = Field(
        None,
        description = "instruct/instruction/language fields a strict audio.cpp model reads, else None.",
    )
    audio_device_fallback: Optional[Literal["cpu"]] = Field(
        None,
        description = "'cpu' when the audio.cpp model could not start on the GPU and runs on the CPU.",
    )
    audio_music: Optional[Dict[str, Any]] = Field(
        None,
        description = (
            "Music studio capabilities of an audio.cpp music model: {modes: [{id: song|sfx|edit, "
            "...}]} with lyrics, description, instrumental, section_case, duration and "
            "variations for song and sfx, and actions, max_ranges and max_source_s for edit. "
            "None for a model the Music studio does not drive (and native MiniMax)."
        ),
    )
    audio_options_by_workflow: Optional[Dict[str, List[Dict[str, Any]]]] = Field(
        None, description = "Options per Audio workflow where they differ from audio_options."
    )
    audio_workflow_tasks: Optional[Dict[str, str]] = Field(
        None, description = "audio.cpp server task per workflow, e.g. {'convert:singing': 'svc'}."
    )
    audio_server_task: Optional[str] = Field(
        None, description = "audio.cpp server task the running server was started with."
    )
    audio_separation: Optional[Dict[str, Any]] = Field(
        None,
        description = "What the model does on Separate: goal (stems, speakers, voice, restore) "
        "and the id of its one output when it filters a recording; None when it does not separate.",
    )
    audio_convert: Optional[Dict[str, Any]] = Field(
        None, description = "What the model offers on Convert; None when it does not convert."
    )
    audio_convert_route: Optional[str] = Field(
        None, description = "Seed-VC route the running server was started with."
    )
    audio_clone: Optional[Dict[str, Any]] = Field(
        None,
        description = "Clone rules (transcript, emotion clip, voice description); None when it does not clone.",
    )

    @model_validator(mode = "after")
    def derive_audio_workflows(self):
        if self.audio_workflows is None:
            self.audio_workflows = status_audio_workflows(self.is_audio, self.audio_type)
        return self

    has_video_input: bool = Field(
        False,
        description = (
            "Whether llama-server accepts video input for this model, from its /props "
            "modalities. False unless the mmproj, the build and ffmpeg all support it."
        ),
    )
    requires_trust_remote_code: bool = Field(
        False,
        description = "Whether the model defaults require trust_remote_code to be enabled for loading.",
    )
    context_length: Optional[int] = Field(
        None, description = "Runtime context length in tokens for the loaded model"
    )
    npu_context_fit: Optional[int] = Field(
        None,
        description = "Token window estimated to fit free RAM at NPU load time, before the Auto minimum.",
    )
    max_context_length: Optional[int] = Field(
        None,
        description = (
            "The ceiling to show for this model: llama.cpp estimates what the machine can "
            "hold, while MLX reports the model's own window. Neither reserves memory, and "
            "an explicit request above it is still honored."
        ),
    )
    native_context_length: Optional[int] = Field(
        None,
        description = "Model's native context length, from GGUF metadata or the MLX model config",
    )
    context_length_enforced: Optional[bool] = Field(
        None,
        description = (
            "Whether context_length bounds the runtime's KV cache for a reply decoded on "
            "its own. True confirmed, false confirmed unbounded, null the backend does not "
            "answer. MLX builds a cache to check, since a model with its own make_cache "
            "ignores the requested size. Replies decoded together are answered for by "
            "context_unbounded_when_batched, not by this."
        ),
    )
    context_unbounded_when_batched: bool = Field(
        False,
        description = (
            "Whether replies this load decodes together escape the window this reports. "
            "mlx-vlm's batch generator takes no window control, so a vision load able to "
            "run either batch reports true; everything else, llama.cpp included, reports "
            "false. Which batch a given reply gets is a per-request question this cannot "
            "settle, so it errs towards not promising a window. Both fields describe the "
            "load as it was loaded and neither changes afterwards, so a client combines "
            "them with parallel_slots to decide what to tell a user: a load reporting true "
            "and more than one slot cannot promise a window. That is the load's answer, not "
            "the reply's -- a load whose release keeps no batch open decodes a plain chat "
            "bounded while still reporting true -- so read it as the weaker claim it is."
        ),
    )
    context_length_fitted: Optional[int] = Field(
        None,
        description = (
            "The window MLX fitted to this machine's memory, where that is shorter than the "
            "model's own and no Context Length was requested. Null means context_length was not "
            "chosen for this machine: a pin, or the model's own window."
        ),
    )
    mlx_context_budget: Optional[int] = Field(
        None,
        description = (
            "Token limit enforced per request rather than by the KV cache, set where a "
            "requested cache width took the cache and context_length could not bound it. "
            "A request over it is refused; null where context_length bounds the cache itself."
        ),
    )
    supports_reasoning: bool = Field(
        False,
        description = "Whether model supports thinking/reasoning mode (enable_thinking or reasoning_effort)",
    )
    reasoning_style: Literal["enable_thinking", "reasoning_effort", "enable_thinking_effort"] = (
        Field(
            "enable_thinking",
            description = "Reasoning control style: 'enable_thinking' (boolean), 'reasoning_effort' (low|medium|high), or 'enable_thinking_effort' (on/off gate plus an effort level, e.g. GLM-5.2 high|max)",
        )
    )
    reasoning_effort_levels: List[str] = Field(
        default_factory = list,
        description = "Discrete reasoning_effort levels the template offers when reasoning_style is 'enable_thinking_effort' (e.g. ['high', 'max']); empty otherwise",
    )
    reasoning_always_on: bool = Field(
        False,
        description = "Whether reasoning is always on (hardcoded <think> tags, not toggleable)",
    )
    reasoning_budget: int = Field(-1, description = "Effective llama-server reasoning token budget.")
    reasoning_budget_message: str = Field(
        "", description = "Effective llama-server reasoning-budget exhaustion message."
    )
    # Echoes the request: the effective values fold in env, so comparing against them reloads forever.
    requested_reasoning_budget: int = Field(
        -1, description = "Reasoning token budget this load requested, before the environment."
    )
    requested_reasoning_budget_message: str = Field(
        "", description = "Reasoning-budget message this load requested, before the environment."
    )
    reasoning_budget_without_reload: bool = Field(
        False,
        description = "Whether a load changing only the reasoning budget or its message keeps "
        "the loaded model.",
    )
    supports_preserve_thinking: bool = Field(
        False,
        description = "Whether the template understands the optional preserve_thinking kwarg",
    )
    preserve_thinking_default: bool = Field(
        False,
        description = "Default preserve_thinking value resolved for the active chat template",
    )
    reasoning_effort_default: Optional[str] = Field(
        None,
        description = "Default reasoning_effort level for the active model family, when it has one",
    )
    supports_tools: bool = Field(
        False,
        description = "Whether model supports tool calling (web search, etc.)",
    )
    cache_type_kv: Optional[str] = Field(
        None,
        description = (
            "KV cache data type for K and V "
            "(e.g. 'f16', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1', 'iq4_nl', 'f32') "
            "as requested; None when the load left it to Auto, even if Auto stepped it down "
            "(see effective_cache_type_kv)"
        ),
    )
    effective_cache_type_kv: Optional[str] = Field(
        None,
        description = (
            "KV cache data type the running llama-server was launched with for K and V: "
            "the requested one, or the q8_0 Auto stepped to so the context fits; "
            "None when Studio passed no type (llama.cpp default or an inherited env type)"
        ),
    )
    cache_type_kv_auto_stepped: bool = Field(
        False,
        description = "Whether Auto stepped the KV cache below f16 to keep the context",
    )
    is_mlx: bool = Field(False, description = "Whether the active model is served by the MLX backend")
    is_npu: bool = Field(
        False,
        description = "Whether the active model runs on the AMD Ryzen AI NPU (FastFlowLM through Lemonade)",
    )
    npu_power_mode: Optional[str] = Field(
        None,
        description = "FastFlowLM power mode the NPU load asked for; null is FastFlowLM's default",
    )
    npu_prefill_chunk_len: Optional[int] = Field(
        None, description = "FastFlowLM prefill chunk length the NPU load used"
    )
    npu_img_pre_resize: Optional[int] = Field(
        None, description = "FastFlowLM image pre-resize level the NPU load asked for"
    )
    mlx_kv_quant: Optional[str] = Field(
        None, description = "MLX KV cache quantization actually applied, in mlx_kv_quant's vocabulary"
    )
    mlx_kv_quant_requested: Optional[str] = Field(
        None,
        description = (
            "MLX KV cache quantization the load asked for. Differs from mlx_kv_quant when the model "
            "could not honor it, which is exactly when the reason matters."
        ),
    )
    mlx_kv_bits: Optional[float] = Field(
        None, description = "mlx_kv_quant as a bare width, kept for clients reading the older field"
    )
    mlx_kv_bits_requested: Optional[float] = Field(
        None, description = "mlx_kv_quant_requested as a bare width, kept for the same reason"
    )
    chat_template_override: Optional[str] = Field(
        None,
        description = "Chat template override this model was loaded with. llama.cpp reports what it applied; MLX reports what was requested, since a refusal applies nothing and the reason accompanies it",
    )
    chat_template_override_reason: Optional[str] = Field(
        None,
        description = (
            "Why a requested chat template override was not applied: the "
            "runtime supplies the template as code, the model ships a named "
            "set rather than one template, it renders without a template, or "
            "the override could not render a conversation."
        ),
    )
    mlx_kv_quant_eligibility: Optional[str] = Field(
        None,
        description = (
            "Whether this model's KV cache could be quantized: full, partial, "
            "none or refused. Describes eligibility, not the exact set of "
            "converted layers, which the runtime decides."
        ),
    )
    mlx_kv_quant_reason: Optional[str] = Field(
        None,
        description = (
            "Why KV quantization was not applied in full: the model's cache "
            "layout, or the layers it could not cover when eligibility is partial"
        ),
    )
    mlx_kv_quant_note: Optional[str] = Field(
        None, description = "Caveat that applies when KV quantization is active"
    )
    mlx_int8_prefill: Optional[bool] = Field(
        None, description = "Whether MLX int8 prefill is active for the loaded model"
    )
    mlx_int8_prefill_requested: Optional[bool] = Field(
        None, description = "Whether the load asked for MLX int8 prefill"
    )
    mlx_int8_prefill_reason: Optional[str] = Field(
        None,
        description = "Why requested int8 prefill is not active, as unsloth_zoo reports it "
        "(for example nax_unavailable or no_eligible_projections)",
    )
    mlx_ane_prefill: Optional[bool] = Field(
        None, description = "Whether MLX Neural Engine prefill is active for the loaded model"
    )
    mlx_ane_prefill_requested: Optional[bool] = Field(
        None, description = "Whether the load asked for MLX Neural Engine prefill"
    )
    mlx_ane_prefill_reason: Optional[str] = Field(
        None,
        description = "Why requested Neural Engine prefill is not active, as unsloth_zoo reports it "
        "(for example no_neural_engine, no_eligible_mlps, no_gain, not_enough_memory or released)",
    )
    mlx_preserve_dtype: Optional[bool] = Field(
        None, description = "Whether the MLX load requested saved precision"
    )
    mlx_fast_verify: Optional[bool] = Field(
        None, description = "Whether MLX Fast Verify is active for the loaded model"
    )
    mlx_fast_verify_requested: Optional[bool] = Field(
        None, description = "Whether the load asked for MLX Fast Verify"
    )
    mlx_fast_verify_reason: Optional[str] = Field(
        None,
        description = "Why requested Fast Verify is not active: no_drafter, unsupported_zoo, or unsloth_zoo's reason",
    )
    mlx_offload: Optional[MlxOffloadStatus] = Field(None, description = "MLX: weights read from disk")
    chat_template: Optional[str] = Field(
        None,
        description = "Jinja2 chat template string (from GGUF metadata or tokenizer)",
    )
    speculative_type: Optional[str] = Field(
        None,
        description = (
            "Canonical UI-facing requested speculative decoding mode "
            "('auto' / 'mtp' / 'dspark' / 'ngram' / 'mtp+ngram' / 'off' / "
            "'ngram-simple'), round-tripped from the original LoadRequest "
            "via _canonicalize_spec_mode. None when no model is loaded."
        ),
    )
    spec_draft_n_max: Optional[int] = Field(
        None,
        description = (
            "Active --spec-draft-n-max for MTP or DSpark speculative decoding, or "
            "None when the platform default is in effect."
        ),
    )
    speculative_type_served: Optional[str] = Field(
        None,
        description = (
            "Speculative mode llama-server actually runs, as its --spec-type value "
            "('draft-mtp', 'ngram-mod', 'ngram-mod,draft-mtp', 'none'), 'default' after a "
            "fallback to --spec-default. Unlike speculative_type, it shows what Auto resolved to."
        ),
    )
    spec_draft_n_max_served: Optional[int] = Field(
        None,
        description = (
            "Draft depth llama-server actually runs with, including Auto's and the platform "
            "default; None when no drafter is engaged."
        ),
    )
    cache_type_kv_served: Optional[str] = Field(
        None,
        description = (
            "KV cache dtype llama-server actually runs, after environment and pass-through "
            "flags ('f16', 'q8_0', or 'q8_0/f16' when K and V differ). Unlike cache_type_kv, "
            "it is set when Studio passed no KV flag."
        ),
    )
    spec_draft_cache_type_served: Optional[str] = Field(
        None,
        description = (
            "Draft KV cache dtype llama-server actually runs, after any start-up retry "
            "('f16', 'q8_0', or 'q8_0/f16' when K and V differ); None when no draft context runs."
        ),
    )
    spec_draft_model: Optional[str] = Field(
        None,
        description = "The companion drafter an MLX load was asked for; None elsewhere.",
    )
    spec_drafter_kind: Optional[str] = Field(
        None,
        description = (
            "Which drafter the resolution was about: 'mtp', 'dspark', "
            "'dflash', or 'ngram' for a drafterless n-gram launch ('eagle3' too on MLX, "
            "where 'mtp' also names a Gemma assistant). Needed "
            "because Auto resolves the kind itself, so speculative_type still "
            "reads 'auto', and a fallback leaves the engaged type at 'default': "
            "neither still says which file the UI should tell the user to fix."
        ),
    )
    spec_fallback_reason: Optional[str] = Field(
        None,
        description = (
            "Why a speculative drafter was disabled despite being requested. "
            "'binary_no_mtp' / 'binary_outdated' -> a newer prebuilt would "
            "re-enable it (show the update affordance); 'runtime_error' -> the "
            "current build could not run it; 'drafter_not_found' -> the model's "
            "separate MTP or DSpark drafter could not be resolved; "
            "'drafter_no_vram' -> an Auto-mode fit downgrade: the drafter's reserve "
            "does not fit beside the model and its context, and Auto keeps the "
            "context rather than shrink it; select the drafter in Settings to force it. "
            "'drafter_moe_spill' -> an Auto-mode policy downgrade: Inkling 2 Mini "
            "spills so many experts to system RAM that its DSpark sidecar decodes "
            "slower than no drafter, and the sidecar's reserve would spill more; "
            "select DSpark in Settings to force it. Qwen3.8-Flash-Next likewise drops "
            "its separate MTP drafter when its experts spill below the resident-share "
            "floor; select MTP in Settings to force it. "
            "'mla_mtp_disabled' -> "
            "an Auto-mode policy downgrade: the model is MLA (GLM-5.2 et al.) "
            "whose llama.cpp MTP path runs slower than no speculation, so Auto "
            "used ngram-mod or spec-off instead -- updating won't help; choose "
            "MTP in Settings (or set UNSLOTH_MLA_MTP_ENABLED=1) to force it. "
            "'mtp_partial_offload' -> an Auto-mode policy downgrade: the model "
            "has an embedded Hybrid Mamba MTP head and the placement offloads "
            "only part of it, where the recurrent rollback copies cost more "
            "layers than the drafting wins back -- updating won't help; choose "
            "MTP in Settings to force it. "
            "'mtp_not_in_model' -> MTP was chosen for a GGUF with neither an MTP head nor "
            "an MTP drafter. "
            "'mtp_head_no_room' -> MTP was chosen for Qwen3.5 on a Mac whose memory has no "
            "room for the draft head beside the model and this context. "
            "MLX loads report 'drafter_not_found' (no drafter of the requested kind "
            "is cached), 'drafter_incompatible' (the named or found drafter does not "
            "fit this model), 'drafter_no_memory' (a drafter whose weights and cache "
            "leave no context that fits was passed over; a chosen mode still attaches "
            "one that fits by spending the prompt cache's share of memory), 'kv_quant' (KV "
            "cache quantization is on) or "
            "'runtime_error' (the installed MLX packages cannot speculate, or cannot "
            "load this model the way speculation needs), also when a later drafter "
            "or n-gram copies stood in for the one asked for. Under auto an MLX load "
            "reports no refusal; it reports 'auto_context_cost' (a found drafter would "
            "shrink the fitted context) or the drafter codes above for a named or "
            "unbuildable drafter. "
            "None when the requested strategy engaged or was not requested."
        ),
    )
    tensor_parallel: bool = Field(
        False,
        description = "Whether tensor-parallel split (--split-mode tensor) is active.",
    )
    disable_vision: bool = Field(
        False,
        description = (
            "Whether the load ran with the vision projector deliberately left "
            "unloaded. Echoes the request, so the Advanced Settings switch can "
            "reseed from it even on a GGUF that never had a projector."
        ),
    )
    engram_precision: Optional[str] = Field(
        None,
        description = (
            "Precision of the standalone Engram table the loaded GGUF runs with, as the "
            "repo labels it; None when it runs with the table its quant ships with."
        ),
    )
    vision_needs_gpu: bool = Field(
        False,
        description = "Whether only the text part of a vision model is loaded because there is no GPU.",
    )
    vision_disabled_by_user: bool = Field(
        False,
        description = (
            "Whether image input is off because the user asked, rather than because "
            "the model has no usable mmproj. The two look identical to a client "
            "otherwise and need different guidance, so this stays False for a model "
            "that never had a projector to switch off."
        ),
    )
    gpu_memory_mode: Literal["auto", "manual"] = Field(
        "auto",
        description = "Active GPU memory strategy ('auto' or 'manual').",
    )
    gpu_layers: int = Field(
        -1,
        description = "Manual mode: requested --gpu-layers value (-1 = Auto/--fit, or when not manual).",
    )
    offloaded_layers: Optional[int] = Field(
        None,
        description = (
            "Layers llama.cpp actually placed on a GPU, when it reported the count. "
            "In Auto mode the placement is llama.cpp's own (--fit on), so this is the "
            "only account of what happened; gpu_layers above is the REQUEST."
        ),
    )
    offload_total_layers: Optional[int] = Field(
        None,
        description = "Total layers in the model, alongside offloaded_layers.",
    )
    overflow_layers: Optional[int] = Field(
        None,
        description = (
            "Layers with MoE expert weights that llama.cpp's --fit left in system memory: their "
            "routed experts, or part of the FFN for the first partial layer on a device. "
            "offloaded_layers still counts them as on the GPU, so a spill shows only here. Every "
            "MoE layer when expert_cache_mib is set. None when --fit did not run."
        ),
    )
    expert_cache_mib: Optional[float] = Field(
        None,
        description = (
            "--moe-cache-mib auto: every routed expert is in system memory and this many MiB of "
            "the most used ones are cached on the GPU. None when no MoE cache is in use."
        ),
    )
    gpu_weights_mib: Optional[float] = Field(
        None,
        description = "MiB of model weights llama.cpp placed in GPU buffers, from its load log.",
    )
    host_weights_mib: Optional[float] = Field(
        None,
        description = (
            "MiB of model weights in system memory (CPU, memory-mapped or pinned host buffers). "
            "Token embeddings stay here even when every layer is on the GPU."
        ),
    )
    disk_table_mib: Optional[float] = Field(
        None,
        description = (
            "MiB of host_weights_mib that are a lookup table (Engram / per-layer embeddings) "
            "llama.cpp reads from disk row by row instead of loading."
        ),
    )
    gpu_backend_unavailable: bool = Field(
        False,
        description = (
            "Unsloth detected a GPU for this load but llama.cpp's own device table "
            "reported none, meaning its GPU backend did not initialise. Separates a "
            "backend failure from a fit that placed no layers; both log 0/M."
        ),
    )
    gpu_backend_error: Optional[str] = Field(
        None,
        description = "Why gpu_backend_unavailable is set, when Unsloth could establish it.",
    )
    offload_overridden: bool = Field(
        False,
        description = (
            "Whether the user's own llama-server extras pinned the layer split. "
            "Auto mode respects an inherited -ngl instead of stripping it, so a "
            "deliberate placement can arrive with gpu_memory_mode still 'auto'."
        ),
    )
    cpu_fallback_reason: Optional[
        Literal["vulkan_startup_crash", "vulkan_startup_stall", "vulkan_no_device"]
    ] = Field(
        None,
        description = (
            "Why an automatic GGUF load was downgraded to CPU. "
            "'vulkan_startup_crash' means a managed, auto-selected Vulkan launch "
            "hard-crashed and the same launch became healthy with GPU devices disabled. "
            "'vulkan_startup_stall' means that launch stopped making startup progress. "
            "'vulkan_no_device' means the Vulkan probe found no usable device, so the "
            "load started on CPU without initialising the Vulkan runtime."
        ),
    )

    mmproj_fallback_reason: Optional[
        Literal["cpu_offload", "projector_incompatible", "projector_startup_failure"]
    ] = Field(
        None,
        description = (
            "How an automatic GGUF multimodal-projector recovery changed the load. "
            "'cpu_offload' keeps vision with the projector on CPU; "
            "'projector_incompatible' and 'projector_startup_failure' mean the "
            "model recovered text-only."
        ),
    )
    n_cpu_moe: int = Field(
        0,
        description = "Manual mode: MoE expert layers pinned to CPU (--n-cpu-moe); 0 = none.",
    )
    tensor_split: Optional[List[float]] = Field(
        None,
        description = "Relative model share per GPU (--tensor-split) used by the active load; None = default (split by free VRAM).",
    )
    n_layers: Optional[int] = Field(
        None,
        description = "Model's layer count (GGUF block_count), for the manual gpu-layers ceiling.",
    )
    n_moe_layers: int = Field(
        0,
        description = "Model's MoE expert-layer count (the n_cpu_moe ceiling); 0 if not an MoE model.",
    )
    gpu_ids: Optional[List[int]] = Field(
        None,
        description = "Effective GPU indices the model is using after fit-time narrowing, or None for automatic selection.",
    )
    requested_gpu_ids: Optional[List[int]] = Field(
        None,
        description = (
            "GPU placement pool requested by the user before fit-time narrowing, "
            "or None for automatic selection."
        ),
    )
    requested_parallel_slots: Optional[int] = Field(
        None,
        description = (
            "Replies the load was invoked with (per-load n_parallel, else the "
            "default; for GGUF, the server-wide --parallel set at launch). None "
            "for the diffusion runner, which ignores --parallel."
        ),
    )
    parallel_slots: Optional[int] = Field(
        None,
        description = (
            "Replies the loaded model is configured to decode at once. Not what any "
            "one reply is running under: a batch already decoding keeps the width it "
            "opened at until it drains, since resizing it would drop the replies "
            "inside it, and a request submitted before a change carries the width it "
            "was submitted with. For "
            "GGUF these are llama-server's --parallel slots after any fit-time "
            "reduction; elsewhere it is 1 when the runtime has no batched "
            "generation, or its settings rule it out. None for the diffusion "
            "runner, which ignores --parallel, and when the runtime did not say."
        ),
    )
    requested_n_batch: Optional[int] = Field(
        None,
        description = (
            "Batch size (--batch-size) the load was invoked with, or None when "
            "the load left it at the llama.cpp default (or to extra args / env)."
        ),
    )
    requested_n_ubatch: Optional[int] = Field(
        None,
        description = (
            "Micro-batch size (--ubatch-size) the load was invoked with, or None "
            "when the load left it at the llama.cpp default (or to extra args / env)."
        ),
    )
    effective_n_batch: Optional[int] = Field(
        None,
        description = (
            "Batch size the running llama-server uses after defaults, extra args, env "
            "and llama.cpp's context cap; None off GGUF and before a load."
        ),
    )
    effective_n_ubatch: Optional[int] = Field(
        None,
        description = (
            "Micro-batch size the running llama-server uses (capped at the batch size); "
            "None off GGUF and before a load."
        ),
    )
    requested_load_mode: Optional[str] = Field(
        None,
        description = (
            "Load mode (--load-mode) the load was invoked with, or None when the "
            "load left it at the llama.cpp default. This is what was REQUESTED: "
            "the Model Memory settings can replace it, and what they emit is "
            "reported by the model-memory settings route instead."
        ),
    )
    requested_spec_draft_cache_type: Optional[str] = Field(
        None,
        description = (
            "Draft KV cache dtype the load was invoked with, or None when the "
            "load left it at the llama.cpp default (or attached no drafter)."
        ),
    )
    requested_ctx_checkpoints: Optional[int] = Field(
        None,
        description = (
            "Checkpoints (--ctx-checkpoints) the load was invoked with, or None "
            "when the load left it at the llama.cpp default."
        ),
    )
    requested_cache_ram: Optional[int] = Field(
        None,
        description = (
            "Host prompt cache size in MiB (--cache-ram) the load was invoked "
            "with, or None when the load left it at the llama.cpp default."
        ),
    )
    requested_llama_extra_args: Optional[List[str]] = Field(
        None,
        description = (
            "Pass-through llama-server arguments the running load was INVOKED "
            "with, or None for a non-GGUF load and for a load that passed none. "
            "Published so a client that attached to an already-running server "
            "(a fresh tab, or another browser) knows what it is running: without "
            "it, a rollback after a failed switch restores the previous model "
            "without the arguments it had."
        ),
    )


class EvictedSlot(BaseModel):
    """A model a load unloaded to make room."""

    kind: Literal["chat", "audio", "image", "video"] = Field(
        ..., description = "chat, audio (a native or audio.cpp audio model), image or video"
    )
    model: str = Field(..., description = "Public model id, as /api/inference/status prints it")


class LoadResponse(_InferenceRuntimeFields):
    """Response after loading a model"""

    status: str = Field(..., description = "Load status")
    model: str = Field(..., description = "Model identifier")
    display_name: str = Field(..., description = "Display name of the model")
    is_lora: bool = Field(False, description = "Whether model is a LoRA adapter")
    is_gguf: bool = Field(False, description = "Whether model is a GGUF model (llama.cpp)")
    gguf_variant: Optional[str] = Field(None, description = "Loaded GGUF quantization")
    native_load_id: Optional[str] = Field(
        None, description = "Opaque identity of a native GGUF load whose path cannot be published."
    )
    is_local_model: bool = Field(
        False, description = "Whether the loaded model came from a local filesystem path"
    )
    inference: dict = Field(
        ..., description = "Inference parameters (temperature, top_p, top_k, min_p)"
    )
    memory_warning: Optional[str] = Field(
        None,
        description = "Non-blocking advisory about this load, or null. Set when the "
        "weights do not fit in free VRAM plus available system RAM, so llama.cpp pages "
        "them in from disk and generation will be slow, or when the requested GGUF quant "
        "did not fit on disk and a smaller one was loaded. The model still loaded.",
    )
    carveout_advice: Optional[dict] = Field(
        None,
        description = "Non-blocking advisory, or null: this machine's integrated GPU has "
        "less memory dedicated to it than this model's weights need, so they run from "
        "shared system memory and generation is slower than it could be. Carries "
        "current_gb, needed_gb, suggested_gb, machine_gb, host_left_gb and a prose "
        "message. Null once the user has dismissed it at this allocation, and on every "
        "load where enlarging the allocation would not help. The model still loaded.",
    )
    evicted: list[str] = Field(
        default_factory = list,
        description = "Models unloaded to make room for this one: chat models loaded alongside, "
        "the replaced chat model, and any image or video model this load freed.",
    )
    evicted_slots: list[EvictedSlot] = Field(
        default_factory = list,
        description = "The same models as evicted, each with its kind and public model id.",
    )


class UnloadResponse(BaseModel):
    """Response after unloading a model"""

    status: str = Field(..., description = "Unload status")
    model: str = Field(..., description = "Model identifier that was unloaded")


class LoadProgressResponse(BaseModel):
    """Progress of the active GGUF load, sampled on demand.

    Drives a real progress bar during the post-download warmup (mmap + CUDA upload)
    instead of a spinner that freezes for minutes on large MoE models.
    """

    phase: Optional[str] = Field(
        None,
        description = (
            "Load phase: 'fit' (llama-server's --fit is searching for a layer "
            "placement and reads no weights yet), 'mmap' (weights paging into "
            "RAM via mmap), 'check' (llama-server is up and the rest of the files is "
            "still compared with their checksums), 'downloading' (a managed engine such as Strata is "
            "downloading the model itself, or the load is fetching the projector "
            "or drafter named in 'file'; bytes are of that download), 'ready' "
            "(llama-server reported healthy), or null "
            "when no load is in flight."
        ),
    )
    bytes_loaded: int = Field(
        0,
        description = (
            "Bytes of the model already resident in the llama-server process (VmRSS on Linux)."
        ),
    )
    bytes_total: int = Field(
        0,
        description = "Total bytes across all GGUF shards for the active model.",
    )
    fraction: float = Field(0.0, description = "bytes_loaded / bytes_total, clamped to 0..1.")
    file: Optional[str] = Field(
        None,
        description = "Name of the projector or drafter file the load is downloading; else null.",
    )
    warning: Optional[str] = Field(
        None,
        description = (
            "Advisory recorded before the llama-server launch (the Windows GPU commit warning), "
            "so the UI can show it while the load runs; null when there is none or once ready."
        ),
    )


class LlamaFlagCatalogResponse(BaseModel):
    """Every llama-server flag THIS build documents, for validating pass-through args.

    Read from the installed binary's ``--help`` rather than a list bundled with
    Unsloth: a custom or newer llama.cpp is exactly the case where a bundled list
    would reject a flag that works, or accept one that does not exist.
    """

    flags: dict[str, str] = Field(
        default_factory = dict,
        description = "Flag name -> its help text, e.g. {'--top-k': 'top-k sampling ...'}",
    )
    managed: list[str] = Field(
        default_factory = list,
        description = "Flags Unsloth Studio owns; validate_extra_args rejects these outright",
    )
    switch_flags: list[str] = Field(
        default_factory = list,
        description = (
            "Flags this build documents as taking no value, so an editor can tell "
            "'--verbose foo' (which llama-server refuses) from '--numa distribute'"
        ),
    )
    max_bytes: int = Field(
        0,
        description = (
            "Size limit validate_extra_args applies on THIS host; smaller on Windows, "
            "where the whole command line shares one 32767-character budget"
        ),
    )
    windows_command_budget: int = Field(
        0,
        description = (
            "Characters the quoted command may take on Windows, or 0 elsewhere. An "
            "editor mirrors it because the quoting can double a backslash-heavy value."
        ),
    )
    default_parallel_slots: int = Field(
        1,
        description = (
            "Serving slots a load gets when it names none, the server-wide "
            "--parallel. An editor needs it to judge a pass-through --batch-size: "
            "llama-server aborts on a batch below the slots it serves, and with the "
            "Slots field blank this is the number the launch will use."
        ),
    )
    parallel_slots_clamped: bool = Field(
        False,
        description = (
            "True when this build serves ONE slot however many are asked for, because "
            "it has no --kv-unified and load_model falls back. The default above is "
            "already effective, but an EXPLICIT Slots value is not: without this an "
            "editor sizes its batch floor from a count the launch will not use, and "
            "refuses a --batch-size the backend accepts."
        ),
    )
    probe_ok: bool = Field(
        False,
        description = (
            "False when --help could not be read. `flags` is then empty and callers "
            "must not report a flag as unknown, only as unverified."
        ),
    )


class PictureMemory(BaseModel):
    missing_mib: int = Field(
        0,
        description = "Graphics memory the last picture lacked, so the CPU read it; 0 = read on the card.",
    )
    cause: Optional[Literal["other", "own", "no_room"]] = Field(
        None,
        description = "other / own: another program / another Unsloth model took that memory after the start; "
        "no_room: nothing shows that.",
    )
    server: Optional[int] = Field(
        None, description = "The running server; another one after each load."
    )


class InferenceStatusResponse(_InferenceRuntimeFields):
    """Current inference backend status"""

    model_ref: Optional[str] = Field(
        None,
        description = "Stands for the loaded model; POST audio/generate or audio/run with expect_model set to it never runs on another.",
    )
    kv_cache_context_total: Optional[int] = Field(
        None, description = "GGUF KV capacity across all slots, in tokens. May include padding."
    )
    kv_cache_unified: Optional[bool] = Field(
        None, description = "Whether parallel GGUF requests share the KV pool."
    )
    vram_fit_context_length: Optional[int] = Field(
        None, description = "Load-time estimate of the context fitting in GPU or Metal memory."
    )
    context_sizing_reason: Optional[str] = Field(
        None, description = "How the GGUF load and parallel slots determine the served window."
    )
    load_in_flight: bool = Field(
        False,
        description = "A chat load is pending or running, without exposing its model or account.",
    )
    resident_mib: Optional[int] = Field(
        None,
        description = "Best-effort memory the resident model holds, in MiB; null when unknown.",
    )
    resident_on_gpu: Optional[bool] = Field(
        None,
        description = "True when resident_mib is model buffers on the GPUs /api/system reports, false for system RAM (a CPU-only llama.cpp build, an NPU model), null when unknown (Vulkan or SYCL buffers are not parsed).",
    )
    resident_vulkan_mib: Optional[dict[int, int]] = Field(
        None,
        description = "A Vulkan llama.cpp build's device buffers in MiB by Vulkan ordinal (the index of /api/system's inference_gpu devices, whose is_displayed_gpu says which are displayed cards); null off Vulkan.",
    )
    active_model: Optional[str] = Field(
        None, description = "Currently active model display identifier"
    )
    native_load_id: Optional[str] = Field(
        None, description = "Opaque identity of a native GGUF load whose path cannot be published."
    )
    is_embedding: bool = Field(
        False, description = "Whether the loaded GGUF serves embeddings only, not chat."
    )
    model_identifier: Optional[str] = Field(
        None,
        description = "Loadable identifier for the active model.",
    )
    is_gguf: bool = Field(False, description = "Whether the active model is a GGUF model (llama.cpp)")
    is_local_model: bool = Field(
        False, description = "Whether the active model came from a local filesystem path"
    )
    gguf_variant: Optional[str] = Field(None, description = "GGUF quantization variant (e.g. Q4_K_M)")
    audio_gguf_file: Optional[str] = Field(None, description = "Repo-relative audio.cpp file")
    memory_warning: Optional[str] = Field(
        None,
        description = "Non-blocking advisory about the active load, or null: the "
        "memory_warning its load response carried, kept while that model is running.",
    )
    picture_memory: Optional[PictureMemory] = Field(
        None,
        description = "Whether pictures find room on the graphics card where the vision projector waits in system "
        "RAM; null for every other model.",
    )
    gpu_memory_squeezed: Optional[bool] = Field(
        None,
        description = "True while another program holds graphics memory a loaded model needs, so Windows keeps "
        "a part of the model in system RAM; null where this is not watched. Covers every loaded model "
        "unless one is named.",
    )
    gpu_memory_squeeze_cause: Optional[Literal["other", "own", "left_over"]] = Field(
        None,
        description = "Who took the graphics memory: another program, another model of Unsloth (for example the "
        "voice model), or left_over: it is free again, but only a reload brings the model back.",
    )
    loading: List[str] = Field(default_factory = list, description = "Models currently being loaded")
    loaded: List[str] = Field(default_factory = list, description = "Models currently loaded")
    multi_model_mode: Optional[Literal["off", "fit", "always"]] = Field(
        None,
        description = "Keep multiple models loaded: off, fit (When they fit) or always.",
    )
    serving: List[str] = Field(
        default_factory = list,
        description = "Models answering requests: the active one and each kept alongside. "
        "Unlike loaded, leaves out a model only held in memory behind the active one.",
    )
    serving_checkpoints: List[str] = Field(
        default_factory = list,
        description = "The checkpoint id each serving entry is loaded from, in the same order: "
        "the path of a local model, else the same id. Load, select and unload by this one.",
    )
    serving_quants: List[Optional[str]] = Field(
        default_factory = list,
        description = "The GGUF quant each serving entry runs, in the same order; null when it has none.",
    )
    inference: Optional[Dict[str, Any]] = Field(
        None, description = "Recommended inference parameters for the active model"
    )
    requested_context_length: Optional[int] = Field(
        None,
        description = (
            "The context length the active load was invoked with: 0 means the load asked "
            "the backend to choose, and null means the serving backend records no request "
            "at all. Both local backends size their own window, so context_length reports "
            "only what was resolved and cannot say whether anyone chose it; this is what "
            "lets a client restore the user's choice after a reload."
        ),
    )
    load_in_4bit: Optional[bool] = Field(
        None,
        description = (
            "The 4-bit setting the active non-GGUF load was REQUESTED with, not the "
            "value it resolved to: LoRA and the latest-transformers tier rewrite it, so "
            "only the requested value can be compared against a later request. None for "
            "GGUF, which does not use it."
        ),
    )
    llama_cpp_supports_mtp: bool = Field(
        True,
        description = (
            "Whether llama.cpp supports MTP (--spec-type mtp/draft-mtp). "
            "False -> recommend `unsloth studio update`."
        ),
    )
    spec_fallback_binary_changed: Optional[bool] = Field(
        None,
        description = (
            "For a 'binary_no_mtp' / 'binary_outdated' stand-down only: whether a "
            "different llama-server is installed than the live one launched from, "
            "which is the necessary condition in "
            "LlamaCppBackend.spec_binary_fallback_can_retry. False -> an identical "
            "/load cannot repair the drafter and dedupes, so a client need not "
            "reload for it. None for every other reason, and on a backend too old "
            "to report it."
        ),
    )
    spec_probe_retry_pending: Optional[bool] = Field(
        None,
        description = (
            "The capability probe has started answering since a launch it degraded, so "
            "an identical /load is rejected once to re-derive the runtime "
            "(_runtime_matches_intent's _capability_probe_inconclusive arm). No "
            "speculative mode gates it. None on a backend too old to report it."
        ),
    )
    spec_dflash_retry_pending: Optional[bool] = Field(
        None,
        description = (
            "A DFlash sidecar fetch failed retryably, which under Auto records no "
            "spec_fallback_reason at all, so an identical /load is rejected to fetch "
            "again. Applies to the 'auto' and 'dflash' modes. None on a backend too old "
            "to report it."
        ),
    )
    spec_dspark_sidecar_absent: Optional[bool] = Field(
        None,
        description = (
            "The DSpark drafter is absent rather than transiently unfetchable, which is "
            "the permanent state of every repo but one. _runtime_matches_intent excludes "
            "it from the drafter_not_found retry arm, so an identical /load dedupes and a "
            "client need not reload for it. None on a backend too old to report it."
        ),
    )
    spec_dflash_sidecar_absent: Optional[bool] = Field(
        None,
        description = (
            "The repo publishes no DFlash drafter for this model, so 'drafter_not_found' is "
            "not a network fault. None on a backend too old to report it."
        ),
    )
    tensor_parallel_dropped_by_arch_gate: Optional[bool] = Field(
        None,
        description = (
            "The GPU architecture gate normalized a tensor-parallel request to layer "
            "mode, so tensor_parallel reads false while the request that produced it was "
            "true. _runtime_matches_intent accepts the same true request against this "
            "runtime. None on a backend too old to report it."
        ),
    )
    gpu_placement_paravirtual: Optional[bool] = Field(
        None,
        description = (
            "Metal is a virtualised Apple GPU, so paravirtual_normalized_request rewrites "
            "every GGUF request to manual / zero layers / no split / no MoE before the "
            "duplicate-load comparators run. Placement cannot tell two requests apart "
            "here. None on a backend too old to report it."
        ),
    )
    gpu_card_count: Optional[int] = Field(
        None,
        description = (
            "GPUs a load with these gpu_ids could be placed on, not the ones it uses: the "
            "picked ones, else all, without an integrated GPU beside a discrete one. With "
            "one, manual without gpu_layers is planned as 'auto'. None when unknown, or "
            "when UNSLOTH_PLAN_MANUAL_AUTO_LAYERS turns that off."
        ),
    )
    audio_probe_pending: bool = Field(
        False,
        description = (
            "The post-launch audio probe did not finish and has to be retried. The route "
            "refuses its own already-loaded answer while this is true so load_model can "
            "re-probe, and nothing else does, so a client must not skip /load for it."
        ),
    )
    diffusion_split_supported: Optional[bool] = Field(
        None,
        description = (
            "A diffusion launch right now would honour --ngl. _runtime_matches_intent "
            "rejects an otherwise identical request once this is true and gpu_layers "
            "differs from diffusion_requested_ngl, so a split an older shim dropped can "
            "be applied. None off a diffusion runner, and on a backend too old to report "
            "it."
        ),
    )
    llama_cpp_prebuilt_stale: bool = Field(
        False,
        description = (
            "Installed llama.cpp prebuilt is >=3 days behind the latest "
            "release. True -> show `unsloth studio update` banner."
        ),
    )
    llama_cpp_installed_tag: Optional[str] = Field(
        None,
        description = "Installed llama.cpp tag, or None if unknown.",
    )
    llama_cpp_latest_tag: Optional[str] = Field(
        None,
        description = "Latest published llama.cpp tag, or None if GitHub unreachable.",
    )


class TextContentPart(BaseModel):
    """Text content part in a multimodal message."""

    type: Literal["text"]
    text: str


_BARE_BASE64_HEAD = re.compile(r"[A-Za-z0-9+/=_\s-]{16,64}")


def _sniff_bare_base64_mime(head: str) -> str:
    compact = "".join(head.split())[:16]
    try:
        raw = base64.b64decode(compact[: len(compact) & ~3], altchars = b"-_", validate = True)
    except ValueError:
        raw = b""
    return sniff_image_type(raw) or "image/png"


class ImageUrl(BaseModel):
    """Image URL object — supports data URIs and remote URLs."""

    url: str = Field(..., description = "data:image/png;base64,... or https://...")
    detail: Optional[Literal["auto", "low", "high", "original"]] = "auto"

    @field_validator("url")
    @classmethod
    def _bare_base64_as_data_url(cls, value: str) -> str:
        # Every backend reads data URLs; only llama-server reads a bare payload.
        stripped = value.strip()
        head = stripped[:64]
        if _BARE_BASE64_HEAD.fullmatch(head):
            return f"data:{_sniff_bare_base64_mime(head)};base64,{stripped}"
        return value


class ImageContentPart(BaseModel):
    """Image content part in a multimodal message."""

    type: Literal["image_url"]
    image_url: ImageUrl


class VideoUrl(BaseModel):
    """Video URL object: an inline data URI. Remote URLs are not fetched."""

    url: str = Field(..., description = "data:video/mp4;base64,... (inline only)")


class VideoContentPart(BaseModel):
    """Video content part for llama-server or a custom OpenAI-compatible connection."""

    type: Literal["video_url"]
    video_url: VideoUrl


class InputDocumentContentPart(BaseModel):
    """Document (PDF / file) content part in a multimodal message.

    Unsloth-normalised shape (file_data or file_url, plus optional filename/media_type).
    Mapped onto Anthropic ``document`` / OpenAI ``input_file`` for vision providers;
    dropped for non-vision providers.
    """

    type: Literal["input_document"]
    file_data: Optional[str] = Field(
        None,
        description = "data:<media_type>;base64,<DATA> URI for inline payloads. Either file_data or file_url must be set; otherwise the part is dropped.",
    )
    file_url: Optional[str] = Field(
        None,
        description = "Remote URL pointing to the document (https://...).",
    )
    filename: Optional[str] = Field(
        None,
        description = "Display filename, forwarded to providers as `title`/`filename`.",
    )
    media_type: Optional[str] = Field(
        None,
        description = 'Override the media type sniffed from the data URI (e.g. "application/pdf").',
    )


class OpenAIReasoningContentPart(BaseModel):
    """OpenAI Responses reasoning item paired with a tool output.

    Reasoning models may require this replayed before an ``image_generation_call``
    id. OpenAI-only; routes strip it for other providers before proxying.
    """

    type: Literal["reasoning"]
    id: str = Field(..., description = "OpenAI reasoning output item id.")
    summary: list[dict[str, Any]] = Field(default_factory = list)
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class ImageGenerationCallContentPart(BaseModel):
    """OpenAI Responses image_generation call reference.

    Prior ``image_generation_call`` items let follow-up prompts edit a generated
    image without resending the payload. The frontend forwards it as a synthetic
    assistant part; ``external_provider`` maps it back to a top-level input item.
    """

    type: Literal["image_generation_call"]
    id: str = Field(..., description = "OpenAI image_generation_call output item id.")
    response_id: Optional[str] = Field(
        None,
        description = "OpenAI Responses response id to use as previous_response_id for follow-up edits.",
    )


class CompactionContentPart(BaseModel):
    """round-trip Anthropic summaries and opaque OpenAI Responses compaction state."""

    type: Literal["compaction"]
    content: Optional[str] = Field(
        None,
        description = "Anthropic-produced summary of the compacted-away conversation prefix.",
    )
    encrypted_content: Optional[str] = Field(
        None,
        description = "OpenAI Responses compaction item, opaque.",
    )


class InputAudio(BaseModel):
    data: str = Field(
        ..., min_length = 1, description = "Base64-encoded audio, without a data: prefix."
    )
    format: Optional[str] = Field(
        None, description = 'Declared container, e.g. "wav"; the decoder sniffs it anyway.'
    )


class InputAudioContentPart(BaseModel):
    type: Literal["input_audio"]
    input_audio: InputAudio
    studio_replay: Optional[Literal[True]] = Field(
        None,
        description = "[x-unsloth] Replay audio on its original user turn (GGUF, or MLX on Apple Silicon).",
    )


class UnknownContentPart(BaseModel):
    type: str

    model_config = {"extra": "allow"}


_KNOWN_CONTENT_PART_TAGS = frozenset(
    {
        "text",
        "image_url",
        "video_url",
        "input_audio",
        "input_document",
        "reasoning",
        "image_generation_call",
        "compaction",
    }
)


def _content_part_discriminator(v):
    tag = v.get("type") if isinstance(v, dict) else getattr(v, "type", None)
    # An unhashable tag would raise TypeError out of validation as a 500.
    if not isinstance(tag, str):
        return None
    return tag if tag in _KNOWN_CONTENT_PART_TAGS else "unknown"


ContentPart = Annotated[
    Union[
        Annotated[TextContentPart, Tag("text")],
        Annotated[ImageContentPart, Tag("image_url")],
        Annotated[VideoContentPart, Tag("video_url")],
        Annotated[InputAudioContentPart, Tag("input_audio")],
        Annotated[InputDocumentContentPart, Tag("input_document")],
        Annotated[OpenAIReasoningContentPart, Tag("reasoning")],
        Annotated[ImageGenerationCallContentPart, Tag("image_generation_call")],
        Annotated[CompactionContentPart, Tag("compaction")],
        Annotated[UnknownContentPart, Tag("unknown")],
    ],
    Discriminator(_content_part_discriminator),
]
"""Union type for multimodal content parts, discriminated by the 'type' field."""


class ChatMessage(BaseModel):
    """Single message in a chat conversation.

    ``content`` is a string or list of multimodal parts. Assistant messages with
    only ``tool_calls`` may set ``content=None``. Missing ``tool_call_id`` on
    ``role="tool"`` is resolved at the ``ChatCompletionRequest`` layer.
    """

    _valid_unicode = model_validator(mode = "before")(valid_unicode)

    role: Literal["system", "user", "assistant", "tool", "developer"] = Field(
        ..., description = "Message role"
    )
    content: Optional[Union[str, list[ContentPart]]] = Field(
        None, description = "Message content (string or multimodal parts)"
    )
    reasoning_content: Optional[str] = Field(
        None,
        description = (
            "Assistant reasoning from an earlier turn, replayed to local chat templates "
            "that consume the OpenAI-compatible reasoning_content field."
        ),
    )
    tool_call_id: Optional[str] = Field(
        None,
        description = "OpenAI tool-result messages: id of the tool call this result belongs to.",
    )
    tool_calls: Optional[list[dict]] = Field(
        None,
        description = "OpenAI assistant messages: structured tool calls the model decided to make.",
    )
    name: Optional[str] = Field(
        None,
        description = "Participant name, or the tool name on tool-result messages.",
    )
    extra_content: Optional[dict] = Field(
        None,
        description = (
            "Provider-specific extra fields the translator may read. "
            "Gemini reads `extra_content.google.thought_signature` "
            "from assistant messages to replay text-part signatures."
        ),
    )

    @field_validator("reasoning_content", mode = "before")
    @classmethod
    def _ignore_non_string_reasoning(cls, value):
        # Gateways may send structured reasoning; do not turn it into a validation error.
        return value if isinstance(value, str) else None

    @model_validator(mode = "after")
    def _validate_role_shape(self) -> "ChatMessage":
        if self.tool_calls is not None and self.role != "assistant":
            raise ValueError('"tool_calls" is only valid on role="assistant" messages.')
        if self.tool_call_id is not None and self.role != "tool":
            raise ValueError('"tool_call_id" is only valid on role="tool" messages.')
        # llama-server puts the marker in any turn carrying it, so off a user turn it is template-dependent.
        if (
            self.role != "user"
            and isinstance(self.content, list)
            and any(isinstance(part, VideoContentPart) for part in self.content)
        ):
            raise ValueError(f'"video_url" parts are not valid on role="{self.role}" messages.')
        if (
            self.role in ("system", "developer")
            and isinstance(self.content, list)
            and any(isinstance(part, ImageContentPart) for part in self.content)
        ):
            raise ValueError(
                f'"image_url" parts are not valid on role="{self.role}" messages; '
                "send the image in a user message."
            )

        if self.role == "tool":
            # OpenAI accepts empty tool results; normalize to "" instead of a 400.
            if self.content is None or self.content == []:
                self.content = ""
        elif self.role == "assistant":
            # Post-Stop sentinel: collapse content="" / [] to None.
            if (self.content == "" or self.content == []) and not self.tool_calls:
                self.content = None
        else:  # "user" | "system"
            if self.content is None or self.content == []:
                raise ValueError(f'role="{self.role}" messages require "content".')
        return self


class ThinkingConfig(BaseModel):
    """Anthropic-compatible thinking/reasoning configuration.
    Use type='disabled' to turn off thinking, or type='enabled' to turn it on.
    Only type is read; extra fields (e.g. budget_tokens) are ignored, since
    Unsloth sets provider thinking budgets itself.
    """

    type: Literal["disabled", "enabled"] = "disabled"


def resolve_thinking_onto_enable_thinking(request):
    """Shared with token counting, which must resolve the reasoning preamble as completion does."""
    if request.thinking is not None and request.enable_thinking is None:
        # Derived, not an x-unsloth override: kept out of model_fields_set so precedence ranks it below nested controls; covers explicit null.
        object.__setattr__(request, "enable_thinking", request.thinking.type == "enabled")
        request.model_fields_set.discard("enable_thinking")
    return request


class ReasoningControlsRequest(BaseModel):
    """The reasoning controls a request may carry, resolved the way a completion does.

    ChatCompletionRequest shares the resolution above rather than inheriting: pydantic
    orders inherited fields ahead of a subclass's own, reordering its OpenAPI properties
    and validation errors.
    """

    enable_thinking: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Enable/disable thinking/reasoning mode for supported models",
    )
    reasoning_effort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "max", "xhigh"]
    ] = Field(
        None,
        description = "[x-unsloth] Reasoning effort level ('none'|'minimal'|'low'|'medium'|'high'|'max'|'xhigh'). OpenAI `/v1/responses` accepts model-dependent subsets; Anthropic adaptive thinking uses `max` as the top tier on Claude 4.6 Opus/Sonnet (inbound `xhigh` is mapped to `max`) and `xhigh` on Claude 4.7 Opus; local Harmony/gpt-oss templates support low|medium|high.",
    )
    preserve_thinking: Optional[bool] = Field(
        None,
        description = "[x-unsloth] When true, keep historical <think> blocks from past assistant turns in the prompt (Qwen3.6 templates). Independent of enable_thinking / reasoning_effort.",
    )
    thinking: Optional[ThinkingConfig] = Field(
        None,
        description = "[Anthropic-compatible] Thinking configuration. "
        "Use {type: 'disabled'} to disable thinking, {type: 'enabled'} to enable.",
    )

    @model_validator(mode = "after")
    def _map_thinking_to_enable_thinking(self):
        return resolve_thinking_onto_enable_thinking(self)


# Plain string, not Literal: unknown modes degrade to ask instead of a 422; None stays unset at the request boundary.
_KNOWN_PERMISSION_MODES = ("ask", "auto", "off", "full")


def _normalize_permission_mode(value: Any) -> Any:
    if value is None:
        return None
    if value not in _KNOWN_PERMISSION_MODES:
        return "ask"
    return value


def _normalize_sandbox_level(value: Any) -> Any:
    # An unknown level is a 422: degrading it would guess at the isolation the user picked.
    if value is None:
        return "high"
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _canonical_tool_names(value: Optional[list[str]]) -> Optional[list[str]]:
    # The curl guide published ``bash`` for the built-in shell tool, whose real name is ``terminal``.
    if value is None:
        return None
    return ["terminal" if name == "bash" else name for name in value]


_SANDBOX_LEVEL_DESCRIPTION = (
    "[x-unsloth] Sandbox level for the Python and Terminal tools. 'high' (default) runs them "
    "in the OS sandbox when it works and on software safeguards otherwise. 'low' runs them on "
    "software safeguards only, so on a streaming UI chat 'off' still asks before their "
    "high-risk calls; elsewhere 'off' never prompts, as before. Full access overrides both. "
    "Case-insensitive; any other value is rejected."
)


class SandboxAttachment(BaseModel):
    sha256: str = Field(..., pattern = r"^[0-9a-f]{64}$")
    name: str = Field(..., max_length = 1024)


_CHAT_NULL_IS_OMITTED_FIELDS = frozenset(
    {"stream", "temperature", "top_p", "presence_penalty", "frequency_penalty"}
)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request.

    Non-OpenAI extension fields are marked with 'x-unsloth'. A null `stream`, `temperature`,
    `top_p`, `presence_penalty` or `frequency_penalty` counts as omitted, as in OpenAI's schema."""

    model_config = {"extra": "allow"}
    # "off" with the client's own confirm_tool_calls=false: no prompt at all, even without OS isolation.
    _off_confirm_opt_out: bool = PrivateAttr(default = False)
    # Anthropic web_search allowed/blocked domains; server-side only, never a request field.
    _website_policy: Optional[dict] = PrivateAttr(default = None)
    # The connected llama-server's template, so the token counter prices the date as it is sent.
    _served_template: Optional[str] = PrivateAttr(default = None)
    # Scheduled runs restrict the MCP catalog to the servers selected on the task.
    _scheduled_mcp_server_ids: Optional[frozenset[str]] = PrivateAttr(default = None)
    _scheduled_skill_names: Optional[frozenset[str]] = PrivateAttr(default = None)
    _scheduled_reasoning_effort: Optional[str] = PrivateAttr(default = None)
    _scheduled_seed: Optional[int] = PrivateAttr(default = None)
    _scheduled_pictures: Optional[list] = PrivateAttr(default = None)
    _scheduled_memory: Optional[dict] = PrivateAttr(default = None)
    _scheduled_memory_limit: Optional[int] = PrivateAttr(default = None)

    expected_native_load_id: Optional[str] = Field(
        None, exclude = True, description = "Require this native GGUF to still be loaded at admission."
    )
    unsloth_background: bool = Field(
        False,
        exclude = True,
        description = "[x-unsloth] Let up to three newer interactive requests pass this queued GGUF request.",
    )
    model: str = Field(
        "default",
        description = "Model identifier (informational; the active model is used)",
    )
    messages: list[ChatMessage] = Field(..., description = "Conversation messages")
    stream: bool = Field(
        False,
        description = (
            "Whether to stream the response via SSE. Default matches OpenAI's "
            "spec (`false`); opt into streaming by sending `stream: true`."
        ),
    )
    temperature: float = Field(0.6, ge = 0.0, le = 2.0)
    top_p: float = Field(0.95, ge = 0.0, le = 1.0)
    max_tokens: Optional[int] = Field(
        None, ge = 1, description = "Maximum tokens to generate (None = until EOS)"
    )
    # Matches OpenAI's [-2, 2] range; negative values boost repetition where the backend applies them.
    presence_penalty: float = Field(
        0.0,
        ge = -2.0,
        le = 2.0,
        description = (
            "Presence penalty: charges a token once if it appears. MLX scores the completion"
            " only; llama-server also counts the prompt, within its own window."
        ),
    )
    frequency_penalty: float = Field(
        0.0,
        ge = -2.0,
        le = 2.0,
        description = (
            "Frequency penalty: charges a token per occurrence. MLX scores the completion"
            " only; llama-server also counts the prompt, within its own window."
        ),
    )
    # Token ids are not range-checked; MLX does not either, so a stray id is dropped at the processors.
    logit_bias: Optional[Dict[int, Annotated[float, Field(ge = -100.0, le = 100.0)]]] = Field(
        None,
        description = "Additive per-token logit bias keyed by token id, each in [-100, 100]. Ids past the model's logit width are ignored.",
    )
    stop: Optional[Union[str, list[str]]] = Field(
        None,
        description = "OpenAI stop sequences: a single string or list of strings at which generation halts.",
    )
    # Declared, not left to model_extra, so the schema documents it and a backend can refuse it by name.
    response_format: Optional[Dict[str, Any]] = Field(
        None,
        description = (
            'Guided decoding contract, typically `{"type": "json_object"}` or'
            ' a `json_schema`. `{"type": "text"}` names the default and'
            " constrains nothing. Anything else needs a grammar engine, and a"
            " backend without one rejects the request rather than answering text"
            " that ignores the contract."
        ),
    )
    tools: Optional[list[dict]] = Field(
        None,
        description = (
            "OpenAI function-tool definitions. When provided without `enable_tools=true`, "
            "Unsloth forwards the tools to the backend so the model returns structured "
            "tool_calls for the client to execute (standard OpenAI function calling). "
            "With `enable_tools=true` they are offered beside Unsloth's tools: Unsloth runs "
            "its own tools, and a call to one of these ends the turn as tool_calls with "
            "finish_reason `tool_calls`."
        ),
    )
    tool_choice: Optional[Union[str, dict]] = Field(
        None,
        description = (
            "OpenAI tool choice: 'auto' | 'required' | 'none' | "
            "{'type': 'function', 'function': {'name': ...}}"
        ),
    )
    max_completion_tokens: Optional[int] = Field(
        None,
        ge = 1,
        description = "OpenAI upper bound on generated tokens (supersedes the deprecated max_tokens).",
    )
    n: Optional[int] = Field(
        None,
        ge = 1,
        le = 128,
        description = "Number of chat completion choices to generate.",
    )
    logprobs: Optional[bool] = Field(
        None, description = "Whether to return log probabilities of the output tokens."
    )
    top_logprobs: Optional[int] = Field(
        None,
        ge = 0,
        le = 20,
        description = "Number of most likely tokens (0-20) to return per position; requires logprobs=true.",
    )
    parallel_tool_calls: Optional[bool] = Field(
        None, description = "Whether to enable parallel function calling during tool use."
    )
    seed: Optional[int] = Field(
        None,
        ge = -(2**63),
        le = 2**64 - 1,
        description = "Best-effort deterministic sampling seed.",
    )
    stream_options: Optional[dict] = Field(
        None,
        description = 'Streaming options, e.g. {"include_usage": true} to emit a final usage chunk.',
    )

    top_k: int = Field(20, ge = -1, le = 100, description = "[x-unsloth] Top-k sampling")
    min_p: float = Field(0.01, ge = 0.0, le = 1.0, description = "[x-unsloth] Min-p sampling threshold")
    repetition_penalty: float = Field(
        1.0, ge = 1.0, le = 2.0, description = "[x-unsloth] Repetition penalty"
    )
    image_base64: Optional[str] = Field(
        None, description = "[x-unsloth] Base64-encoded image for vision models"
    )
    audio_base64: Optional[str] = Field(
        None,
        description = "[x-unsloth] Base64-encoded audio (wav/mp3/ogg/flac/m4a) for audio-input models",
    )
    modalities: Optional[List[Literal["text", "audio"]]] = Field(
        None,
        description = (
            'Output modalities, as OpenAI\'s. ["text", "audio"] asks a model that speaks (status '
            "speaks) to answer the spoken question in audio_base64 in its own voice as well: the "
            "reply text, then message.audio / delta.audio {data: base64 wav, format: wav, "
            "sample_rate}. The model samples the reply its own way, so sampling settings do not "
            "apply and stop sequences are refused; max_tokens and usage count speech frames as "
            "well as text tokens; a streamed reply arrives whole, as one text delta and one audio delta."
        ),
    )
    extra_audio_base64: Optional[List[str]] = Field(
        None,
        description = (
            "[x-unsloth] Further recordings after audio_base64, in order, for models that take "
            "several clips in one message. Size and duration caps apply to all clips together."
        ),
    )
    audio_instructions: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] Scene or music-description instructions for native audio models. "
            "MiniMax Music 3 requires this alongside lyrics."
        ),
    )
    audio_language: Optional[str] = Field(
        None,
        description = "[x-unsloth] Target-language hint for native audio models that support it.",
    )
    audio_options: Optional[Dict[str, Any]] = Field(
        None,
        description = (
            "[x-unsloth] Per-model request options ({name: value}) for audio GGUF models, as listed "
            "in the loaded model's audio_options. Unknown names are dropped."
        ),
    )
    video_base64: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] Base64-encoded video (mp4/mov/webm/mkv/avi) for video-input "
            "models: a GGUF served by llama-server, or an MLX model whose processor reads video."
        ),
    )
    use_adapter: Optional[Union[bool, str]] = Field(
        None,
        description = (
            "[x-unsloth] Adapter control for compare mode. "
            "null = no change (default), "
            "false = disable adapters (base model), "
            "true = enable the current adapter, "
            "string = enable a specific adapter by name."
        ),
    )
    enable_thinking: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Enable/disable thinking/reasoning mode for supported models",
    )
    continue_final_message: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Continue the trailing assistant message instead of starting a new "
            "turn: the prompt ends mid-response so the model resumes token-exactly from "
            "where it stopped. Requires the last message to have role 'assistant'."
        ),
    )
    reasoning_effort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "max", "xhigh"]
    ] = Field(
        None,
        description = "[x-unsloth] Reasoning effort level ('none'|'minimal'|'low'|'medium'|'high'|'max'|'xhigh'). OpenAI `/v1/responses` accepts model-dependent subsets; Anthropic adaptive thinking uses `max` as the top tier on Claude 4.6 Opus/Sonnet (inbound `xhigh` is mapped to `max`) and `xhigh` on Claude 4.7 Opus; local Harmony/gpt-oss templates support low|medium|high.",
    )
    preserve_thinking: Optional[bool] = Field(
        None,
        description = "[x-unsloth] When true, keep historical <think> blocks from past assistant turns in the prompt (Qwen3.6 templates). Independent of enable_thinking / reasoning_effort.",
    )
    thinking: Optional[ThinkingConfig] = Field(
        None,
        description = "[Anthropic-compatible] Thinking configuration. "
        "Use {type: 'disabled'} to disable thinking, {type: 'enabled'} to enable.",
    )
    enable_tools: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Enable tool calling for supported models",
    )
    image_generator: Optional[str] = Field(
        None, min_length = 1, description = "Downloaded image generator for this local chat request."
    )
    image_generator_build: Optional[Literal["full", "diffusers", "sd_cpp"]] = Field(
        None,
        description = "Build of image_generator to load: the 16-bit model, or its GGUF on one engine. Unset: Auto.",
    )
    confirm_paid_images: Optional[bool] = Field(
        None,
        description = "[x-unsloth] False: image_generator may order pictures that a provider charges for without "
        "asking the user. By default the first one of a reply asks, whatever the permission mode.",
    )
    create_image_server: Optional[str] = Field(
        None,
        min_length = 1,
        description = (
            "The Unsloth tools MCP server, when the user's Create image switch is on for this "
            "turn; its generate_image tool gets the Create image hint."
        ),
    )
    temporary_chat: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] The chat thread_id names is not saved: what its tools make for the "
            "Images, Video and Audio pages and the Library is not listed there until it is."
        ),
    )
    temporary_chat_draft: Optional[str] = Field(
        None,
        pattern = r"^[A-Za-z0-9_-]{8,64}$",
        description = "[x-unsloth] With the first message of a temporary chat: the key its pictures were edited under before.",
    )
    enabled_tools: Optional[list[str]] = Field(
        None,
        description = (
            "[x-unsloth] List of enabled tool names. Local GGUF/safetensors models "
            "accept ['web_search', 'python', 'terminal', 'edit_file', 'render_html']. External "
            "providers accept ['web_search', 'web_fetch', 'code_execution'] for "
            "Anthropic and ['web_search', 'code_execution', 'image_generation'] for "
            "OpenAI Responses. If None, all local tools are enabled and no "
            "server-side tools are forwarded."
        ),
    )
    _canonical_enabled_tools = field_validator("enabled_tools")(_canonical_tool_names)
    mcp_enabled: Optional[bool] = Field(
        None,
        description = "[x-unsloth] When true, append tools from every enabled MCP server to this request's tool list.",
    )
    mcp_server_ids: Optional[list[Annotated[str, Field(max_length = 256)]]] = Field(
        None,
        max_length = 64,
        description = "[x-unsloth] Only these MCP servers' tools, when mcp_enabled is true. None means every enabled server.",
    )
    mcp_image: Optional[str] = Field(
        None,
        max_length = 15 * 1024 * 1024,
        description = (
            "[x-unsloth] PNG, JPEG or WebP data URL that MCP tools with a mapped image field can "
            "receive after the user approves each call. Never shown to the model."
        ),
    )
    deep_research_armed: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Offer the deep_research handoff tool for this turn. Set when the "
            "composer has Deep Research armed; the model decides whether to use it."
        ),
    )
    no_questions: Optional[Literal["skipped", "queued"]] = Field(
        None,
        description = (
            "[x-unsloth] ask_user stays in the tool list, so the prompt keeps its start, but shows "
            "no question in this turn: the user skipped the last one, or queued this message."
        ),
    )
    confirm_tool_calls: Optional[bool] = Field(
        None,
        description = "[x-unsloth] When true, pause before each tool call and wait for the user to allow/deny it via POST /api/inference/tool-confirm.",
    )
    bypass_permissions: Optional[bool] = Field(
        False,
        description = "[x-unsloth] Bypass Permissions: when true, skip the tool-call confirmation gate AND disable the python/terminal execution sandbox (safety checks, command blocklist, resource limits). edit_file is likewise unconfined: an absolute path resolves as written and edits the real file there, instead of being held to the conversation's working directory. Secret env vars are still stripped. Takes precedence over confirm_tool_calls. Refused (400) for API keys and keyless API access unless the server sets UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1.",
    )
    permission_mode: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] Permission level for local tool calls. 'ask' pauses every "
            "call for approval; 'ask'/'auto' enable the confirmation gate on their "
            "own (needs a streaming request to deliver prompts). 'auto' ('Approve for "
            "me') only pauses calls detected as high risk (credential reads, privilege "
            "escalation, destructive/persistence, network exfil); ordinary calls run "
            "immediately, and the sandbox stays on. 'full' is equivalent to "
            "bypass_permissions=true (no confirmation, no sandbox). Unset defaults to "
            "'auto' for the per-call gate; a non-streaming request without an explicit "
            "mode cannot prompt and runs the loop. An unrecognized value (e.g. from a "
            "newer client) is treated as 'ask'."
        ),
    )
    sandbox_level: Literal["high", "low"] = Field(
        "high",
        description = _SANDBOX_LEVEL_DESCRIPTION,
    )
    auto_heal_tool_calls: Optional[bool] = Field(
        True,
        description = "[x-unsloth] Auto-detect and fix malformed tool calls from model output.",
    )
    nudge_tool_calls: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Opt-in tool-call recovery: when a model stalls with a short "
            "plan instead of calling an available tool, or passthrough healing cannot "
            "repair a malformed call, retry with a short nudge. Default off; "
            "UNSLOTH_TOOL_CALL_NUDGE=1 flips the process default."
        ),
    )
    deduplicate_tool_calls: Optional[bool] = Field(
        True,
        description = (
            "[x-unsloth] When false, a tool call identical to one that already "
            "succeeded in this response runs again instead of being answered "
            "with a duplicate notice. A repeated terminal or python command always "
            "runs again until its output has stopped changing. Default on."
        ),
    )
    context_overflow: Optional[Literal["error", "truncate_middle", "truncate_oldest"]] = Field(
        None,
        description = (
            "[x-unsloth] Local GGUF context-overflow behavior. 'error' (default) "
            "returns a 400 with code=context_length_exceeded. 'truncate_middle' is "
            "limited to client-tool or response_format passthrough and retries after "
            "keeping the first and recent turns. 'truncate_oldest' provides a rolling "
            "window for plain and Unsloth-tool chats by dropping complete oldest turns. "
            "Both truncation policies preserve system messages and tool-call groups. "
            "MLX models honor 'truncate_oldest' only, as do external providers "
            "given a compaction_threshold."
        ),
    )
    context_policy: Optional[Literal["checkpoint", "rolling"]] = Field(
        None,
        description = (
            "[x-unsloth] How a local GGUF or MLX chat compacts once context_overflow is "
            "truncate_oldest. 'checkpoint' resets to the latest turn plus standing "
            "instructions (Unsloth default). 'rolling' drops oldest complete turns. "
            "Unset uses UNSLOTH_CONTEXT_POLICY. On MLX only Unsloth-tool chats start a "
            "reset."
        ),
    )
    compaction_headroom_ratio: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 0.9,
        description = (
            "[x-unsloth] Extra share of the prompt budget to drop when a rolling "
            "compaction fires, so the boundary can stay put for a stretch of turns. "
            "A checkpoint reset leaves the same share free when it keeps the tool calls "
            "of the turn in progress. 0.25 is the process default "
            "(ROLLING_COMPACTION_HEADROOM_RATIO). Unset keeps the process default."
        ),
    )
    compact_context: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Compact now (Unsloth's /compact). A local GGUF or MLX chat starts "
            "a checkpoint on this request even when it still fits: older turns are "
            "archived and searchable, and the model keeps the newest turn plus standing "
            "instructions until the chat outgrows the window again. Needs "
            "context_overflow=truncate_oldest and a saved thread; otherwise ignored. "
            "On a cloud connection the turns before the newest one are summarised "
            "by a summary call to the same model."
        ),
    )
    studio_tool_history: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] The replayed tool calls were produced by Unsloth's local "
            "tool loop rather than by an OpenAI-compatible client tool contract."
        ),
    )
    max_tool_calls_per_message: Optional[int] = Field(
        DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
        ge = 0,
        description = "[x-unsloth] Maximum number of tool call iterations per message (0 = disabled, 9999 = unlimited).",
    )
    tool_call_timeout: Optional[int] = Field(
        300,
        ge = 1,
        description = "[x-unsloth] Timeout in seconds for each tool call execution (9999 = no limit).",
    )
    background_tool_calls: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] With thread_id: a python or terminal call still running at "
            "tool_call_timeout keeps running in the background instead of being stopped, and the "
            "model gets a background_task tool to check on, wait for or stop it."
        ),
    )
    run_tools_locally: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Execute the selected tools on the Unsloth host instead of "
            "asking the provider to run its own hosted builtins. Only meaningful "
            "for providers that ship hosted tools of the same name (OpenAI, "
            "Gemini, Kimi, OpenRouter), where 'web_search' alone is ambiguous: "
            "the same request means hosted search to a client written before "
            "Unsloth ran tools for external providers. Omitted keeps the hosted "
            "behaviour, so an older client is unaffected."
        ),
    )
    session_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Session/thread ID for scoping tool execution sandbox.",
    )
    sandbox_attachments: Optional[list[SandboxAttachment]] = Field(
        None,
        max_length = 64,
        description = (
            "[x-unsloth] Chat attachment originals (hashes from POST /api/chat/attachment-originals) "
            "to copy into the session sandbox before the tool loop, when the python tool is enabled."
        ),
    )
    thread_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Conversation ID for scoping stateful tool sessions (e.g. stdio MCP); stays per-thread where session_id may be shared project-wide.",
    )
    user_message_id: Optional[str] = Field(
        None,
        max_length = 256,
        description = (
            "[x-unsloth] The user message this turn answers. With thread_id it keys the chat's file "
            "history, so /rewind can put back what this turn's tool calls changed."
        ),
    )
    rag_scope: Optional[dict] = Field(
        None,
        description = (
            "[x-unsloth] Hidden RAG retrieval scope for the search_knowledge_base "
            "tool: {kb_id?, kb_ids?, thread_id?, main_thread_id?, default_top_k?, mode?, "
            "autoinject?, autoinject_min_score?}. main_thread_id is the chat a side chat is "
            "beside. Candidate pools and the RRF constant come from server config. The model "
            "never sees this; the server resolves which documents to search."
        ),
    )
    cancel_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Per-request cancellation token. Frontend sends a fresh UUID per run so /inference/cancel matches one specific generation.",
    )

    provider_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Saved provider config ID. Its stored key is used when encrypted_api_key is omitted.",
    )
    provider_api_type: Literal["chat_completions", "responses"] = "chat_completions"
    provider_reasoning_config: Optional[ProviderReasoningConfig] = Field(
        None,
        description = "[x-unsloth] Explicit Custom reasoning dialect; saved provider configuration takes precedence.",
    )
    provider_request_usage: bool = Field(
        False,
        description = "[x-unsloth] Ask a Custom endpoint for streamed usage; saved provider configuration takes precedence.",
    )
    provider_type: Optional[str] = Field(
        None,
        description = "[x-unsloth] Provider type (e.g. 'openai', 'mistral'). Used if provider_id is not set.",
    )
    external_model: Optional[str] = Field(
        None,
        description = "[x-unsloth] Model ID at the external provider.",
    )
    encrypted_api_key: Optional[str] = Field(
        None,
        description = "[x-unsloth] RSA-encrypted, base64-encoded API key for the external provider.",
    )
    provider_base_url: Optional[str] = Field(
        None,
        description = "[x-unsloth] Override base URL for the external provider.",
    )
    extra_headers: Optional[dict[str, str]] = Field(
        None,
        description = (
            "[x-unsloth] Extra request headers when the request carries an API key. "
            "Saved connections send these from the stored record instead, so an "
            "explicit key cannot bind saved metadata."
        ),
    )

    @field_validator("extra_headers", mode = "before")
    @classmethod
    def _validate_chat_extra_headers(cls, value: Any) -> Any:
        if value is None:
            return None
        return normalize_provider_extra_headers(value)

    enable_prompt_caching: Optional[Union[bool, str]] = Field(
        None,
        description = (
            "[x-unsloth] Opt in to provider-side prompt caching. On Anthropic, "
            "boolean true attaches cache_control={type:ephemeral} to the system "
            "block so the static prefix is reused across turns. On OpenAI cloud, "
            "caching is automatic for prompts >=1024 tokens and the boolean is "
            "informational. On Gemini, pass a string cache resource name such "
            "as `cachedContents/abc123` to attach `cachedContent` on the native "
            "request (boolean true is a no-op on Gemini because creating the "
            "cache requires a separate POST /cachedContents call). On OpenRouter, "
            "boolean true adds a top-level cache_control for anthropic/ models. "
            "Ignored for every other provider. Treated as enabled when omitted."
        ),
    )

    @field_validator("enable_prompt_caching", mode = "before")
    @classmethod
    def _coerce_enable_prompt_caching(cls, value: Any) -> Any:
        """Bool strings are coerced, else "false" would read as truthy in Union[bool, str]."""
        if isinstance(value, str):
            lowered = value.strip().lower()
            # Pydantic v1 bool table; anything else stays a string (Gemini cachedContent path).
            if lowered in ("true", "t", "1", "yes", "y", "on"):
                return True
            if lowered in ("false", "f", "0", "no", "n", "off"):
                return False
        return value

    prompt_cache_ttl: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] Anthropic cache_control TTL, also used for Claude on "
            "OpenRouter. Defaults to the 5-minute "
            "ephemeral pool when omitted. Pass `1h` to write into the 1-hour "
            "pool instead -- 1h writes are billed at 2x base input vs 1.25x "
            "for 5m, but reads stay at 0.1x for both, so 1h pays off the "
            "moment a single extra read lands more than 5 minutes after the "
            "write. Only `5m` and `1h` are forwarded; any other value is "
            "silently ignored downstream so a stale frontend can't make the "
            "API 422 on the request. No-op on every other provider."
        ),
    )
    compaction_threshold: Optional[int] = Field(
        None,
        ge = 1,
        le = 2_000_000,
        description = (
            "[x-unsloth] External provider context compaction trigger: the prompt size, "
            "in tokens, past which the chat compacts. Ignored unless context_overflow "
            "is truncate_oldest, in which case Unsloth asks the same model to "
            "summarise the oldest turns, keeps the recent ones verbatim and "
            "reuses the summary on later turns of a saved thread, so the prompt "
            "fits under it before forwarding; the reply takes the rest of the window. If the summary call "
            "fails the oldest turns are evicted instead, archived for recall on a saved thread."
        ),
    )
    compaction_uncapped: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] compaction_threshold is the connection's own \"Auto-compact "
            'after" setting rather than the default. It never exceeds context_window.'
        ),
    )
    compaction_percent: Optional[int] = Field(
        None,
        ge = 10,
        le = 100,
        description = (
            '[x-unsloth] "Auto-compact at": the share of the model\'s window, in percent, '
            "the prompt may fill before the chat compacts (at most 90% is used, so the reply "
            "keeps room). Where Unsloth reads the window from a self-hosted server (no "
            "compaction_threshold, or Ollama's loaded num_ctx), it replaces the 75% default. "
            "Local GGUF engines honour it too with context_overflow=truncate_oldest; unset "
            "keeps the loaded context minus the reply reserve."
        ),
    )
    compaction_mode: Optional[Literal["summary", "provider", "rolling", "checkpoint"]] = Field(
        None,
        description = (
            "[x-unsloth] How a cloud connection compacts once compaction_threshold is "
            "passed, and on compact_context. "
            "'summary' (the default) asks the same model to summarise the older turns. "
            "'provider' has Claude or OpenAI compact them itself, and is 'summary' on any "
            "other connection or when that fails. "
            "'rolling' and 'checkpoint' make no summary call and drop whole oldest turns "
            "into the thread's archive, where search_conversation and inline recall find "
            "them: 'rolling' drops just enough on each request, 'checkpoint' resets to the "
            "latest turn as a local model does, and only it honours compact_context. "
            "Ignored by local engines."
        ),
    )
    context_window: Optional[int] = Field(
        None,
        ge = 1,
        description = (
            "[x-unsloth] The external model's context window, in tokens. When "
            "Unsloth drops the oldest turns for a compaction_threshold, the prompt "
            "also leaves room for max_tokens within it, and max_tokens is lowered "
            "if it would leave the prompt less than half of the window. With "
            "context_overflow=truncate_oldest and no compaction_threshold, three "
            "quarters of this window is used as the threshold; when this field is "
            "also omitted, a vLLM, llama.cpp or Custom connection uses the window "
            "its server reports on /models."
        ),
    )
    openai_code_exec_container_id: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] OpenAI shell-tool container id from the prior response "
            "in the same chat thread. When set and `code_execution` is in "
            "`enabled_tools`, the next /v1/responses call uses "
            "environment.type='container_reference' so filesystem state "
            "persists across turns. Unset → environment.type='container_auto' "
            "and OpenAI creates a fresh container. Only meaningful for the "
            "OpenAI cloud + gpt-5.5 family path; ignored otherwise."
        ),
    )
    anthropic_code_exec_container_id: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] Anthropic code_execution container id from the prior "
            "response in the same chat thread. When set and `code_execution` "
            "is in `enabled_tools`, the next /v1/messages call carries a "
            "top-level `container` field so the model sees filesystem state "
            "from earlier turns. Unset → Anthropic auto-creates a fresh "
            "container. Stale ids surface a 4xx with a `container_expired` / "
            "`container_not_found` hint; the backend emits a synthetic "
            "`container_invalidated` _toolEvent so the next turn falls back "
            "to auto-create."
        ),
    )
    fast_mode: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Request priority service for ChatGPT subscription chats "
            "or fast generation for supported Anthropic models."
        ),
    )

    @model_validator(mode = "before")
    @classmethod
    def _null_openai_fields_are_omitted(cls, data: Any) -> Any:
        # Dropped, not coalesced: model_fields_set must not list them, or recommended sampling is skipped.
        if isinstance(data, dict) and any(
            data.get(name, ...) is None for name in _CHAT_NULL_IS_OMITTED_FIELDS
        ):
            data = {
                key: value
                for key, value in data.items()
                if value is not None or key not in _CHAT_NULL_IS_OMITTED_FIELDS
            }
        return data

    @model_validator(mode = "after")
    def _resolve_missing_tool_call_ids(self) -> "ChatCompletionRequest":
        """Fill a missing tool_call_id from the preceding assistant's tool calls; a user turn breaks the lookup."""
        # One forward pass with an index instead of an O(n^2) backward rescan.
        messages = self.messages
        # The first pass only feeds the second; when every tool_call_id is present there is nothing to do.
        for msg in messages:
            if msg.role == "tool" and not msg.tool_call_id:
                break
        else:
            return self

        # Pre-mark explicit ids so a missing-id sibling can't steal a claimed one.
        consumed: set[tuple[int, int]] = set()

        # Newest assistant call per explicit str id; within one assistant the first index wins.
        latest_by_id: dict = {}
        for asst_idx, msg in enumerate(messages):
            role = msg.role
            if role == "user":
                latest_by_id.clear()
            elif role == "assistant":
                if not msg.tool_calls:
                    continue
                here: set = set()
                for tc_idx, tc in enumerate(msg.tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id not in here:
                        here.add(tc_id)
                        latest_by_id[tc_id] = (asst_idx, tc_idx)
            elif role == "tool" and msg.tool_call_id:
                claimed = latest_by_id.get(msg.tool_call_id)
                if claimed is not None:
                    consumed.add(claimed)

        # Oldest first so the nearest is on top; a drained assistant never refills.
        stack: list = []
        for asst_idx, msg in enumerate(messages):
            role = msg.role
            if role == "user":
                stack.clear()
                continue
            if role == "assistant":
                if not msg.tool_calls:
                    continue
                in_order: deque = deque()
                by_name: dict = {}
                for tc_idx, tc in enumerate(msg.tool_calls):
                    if (asst_idx, tc_idx) in consumed or not isinstance(tc, dict):
                        continue
                    if not tc.get("id"):
                        continue
                    function = tc.get("function")
                    function_name = function.get("name") if isinstance(function, dict) else None
                    in_order.append(tc_idx)
                    # ``name`` is a ``str``, so only a ``str`` function name can match it.
                    if isinstance(function_name, str):
                        by_name.setdefault(function_name, deque()).append(tc_idx)
                if in_order:
                    stack.append((asst_idx, msg.tool_calls, in_order, by_name))
                continue
            if role != "tool" or msg.tool_call_id:
                continue
            picked = None
            while stack:
                frame_idx, tool_calls, in_order, by_name = stack[-1]
                while in_order and (frame_idx, in_order[0]) in consumed:
                    in_order.popleft()
                if not in_order:
                    stack.pop()
                    continue
                # Match by name anywhere in this assistant, else take its first remaining call.
                chosen = None
                if msg.name:
                    named = by_name.get(msg.name)
                    if named is not None:
                        while named and (frame_idx, named[0]) in consumed:
                            named.popleft()
                        if named:
                            chosen = named.popleft()
                if chosen is None:
                    chosen = in_order.popleft()
                consumed.add((frame_idx, chosen))
                picked = tool_calls[chosen].get("id")
                break
            if picked is None:
                import secrets as _secrets
                picked = f"call_{_secrets.token_hex(8)}"
            msg.tool_call_id = picked
        return self

    @model_validator(mode = "after")
    def _promote_extra_audio(self) -> "ChatCompletionRequest":
        """Every capability, size and routing check keys on audio_base64, so fill it from extras."""
        extra = [clip for clip in self.extra_audio_base64 or [] if clip]
        if not self.audio_base64 and extra:
            self.audio_base64 = extra.pop(0)
        self.extra_audio_base64 = extra or None
        return self

    @model_validator(mode = "after")
    def _map_thinking_to_enable_thinking(self) -> "ChatCompletionRequest":
        return resolve_thinking_onto_enable_thinking(self)

    @field_validator("sandbox_level", mode = "before")
    @classmethod
    def _coerce_sandbox_level(cls, value: Any) -> Any:
        return _normalize_sandbox_level(value)

    @field_validator("permission_mode", mode = "before")
    @classmethod
    def _coerce_permission_mode(cls, value: Any) -> Any:
        # Unknown mode degrades to 'ask' instead of a 422.
        return _normalize_permission_mode(value)

    @model_validator(mode = "after")
    def _fold_full_permission_into_bypass(self) -> "ChatCompletionRequest":
        """Fold 'full' into bypass before route guards, else full requests trip confirm-gate rejections."""
        if self.permission_mode == "full":
            self.bypass_permissions = True
        elif self.bypass_permissions:
            # Legacy bypass callers map onto Full access (mirrors the tool loop).
            self.permission_mode = "full"
        elif self.permission_mode == "off":
            self._off_confirm_opt_out = (
                "confirm_tool_calls" in self.model_fields_set and self.confirm_tool_calls is False
            )
            # "Off" never prompts, so route guards must see confirm disabled.
            self.confirm_tool_calls = False
        elif (
            self.permission_mode is None
            and self.confirm_tool_calls is True
            and not (self.provider_id or self.provider_type)
        ):
            # Explicit confirm_tool_calls=True with no mode means "ask", not the weaker "auto" default.
            self.permission_mode = "ask"
        elif (
            self.permission_mode == "ask"
            and self.confirm_tool_calls is None
            and not (self.provider_id or self.provider_type)
            and (self.enable_tools is True or bool(self.mcp_enabled))
        ):
            # Self-enable only if the flag is unset and the Unsloth tool loop is requested, not for passthrough or external providers; auto stays unfolded.
            self.confirm_tool_calls = True
        return self


class ChatCountTokensRequest(ReasoningControlsRequest):
    """Count prompt tokens for a local chat without generating."""

    model_config = {"extra": "allow"}

    # Must be declared: extra = "allow" would let a request body set what only the scheduler may.
    _scheduled_memory: Optional[dict] = PrivateAttr(default = None)
    _scheduled_memory_limit: Optional[int] = PrivateAttr(default = None)

    model: str = Field(
        "default",
        description = "Model identifier (informational; the active model is used)",
    )
    messages: list[ChatMessage] = Field(
        ...,
        description = "Conversation messages in OpenAI chat form",
    )
    max_tokens: Optional[int] = Field(None, ge = 1)
    reserve_output_tokens: Optional[int] = Field(
        None,
        ge = 0,
        strict = True,
        description = "Include available_output_tokens and fits_context for this reply budget, "
        "including reasoning. Checks the rendered prompt without generating.",
    )
    context_overflow: Optional[Literal["error", "truncate_middle", "truncate_oldest"]] = None
    context_policy: Optional[Literal["checkpoint", "rolling"]] = None
    compaction_headroom_ratio: Optional[float] = Field(None, ge = 0.0, le = 0.9)
    compaction_percent: Optional[int] = Field(None, ge = 10, le = 100)
    tools: Optional[list[dict]] = Field(
        None,
        description = "Optional OpenAI tool definitions included in the prompt",
    )
    enable_tools: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Enable tool calling for supported models",
    )
    enabled_tools: Optional[list[str]] = Field(
        None,
        description = "[x-unsloth] List of enabled built-in tool names",
    )
    _canonical_enabled_tools = field_validator("enabled_tools")(_canonical_tool_names)
    mcp_enabled: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Append tools from every enabled MCP server",
    )
    mcp_server_ids: Optional[list[Annotated[str, Field(max_length = 256)]]] = Field(
        None,
        max_length = 64,
        description = "[x-unsloth] Only these MCP servers' tools, when mcp_enabled is true",
    )
    deep_research_armed: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Offer the deep_research handoff tool. Its schema is in the prompt "
            "whenever the composer armed research, so the count carries it too."
        ),
    )
    thread_id: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] The thread being counted. A thread with a conversation archive puts "
            "search_conversation and its compaction nudge in the prompt, so the count needs "
            "the same id the completion sends to price them."
        ),
    )
    session_id: Optional[str] = Field(
        None,
        description = (
            "[x-unsloth] The tool session the completion sends. A project's chosen working "
            "folder adds a sentence to the tool nudge, so the count needs it to price that."
        ),
    )
    rag_scope: Optional[dict] = Field(
        None,
        description = "[x-unsloth] Hidden RAG retrieval scope for search_knowledge_base",
    )
    auto_heal_tool_calls: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Strip leaked tool-call markup from replayed history",
    )
    studio_tool_history: Optional[bool] = Field(
        None,
        description = (
            "[x-unsloth] Mirrors ChatCompletionRequest: the replayed tool calls came from "
            "Unsloth's local tool loop, so _takes_tool_passthrough routes the count the way "
            "it routes the completion. Declared rather than left to extra='allow', which "
            "coerces nothing and would read the string 'false' as a claim of ownership."
        ),
    )
    permission_mode: Optional[str] = Field(
        None,
        description = "[x-unsloth] Permission level the completion would send. 'full' swaps the "
        "python/terminal descriptions for the unsandboxed pair and adds a sentence to the tool "
        "nudge; 'ask' holds the tool loop's first-pass retrieval behind its confirmation gate, so "
        "a pending turn under a retrieval scope is countable. A count that omits this prices a "
        "prompt the completion will not send, or declines one it could have priced.",
    )
    sandbox_level: Literal["high", "low"] = Field(
        "high",
        description = _SANDBOX_LEVEL_DESCRIPTION,
    )
    bypass_permissions: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Equivalent of permission_mode='full'. Declared explicitly (not "
        "left to extra='allow') so an omitted flag reads as None instead of raising AttributeError.",
    )

    confirm_tool_calls: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Whether the completion's tool loop would gate each call. "
        "Declared so it is typed and folded into permission_mode as it is on a completion.",
    )
    max_tool_calls_per_message: Optional[int] = Field(
        None,
        ge = 0,
        description = "[x-unsloth] Tool-call budget the completion would send. Zero suppresses the "
        "tool loop, so a count that never sees it prices a catalog the relay does not render.",
    )
    breakdown: bool = Field(
        False,
        description = "[x-unsloth] Also split the total into system, tools (schemas and the tool "
        "nudge) and messages, and return the rendered prompt (GGUF only; null elsewhere). Studio's "
        "/context. Costs two more renders.",
    )

    @field_validator("sandbox_level", mode = "before")
    @classmethod
    def _coerce_sandbox_level(cls, value: Any) -> Any:
        return _normalize_sandbox_level(value)

    @field_validator("permission_mode", mode = "before")
    @classmethod
    def _coerce_permission_mode(cls, value: Any) -> Any:
        return _normalize_permission_mode(value)

    # Uses the completion path's own function, not a copy, so counts render replayed tool history alike.
    _resolve_missing_tool_call_ids = model_validator(mode = "after")(
        ChatCompletionRequest._resolve_missing_tool_call_ids
    )

    @model_validator(mode = "after")
    def _fold_full_permission_into_bypass(self) -> "ChatCountTokensRequest":
        """Prompt builders read only the bypass flag, so 'full' must set it."""
        if self.permission_mode == "full":
            self.bypass_permissions = True
        elif self.bypass_permissions:
            self.permission_mode = "full"
        elif self.permission_mode is None and self.confirm_tool_calls is True:
            # confirm_tool_calls=true maps to permission_mode 'ask', which the loop's retrieval gate keys on.
            self.permission_mode = "ask"
        return self


class ToolConfirmRequest(BaseModel):
    session_id: Optional[str] = None
    approval_id: Optional[str] = None
    decision: Literal["allow", "deny"] = "deny"
    permission_mode: Optional[Literal["full"]] = None

    @model_validator(mode = "after")
    def _check_full_access_upgrade(self):
        if self.permission_mode == "full" and (self.decision != "allow" or not self.session_id):
            raise ValueError("A Full access upgrade requires Allow and the exact chat session")
        return self


class BrowserActionResultRequest(BaseModel):
    """What the chat tab's browser did for one ``browser_action`` (``state.browser_actions``)."""

    session_id: Optional[str] = None
    action_id: str = Field(min_length = 1, max_length = 64)
    result: dict[str, Any]


class NetworkDecisionRequest(BaseModel):
    session_id: Optional[str] = None
    request_id: str = Field(min_length = 1, max_length = 64)
    decision: Literal["allow", "always", "deny"]
    clicked: bool = False
    source_message_id: Optional[str] = Field(default = None, max_length = 512)


class NetworkSitesRequest(BaseModel):
    hosts: list[Annotated[str, Field(max_length = 253)]] = Field(max_length = 8)


class ToolApprovalStatusRequest(BaseModel):
    """Ask whether one approval is still waiting. Takes the id rather than listing them, so a
    caller can only ask about an approval it already holds and cannot enumerate anyone else's."""

    session_id: Optional[str] = None
    approval_id: Optional[str] = None


class OpenAIContainerRequest(BaseModel):
    """Shared body for the OpenAI container endpoints (list / create / delete).

    Carries a saved provider ID or one-time encrypted API key plus base URL so
    the route can proxy to the user's account.
    """

    provider_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Saved OpenAI provider config whose stored key may be used.",
    )
    encrypted_api_key: Optional[str] = Field(
        None,
        description = "[x-unsloth] Optional RSA-encrypted OpenAI API key override.",
    )
    provider_base_url: Optional[str] = Field(
        None,
        description = "[x-unsloth] OpenAI base URL. Only api.openai.com is supported; non-cloud bases are rejected with 400.",
    )


class CreateOpenAIContainerBody(OpenAIContainerRequest):
    name: str = Field(
        ...,
        min_length = 1,
        max_length = 256,
        description = "Human-readable container name. Surfaces in the picker UI.",
    )
    ttl_minutes: int = Field(
        20,
        ge = 1,
        le = 20,
        description = (
            "Idle-timeout TTL the new container will inherit (anchor="
            "last_active_at). OpenAI hard-caps this at 20 minutes and "
            "rejects larger values with integer_above_max_value."
        ),
    )


class DeleteOpenAIContainerBody(OpenAIContainerRequest):
    container_id: str = Field(
        ...,
        description = "OpenAI container id (cntr_...) to delete.",
    )


class OpenAIContainerSummary(BaseModel):
    """One row from GET /v1/containers, reshaped for the UI."""

    id: str
    name: Optional[str] = None
    created_at: Optional[int] = None
    last_active_at: Optional[int] = None
    expires_after_minutes: Optional[int] = None
    status: Optional[str] = None


class ListOpenAIContainersResponse(BaseModel):
    containers: list[OpenAIContainerSummary]


class ChoiceDelta(BaseModel):
    """Delta content for a streaming chunk."""

    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    audio: Optional[dict] = None


OpenAIFinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]


class ChunkChoice(BaseModel):
    """A single choice in a streaming chunk."""

    index: int = 0
    delta: ChoiceDelta
    finish_reason: Optional[OpenAIFinishReason] = None
    logprobs: Optional[dict] = None


class ChatCompletionChunk(BaseModel):
    """A single SSE chunk in OpenAI streaming format."""

    id: str = Field(default_factory = lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory = lambda: int(time.time()))
    model: str = "default"
    choices: list[ChunkChoice]
    usage: Optional[CompletionUsage] = None
    timings: Optional[dict] = None
    context_truncated: Optional[dict] = None


class CompletionMessage(BaseModel):
    """The assistant's complete response message."""

    role: Literal["assistant"] = "assistant"
    # ``None`` on a pure tool-call turn (OpenAI content=null); string otherwise.
    content: Optional[str] = None
    refusal: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    audio: Optional[dict] = None


class CompletionChoice(BaseModel):
    """A single choice in a non-streaming response."""

    index: int = 0
    message: CompletionMessage
    finish_reason: OpenAIFinishReason = "stop"
    logprobs: Optional[dict] = None


class CompletionUsage(BaseModel):
    """Token usage statistics (approximate)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Studio tool loops: final pass's prompt + completion (total_tokens sums every pass's completion).
    context_tokens: Optional[int] = None
    prior_tool_prompts: Optional[dict[str, int]] = None
    prompt_tokens_details: Optional[dict] = Field(
        default_factory = lambda: {"cached_tokens": 0, "audio_tokens": 0}
    )
    completion_tokens_details: Optional[dict] = Field(
        default_factory = lambda: {
            "reasoning_tokens": 0,
            "audio_tokens": 0,
            "accepted_prediction_tokens": 0,
            "rejected_prediction_tokens": 0,
        }
    )

    @model_serializer(mode = "wrap")
    def _omit_unset_context_tokens(self, handler):
        # Only tool loops set it; elsewhere the OpenAI usage object stays byte-identical.
        data = handler(self)
        if isinstance(data, dict):
            for name in ("context_tokens", "prior_tool_prompts"):
                if data.get(name) is None:
                    data.pop(name, None)
        return data


class ChatCompletion(BaseModel):
    """Non-streaming chat completion response."""

    id: str = Field(default_factory = lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory = lambda: int(time.time()))
    model: str = "default"
    choices: list[CompletionChoice]
    usage: CompletionUsage = Field(default_factory = CompletionUsage)
    system_fingerprint: Optional[str] = None


class ResponsesInputTextPart(BaseModel):
    """Text content part in a Responses API message (type=input_text)."""

    type: Literal["input_text"]
    text: str


class ResponsesInputImagePart(BaseModel):
    """Image content part in a Responses API message (type=input_image)."""

    type: Literal["input_image"]
    image_url: str = Field(..., description = "data:image/png;base64,... or https://...")
    detail: Optional[Literal["auto", "low", "high", "original"]] = "auto"


class ResponsesOutputTextPart(BaseModel):
    """Assistant ``output_text`` content part replayed on subsequent turns.

    Clients looping on a stateless Responses endpoint round-trip prior assistant
    messages as ``output_text`` parts; we keep the text and ignore the
    annotations/logprobs when flattening into Chat Completions.
    """

    type: Literal["output_text"]
    text: str
    annotations: Optional[list] = None
    logprobs: Optional[list] = None

    model_config = {"extra": "allow"}


class ResponsesUnknownContentPart(BaseModel):
    """Catch-all for unmodelled content-part types.

    Keeps validation green for newer part types (e.g. ``input_audio``) so an unrelated turn
    is never answered with a 422 schema dump. Normalisation then refuses the part by name,
    the way ``UnknownContentPart`` is refused on the Chat Completions side: landing here
    means the part was understood well enough to say what it is, not that it can be served.
    """

    type: str

    model_config = {"extra": "allow"}


ResponsesContentPart = Union[
    ResponsesInputTextPart,
    ResponsesInputImagePart,
    ResponsesOutputTextPart,
    ResponsesUnknownContentPart,
]


class ResponsesInputMessage(BaseModel):
    """A single message in the Responses API input array."""

    type: Optional[Literal["message"]] = None
    role: Literal["system", "user", "assistant", "developer"]
    content: Union[str, list[ResponsesContentPart]]

    # Codex requires its `phase` field round-tripped on assistant messages.
    model_config = {"extra": "allow"}


class ResponsesFunctionCallInputItem(BaseModel):
    """A prior assistant function_call replayed in a multi-turn Responses input.

    Tool calls are top-level input items (not nested), correlated by ``call_id``.
    """

    type: Literal["function_call"]
    id: Optional[str] = Field(None, description = "Item id assigned by the server (e.g. fc_...)")
    call_id: str = Field(
        ...,
        description = "Correlation id matching a function_call_output on the next turn.",
    )
    name: str
    namespace: Optional[str] = None
    arguments: str = Field(..., description = "JSON string of the arguments the model produced.")
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class ResponsesFunctionCallOutputInputItem(BaseModel):
    """A tool result supplied by the client for a prior function_call.

    Replaces Chat Completions' ``role="tool"`` message. Correlated to its
    originating call by ``call_id``.
    """

    type: Literal["function_call_output"]
    id: Optional[str] = None
    # Codex sends untrusted context (e.g. goal_objective) as a named output with no call_id.
    call_id: Optional[str] = None
    name: Optional[str] = None
    namespace: Optional[str] = None
    output: Union[str, list] = Field(
        ..., description = "String or content-array result of the tool call."
    )
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class ResponsesCustomToolCallInputItem(BaseModel):
    """A prior assistant custom_tool_call replayed by a Responses client."""

    type: Literal["custom_tool_call"]
    id: Optional[str] = None
    call_id: str
    name: str
    input: str = Field(..., description = "Raw freeform input the model produced.")
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class ResponsesCustomToolCallOutputInputItem(BaseModel):
    """A client result for a prior custom_tool_call."""

    type: Literal["custom_tool_call_output"]
    id: Optional[str] = None
    call_id: str
    output: Union[str, list]
    status: Optional[Literal["in_progress", "completed", "incomplete"]] = None


class ResponsesUnknownInputItem(BaseModel):
    """Catch-all for unmodelled Responses input item types.

    Covers ``reasoning`` items and future types, so unrelated turns don't 422.
    Normalisation replays reasoning text, refuses ``item_reference``, drops the rest.
    """

    type: str

    model_config = {"extra": "allow"}


def _responses_input_item_discriminator(v: Any) -> str:
    """Explicit discriminator, since pydantic smart-union misreports errors when a strict Literal misses."""
    if isinstance(v, dict):
        t = v.get("type")
        r = v.get("role")
    else:
        t = getattr(v, "type", None)
        r = getattr(v, "role", None)
    if t == "function_call":
        return "function_call"
    if t == "function_call_output":
        return "function_call_output"
    if t == "custom_tool_call":
        return "custom_tool_call"
    if t == "custom_tool_call_output":
        return "custom_tool_call_output"
    if r is not None or t == "message":
        return "message"
    return "unknown"


ResponsesInputItem = Annotated[
    Union[
        Annotated[ResponsesInputMessage, Tag("message")],
        Annotated[ResponsesFunctionCallInputItem, Tag("function_call")],
        Annotated[ResponsesFunctionCallOutputInputItem, Tag("function_call_output")],
        Annotated[ResponsesCustomToolCallInputItem, Tag("custom_tool_call")],
        Annotated[ResponsesCustomToolCallOutputInputItem, Tag("custom_tool_call_output")],
        Annotated[ResponsesUnknownInputItem, Tag("unknown")],
    ],
    Discriminator(_responses_input_item_discriminator),
]


class ResponsesFunctionTool(BaseModel):
    """Flat function-tool definition for the Responses API request.

    Unlike Chat Completions (nested under a ``"function"`` key), this uses a flat
    shape with ``type``/``name``/``description``/``parameters``/``strict`` at top level.
    """

    type: Literal["function"]
    name: str
    description: Optional[str] = None
    parameters: Optional[dict] = None
    strict: Optional[bool] = None


class ResponsesRequest(BaseModel):
    """OpenAI Responses API request."""

    _valid_unicode = model_validator(mode = "before")(valid_unicode)

    model: str = Field("default", description = "Model identifier")
    input: Union[str, list[ResponsesInputItem]] = Field(
        default = [],
        description = "Input text or list of messages / function_call / function_call_output items",
    )
    instructions: Optional[str] = Field(None, description = "System / developer instructions")
    temperature: Optional[float] = Field(None, ge = 0.0, le = 2.0)
    top_p: Optional[float] = Field(None, ge = 0.0, le = 1.0)
    seed: Optional[int] = Field(
        None,
        ge = -(2**63),
        le = 2**64 - 1,
        description = "[x-unsloth] Best-effort deterministic sampling seed.",
    )
    max_output_tokens: Optional[int] = Field(None, ge = 1)
    stream: bool = Field(False, description = "Whether to stream the response via SSE")

    # Plain dict list so built-in tool shapes round-trip without validation errors.
    tools: Optional[list[dict]] = Field(
        None,
        description = (
            "Responses-shape tool definitions. Function tools and Codex's "
            "custom `apply_patch` are translated to the Chat Completions nested "
            "shape before being forwarded to llama-server; other tool types "
            "(built-in web_search, file_search, mcp, ...) are accepted for SDK "
            "compatibility but ignored on the llama-server passthrough."
        ),
    )
    tool_choice: Optional[Any] = Field(
        None,
        description = (
            "'auto' | 'required' | 'none' | {'type': 'function', 'name': ...} — "
            "the Responses-shape forcing object is translated to the Chat "
            "Completions nested shape internally."
        ),
    )
    parallel_tool_calls: Optional[bool] = None

    previous_response_id: Optional[str] = None
    store: Optional[bool] = None
    metadata: Optional[dict] = None
    truncation: Optional[Any] = None
    user: Optional[str] = None
    text: Optional[Any] = None
    reasoning: Optional[Any] = None

    model_config = {"extra": "allow"}


class ResponsesOutputTextContent(BaseModel):
    """A text content block inside an output message."""

    type: Literal["output_text"] = "output_text"
    text: str
    annotations: list = Field(default_factory = list)


class ResponsesOutputMessage(BaseModel):
    """An output message in the Responses API response."""

    type: Literal["message"] = "message"
    id: str = Field(default_factory = lambda: f"msg_{uuid.uuid4().hex[:12]}")
    status: Literal["completed", "in_progress", "incomplete"] = "completed"
    role: Literal["assistant"] = "assistant"
    content: list[ResponsesOutputTextContent] = Field(default_factory = list)


class ResponsesOutputReasoningContent(BaseModel):
    """A reasoning text content block inside a reasoning output item."""

    type: Literal["reasoning_text"] = "reasoning_text"
    text: str


class ResponsesOutputReasoning(BaseModel):
    """A top-level reasoning output item in the Responses API response."""

    type: Literal["reasoning"] = "reasoning"
    id: str = Field(default_factory = lambda: f"rs_{uuid.uuid4().hex[:12]}")
    status: Literal["completed", "in_progress", "incomplete"] = "completed"
    summary: list = Field(default_factory = list)
    content: Optional[list[ResponsesOutputReasoningContent]] = None


class ResponsesOutputFunctionCall(BaseModel):
    """A function-call output item in the Responses API response.

    Each tool call is its own top-level ``output`` item, correlated via ``call_id``.
    """

    type: Literal["function_call"] = "function_call"
    id: str = Field(default_factory = lambda: f"fc_{uuid.uuid4().hex[:12]}")
    call_id: str
    name: str
    namespace: Optional[str] = None
    arguments: str = Field(..., description = "JSON string of the arguments the model produced.")
    status: Literal["completed", "in_progress", "incomplete"] = "completed"

    @model_serializer(mode = "wrap")
    def _omit_unset_namespace(self, handler):
        data = handler(self)
        if isinstance(data, dict) and data.get("namespace") is None:
            data.pop("namespace", None)
        return data


class ResponsesOutputCustomToolCall(BaseModel):
    """A freeform custom-tool call returned by the Responses API."""

    type: Literal["custom_tool_call"] = "custom_tool_call"
    id: str = Field(default_factory = lambda: f"ctc_{uuid.uuid4().hex[:12]}")
    call_id: str
    name: str
    input: str
    status: Literal["completed", "in_progress", "incomplete"] = "completed"


ResponsesOutputItem = Union[
    ResponsesOutputMessage,
    ResponsesOutputReasoning,
    ResponsesOutputFunctionCall,
    ResponsesOutputCustomToolCall,
]


class ResponsesUsage(BaseModel):
    """Token usage for a Responses API response (input_tokens, not prompt_tokens)."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    # {"cached_tokens": n}: prompt tokens the server reused from its cache, when it said.
    input_tokens_details: Optional[dict[str, int]] = None
    output_tokens_details: dict[str, int] = Field(default_factory = lambda: {"reasoning_tokens": 0})


class ResponsesResponse(BaseModel):
    """Top-level Responses API response object."""

    id: str = Field(default_factory = lambda: f"resp_{uuid.uuid4().hex[:12]}")
    object: Literal["response"] = "response"
    created_at: int = Field(default_factory = lambda: int(time.time()))
    status: Literal["completed", "in_progress", "incomplete", "failed"] = "completed"
    model: str = "default"
    output: list[ResponsesOutputItem] = Field(default_factory = list)
    usage: ResponsesUsage = Field(default_factory = ResponsesUsage)
    error: Optional[Any] = None
    incomplete_details: Optional[Any] = None
    instructions: Optional[str] = None
    metadata: dict = Field(default_factory = dict)
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    previous_response_id: Optional[str] = None
    text: Optional[Any] = None
    tool_choice: Optional[Any] = None
    tools: list = Field(default_factory = list)
    truncation: Optional[Any] = None


class AnthropicTextBlock(BaseModel):
    type: Literal["text"]
    text: str


class AnthropicImageSource(BaseModel):
    type: Literal["base64", "url"]
    media_type: Optional[str] = None
    data: Optional[str] = None
    url: Optional[str] = None


class AnthropicImageBlock(BaseModel):
    type: Literal["image"]
    source: AnthropicImageSource


class AnthropicToolUseBlock(BaseModel):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict


class AnthropicToolResultBlock(BaseModel):
    type: Literal["tool_result"]
    tool_use_id: str
    content: Union[str, list] = ""
    is_error: Optional[bool] = None

    @field_validator("content", mode = "before")
    @classmethod
    def _coerce_null_content(cls, v):
        # Null tool result content would 400 on the str|list union.
        return "" if v is None else v


# Unknown block types are accepted; the converter renders them if it can, else drops them.
_KNOWN_ANTHROPIC_BLOCK_TYPES = frozenset(
    {"text", "image", "tool_use", "tool_result", "thinking", "redacted_thinking"}
)
# The converter drops thinking blocks from user content, which would lose the turn.
_USER_ANTHROPIC_BLOCK_TYPES = frozenset(
    {"text", "image", "tool_use", "tool_result", "search_result", "document"}
)


class AnthropicUnknownBlock(BaseModel):
    type: str
    model_config = {"extra": "allow"}

    @field_validator("type")
    @classmethod
    def _only_unknown_types(cls, v):
        # Known types go to their typed models so a malformed one still fails; this only catches the rest.
        if v in _KNOWN_ANTHROPIC_BLOCK_TYPES:
            raise ValueError("known block type handled by its typed model")
        return v


class AnthropicThinkingBlock(BaseModel):
    # Clients replay thinking blocks with tool results, so accept them; conversion then drops them.
    type: Literal["thinking"]
    thinking: str = ""
    signature: str = ""
    model_config = {"extra": "allow"}


class AnthropicRedactedThinkingBlock(BaseModel):
    type: Literal["redacted_thinking"]
    data: str = ""
    model_config = {"extra": "allow"}


AnthropicContentBlock = Union[
    AnthropicTextBlock,
    AnthropicImageBlock,
    AnthropicToolUseBlock,
    AnthropicToolResultBlock,
    AnthropicThinkingBlock,
    AnthropicRedactedThinkingBlock,
    AnthropicUnknownBlock,
]


def _anthropic_content_to_system_text(content: Any) -> str:
    """Convert misplaced system message content into Anthropic system text."""
    if content is None:  # null content must not become the literal "None"
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
                    continue
            if block is not None:
                parts.append(str(block))
        return "\n\n".join(part for part in parts if part)
    return str(content)


def _merge_anthropic_system(system: Any, additions: list[str]) -> Any:
    if not additions:
        return system

    addition_blocks = [{"type": "text", "text": text} for text in additions if text.strip()]
    if not addition_blocks:
        return system

    if system is None:
        return addition_blocks[0]["text"] if len(addition_blocks) == 1 else addition_blocks
    if isinstance(system, str):
        return "\n\n".join([system, *[block["text"] for block in addition_blocks]])
    if isinstance(system, list):
        return [*system, *addition_blocks]
    return system


def _block_type(block: Any) -> Any:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def _reject_anthropic_system_media(content: Any) -> None:
    blocks = content if isinstance(content, (list, tuple)) else (content,)
    for block in blocks:
        kind = _block_type(block)
        if kind in ("image", "document"):
            raise ValueError(
                f'"{kind}" blocks are not valid in "system"; send them in a user message.'
            )


def _system_note(text: str) -> str:
    if text.lstrip().startswith("<system-reminder>"):
        return text
    return f"<system-reminder>\n{text}\n</system-reminder>"


def _as_blocks(content: Any) -> Optional[list]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content) if isinstance(content, list) else None


def _with_user_note(message: dict, note: str, *, first: bool) -> Optional[dict]:
    """Copy of a user turn with a text block added; None for malformed content, left for validation to reject."""
    blocks = _as_blocks(message.get("content"))
    if blocks is None:
        return None
    block = {"type": "text", "text": note}
    if blocks and all(_block_type(b) == "tool_result" for b in blocks):
        # As a text block it would start a new user query (templates drop the reasoning before it); MCP image envelopes stay last.
        index = 0 if first else len(blocks) - 1
        result = blocks[index] if isinstance(blocks[index], dict) else blocks[index].model_dump()
        inner = result.get("content")
        inner = [] if inner is None else _as_blocks(inner)
        if inner is None:
            return None
        blocks[index] = {**result, "content": [block, *inner]}
        return {**message, "content": blocks}
    return {**message, "content": [block, *blocks] if first else [*blocks, block]}


_CLAUDE_STYLE_REMINDER_SUFFIX = (
    " output style is active. Remember to follow the specific guidelines for this style."
)


def _is_repeated_claude_style_reminder(text: str, retained_system: list[str]) -> bool:
    """Drop an exact standalone style reminder already retained; never dedupe other user or tool text."""
    if not text.endswith(_CLAUDE_STYLE_REMINDER_SUFFIX):
        return False
    style = text[: -len(_CLAUDE_STYLE_REMINDER_SUFFIX)]
    if not style or "\n" in style or "\r" in style:
        return False
    heading = f"# Output Style: {style}"
    return any(heading in part.splitlines() for part in retained_system) and any(
        text in part.split("\n\n") for part in retained_system
    )


class AnthropicMessage(BaseModel):
    _valid_unicode = model_validator(mode = "before")(valid_unicode)

    role: Literal["user", "assistant"]
    content: Union[str, list[AnthropicContentBlock]]

    @model_validator(mode = "before")
    @classmethod
    def _normalize_content(cls, data):
        # Assistant: null content becomes empty. User: stay strict, rejecting null and unconvertible blocks so no input is silently dropped.
        if not isinstance(data, dict):
            return data
        content = data.get("content")
        if data.get("role") == "assistant":
            # Only an explicit null; a missing key still 400s.
            if "content" in data and content is None:
                return {**data, "content": ""}
            return data
        if isinstance(content, list):
            for block in content:
                btype = (
                    block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
                )
                # True if auto-load may run; guards keep invalid requests from loading. Reads configured setting, not effective TTL: residency stops unloads, not reloads.
                if not isinstance(btype, str) or btype not in _USER_ANTHROPIC_BLOCK_TYPES:
                    raise ValueError(f"unsupported content block type {btype!r} in a user message")
                # Unreadable documents degrade to a note only inside a tool result.
                if btype == "document":
                    source = (
                        block.get("source")
                        if isinstance(block, dict)
                        else getattr(block, "source", None)
                    )
                    stype = source.get("type") if isinstance(source, dict) else None
                    pdf = stype == "base64" and source.get("media_type") == "application/pdf"
                    if stype not in ("text", "content") and not pdf:
                        raise ValueError(
                            f"unsupported document source type {stype!r}: only text, content "
                            "and base64 PDF documents can be read"
                        )
        return data


class AnthropicTool(BaseModel):
    # User-defined tools carry input_schema; server and Anthropic-schema client tools use type/name.
    type: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None
    input_schema: Optional[dict] = None
    model_config = {"extra": "allow"}


class AnthropicThinkingConfig(BaseModel):
    # str, not Literal: Claude Code sends adaptive tiers; only "disabled" means off.
    type: str = "enabled"
    # Forwarded to llama-server as thinking_budget_tokens when thinking is on.
    budget_tokens: Optional[int] = None
    model_config = {"extra": "allow"}


_ANTHROPIC_EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "max", "xhigh"})


class AnthropicMessagesRequest(BaseModel):
    model: str = "default"
    max_tokens: Optional[int] = None
    messages: list[AnthropicMessage]
    system: Optional[Union[str, list]] = None
    tools: Optional[list[AnthropicTool]] = None
    tool_choice: Optional[Any] = None
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    seed: Optional[int] = Field(
        None,
        ge = -(2**63),
        le = 2**64 - 1,
        description = "[x-unsloth] Best-effort deterministic sampling seed.",
    )
    stop_sequences: Optional[list[str]] = None
    metadata: Optional[dict] = None
    # [x-unsloth] extensions mirroring the OpenAI endpoint convenience fields
    min_p: Optional[float] = Field(
        None, ge = 0.0, le = 1.0, description = "[x-unsloth] Min-p sampling threshold"
    )
    repetition_penalty: Optional[float] = Field(
        None, ge = 1.0, le = 2.0, description = "[x-unsloth] Repetition penalty"
    )
    presence_penalty: Optional[float] = Field(
        None, ge = 0.0, le = 2.0, description = "[x-unsloth] Presence penalty"
    )
    enable_tools: Optional[bool] = None
    enabled_tools: Optional[list[str]] = None
    _canonical_enabled_tools = field_validator("enabled_tools")(_canonical_tool_names)
    thinking: Optional[AnthropicThinkingConfig] = None
    # These win over `thinking` when both are present.
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "max", "xhigh"]
    ] = None
    preserve_thinking: Optional[bool] = None
    # Claude Code sends the effort tier here, never in reasoning_effort.
    output_config: Optional[dict] = None
    session_id: Optional[str] = None
    thread_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Conversation ID for scoping stateful tool sessions (e.g. stdio MCP); stays per-thread where session_id may be shared project-wide.",
    )
    cancel_id: Optional[str] = None
    bypass_permissions: Optional[bool] = Field(
        False,
        description = "[x-unsloth] Bypass Permissions: when true, disable the python/terminal execution sandbox (safety checks, command blocklist, resource limits) for server-side tool calls. Secret env vars are still stripped. Declared explicitly (not relied on via extra='allow') so omitted requests default to False instead of raising AttributeError.",
    )
    permission_mode: Optional[str] = Field(
        None,
        description = "[x-unsloth] Permission level for local tool calls: 'ask' pauses every call, 'auto' ('Approve for me') only pauses calls detected as high risk, 'off' ('Run automatically') never pauses while Python and Terminal run in the OS sandbox and otherwise pauses their high-risk calls in a streaming UI chat, 'full' equals bypass_permissions=true. Unset defaults to 'auto' for the per-call gate; a non-streaming request without an explicit mode runs the loop. An unrecognized value (e.g. from a newer client) is treated as 'ask'. Declared explicitly so omitted requests default to None instead of raising AttributeError.",
    )
    sandbox_level: Literal["high", "low"] = Field(
        "high",
        description = _SANDBOX_LEVEL_DESCRIPTION,
    )
    auto_heal_tool_calls: Optional[bool] = Field(
        True,
        description = "[x-unsloth] Auto-detect and fix malformed tool calls from model output (mirrors the Chat Completions field; applies to the client-tool passthrough).",
    )
    nudge_tool_calls: Optional[bool] = Field(
        None,
        description = "[x-unsloth] Opt-in tool-call recovery; mirrors the Chat Completions nudge_tool_calls field and defaults off.",
    )
    model_config = {"extra": "allow"}
    _message_ordinals: Optional[list[int]] = PrivateAttr(default = None)
    _omitted_thinking_is_off: bool = PrivateAttr(default = False)

    @field_validator("system")
    @classmethod
    def _system_holds_text_only(cls, value):
        _reject_anthropic_system_media(value)
        return value

    @model_validator(mode = "after")
    def _effort_from_output_config(self) -> "AnthropicMessagesRequest":
        if self.reasoning_effort is not None or not isinstance(self.output_config, dict):
            return self
        # Claude Code sends output_config.effort even with thinking off; do not re-enable it.
        if self.resolved_enable_thinking() is not True:
            return self
        effort = self.output_config.get("effort")
        if isinstance(effort, str) and effort in _ANTHROPIC_EFFORT_LEVELS:
            self.reasoning_effort = effort
        return self

    def resolved_enable_thinking(self) -> Optional[bool]:
        """Effective on/off, preferring the x-unsloth field over `thinking`."""
        if self.enable_thinking is not None:
            return self.enable_thinking
        if self.thinking is not None:
            return self.thinking.type != "disabled"
        # Omitted means the model default, as on Anthropic's API.
        return False if self._omitted_thinking_is_off else None

    @model_validator(mode = "before")
    @classmethod
    def normalize_system_messages(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        messages = data.get("messages")
        if not isinstance(messages, list):
            return data

        normalized_messages: list[Any] = []
        system_additions: list[str] = []
        retained_system = [_anthropic_content_to_system_text(data.get("system"))]
        pending: list[str] = []
        changed = False

        for message in messages:
            if isinstance(message, dict) and message.get("role") == "system":
                content = message.get("content", "")
                _reject_anthropic_system_media(content)
                text = _anthropic_content_to_system_text(content)
                changed = True
                if _is_repeated_claude_style_reminder(text, retained_system):
                    continue
                retained_system.append(text)
                previous = normalized_messages[-1] if normalized_messages else None
                if previous is None or not text.strip():
                    system_additions.append(text)
                elif isinstance(previous, dict) and previous.get("role") == "user":
                    # Hoisted, it renders above the tools: claude's per-session env message broke every new session's cache.
                    folded = _with_user_note(previous, _system_note(text), first = False)
                    if folded is None:
                        system_additions.append(text)
                    else:
                        normalized_messages[-1] = folded
                else:
                    pending.append(text)
                continue
            if pending and isinstance(message, dict) and message.get("role") == "user":
                note = "\n".join(_system_note(text) for text in pending)
                folded = _with_user_note(message, note, first = True)
                if folded is None:
                    system_additions.extend(pending)
                else:
                    message = folded
                pending = []
            normalized_messages.append(message)

        if not changed:
            return data

        # A trailing assistant turn is a prefill; a user turn after it would replace it.
        system_additions.extend(pending)

        normalized = dict(data)
        normalized["messages"] = normalized_messages
        normalized["system"] = _merge_anthropic_system(normalized.get("system"), system_additions)
        return normalized

    @model_validator(mode = "wrap")
    @classmethod
    def _record_message_ordinals(cls, data: Any, handler):
        # Error paths name the client's own message index, not the one left after system folding.
        model = handler(data)
        messages = data.get("messages") if isinstance(data, dict) else None
        if isinstance(messages, list):
            model._message_ordinals = [
                i
                for i, m in enumerate(messages)
                if not (isinstance(m, dict) and m.get("role") == "system")
            ]
        return model

    @field_validator("sandbox_level", mode = "before")
    @classmethod
    def _coerce_sandbox_level(cls, value: Any) -> Any:
        return _normalize_sandbox_level(value)

    @field_validator("permission_mode", mode = "before")
    @classmethod
    def _coerce_permission_mode(cls, value: Any) -> Any:
        # Unknown mode degrades to 'ask' instead of a 422.
        return _normalize_permission_mode(value)

    @model_validator(mode = "after")
    def _fold_full_permission_into_bypass(self) -> "AnthropicMessagesRequest":
        if self.permission_mode == "full":
            self.bypass_permissions = True
        elif self.bypass_permissions:
            # Legacy bypass callers map onto Full access (mirrors the tool loop).
            self.permission_mode = "full"
        elif self.permission_mode == "off":
            # "Off" never prompts, so route guards must see confirm disabled.
            self.confirm_tool_calls = False
        return self


class AnthropicUsage(BaseModel):
    input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0


class AnthropicResponseTextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class AnthropicResponseToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict


class AnthropicResponseServerToolUseBlock(BaseModel):
    type: Literal["server_tool_use"] = "server_tool_use"
    id: str
    name: str
    input: dict


class AnthropicResponseWebSearchToolResultBlock(BaseModel):
    type: Literal["web_search_tool_result"] = "web_search_tool_result"
    tool_use_id: str
    content: Union[list[dict], dict]


class AnthropicResponseThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str
    # Nothing local can produce a valid Anthropic signature.
    signature: str = ""


AnthropicResponseBlock = Union[
    AnthropicResponseTextBlock,
    AnthropicResponseToolUseBlock,
    AnthropicResponseServerToolUseBlock,
    AnthropicResponseWebSearchToolResultBlock,
    AnthropicResponseThinkingBlock,
]


class AnthropicMessagesResponse(BaseModel):
    id: str = Field(default_factory = lambda: f"msg_{uuid.uuid4().hex[:24]}")
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[AnthropicResponseBlock] = Field(default_factory = list)
    model: str = "default"
    stop_reason: Optional[str] = None
    stop_sequence: Optional[str] = None
    usage: AnthropicUsage = Field(default_factory = AnthropicUsage)


class MediaUnloadRequest(BaseModel):
    """Optional body of POST /images/unload and /video/unload."""

    expected_load_id: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Unload only the load started with this load_token, and only while it is in "
        "flight or resident. A load that ended or was replaced is left alone (outcome superseded); "
        "one that has not started yet is refused when it arrives (outcome cancelled). Omit to "
        "unload whatever is loaded.",
    )


class MediaUnloadOutcome(BaseModel):
    """POST /images/unload or /video/unload with expected_load_id that touched nothing.

    Nothing of the slot is described: the load in it may be another account's.
    """

    unloaded: Literal[False] = Field(..., description = "Always false: nothing was unloaded")
    outcome: Literal["superseded", "cancelled"] = Field(
        ...,
        description = "superseded: that load ended or a newer one replaced it. cancelled: it has "
        "not started yet, and is refused when it arrives.",
    )


class DiffusionLoadRequest(BaseModel):
    """Request to load a local diffusion (text-to-image) checkpoint."""

    download_dir: Optional[str] = Field(
        None,
        max_length = 4096,
        description = "Folder the files are in when that is not the Models folder. A download plan takes the folder "
        "downloads go to here and answers with the one to use; a load takes that answer. Empty: the Models folder. "
        "Omitted: only the Models folder is read, as for a folder Unsloth does not know. Owner only.",
    )
    same_folder: bool = Field(
        False,
        description = "Load only, without download_dir: read the folder this model was last loaded from.",
    )

    load_token: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Opaque id the client picks for this load; POST /images/unload with "
        "expected_load_id set to it unloads this load only, and cancels it if it has not started yet.",
    )
    model_path: str = Field(..., description = "Diffusion repo id or local path")
    display_repo_id: Optional[str] = Field(None, description = "Logical Hub id of a local snapshot")
    _blank_display_id = field_validator("display_repo_id")(lambda v: (v or "").strip() or None)
    pinned_path: Optional[str] = Field(
        None,
        description = "Download plans only: the cached snapshot that the load will name in place of model_path, so "
        "that no hosted file is planned which such a load does not read.",
    )
    _resolve_the_pinned_handle = field_validator("pinned_path")(resolve_inventory_handle)
    # The same inventory handle the picker was shown; see `resolve_inventory_handle`.
    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)
    gguf_filename: Optional[str] = Field(
        None,
        description = "The chosen single-file checkpoint (GGUF or safetensors) inside "
        "model_path. Required for the gguf / single_file kinds; omit for a full pipeline.",
    )
    model_kind: Optional[Literal["gguf", "single_file", "pipeline"]] = Field(
        None,
        description = "How to load the model (null = auto-detect from gguf_filename): gguf "
        "(single-file GGUF transformer, dequantised on-device), single_file (single-file "
        "safetensors transformer, e.g. fp8), or pipeline (a full diffusers repo via "
        "from_pretrained, embedded quant auto-applied). A single_file .safetensors loads from "
        "any repo; pipeline loads are restricted to unsloth/* repos, the official base repos, "
        "or a local path.",
    )
    base_repo: Optional[str] = Field(
        None, description = "Companion diffusers repo for VAE/text-encoders (default: family base)"
    )
    # Referenced out, so resolved back in, or a caller handed a `ref:` base cannot load it.
    _resolve_the_base_handle = field_validator("base_repo")(resolve_inventory_handle)
    _fp8_repo_as_its_model = model_validator(mode = "after")(fp8_repo_as_its_model)
    text_encoder_file: Optional[Union[str, List[str]]] = Field(
        None,
        description = "Separate text-encoder file(s) to use instead of the base repo's, e.g. a ComfyUI "
        "models/text_encoders file. One path or a list (FLUX.1: clip_l + t5xxl); each is matched to the "
        "pipeline slot whose encoder class it fits. A local .safetensors path (relative paths resolve against "
        "model_path, so ../text_encoders/x.safetensors works from a ComfyUI diffusion_models folder) or "
        "owner/repo/path.safetensors under the same repo rule as model_path. Unquantized, scaled fp8 and "
        "int8 (ConvRot) files load; other ComfyUI formats are refused. Only with a gguf / single_file load; "
        "the base repo then supplies only configs and tokenizers for these encoders. Unset on a local DiT "
        "inside a ComfyUI models tree, the tree's text_encoders file that fits is used when exactly one is "
        "best (UNSLOTH_DIFFUSION_COMFY_TEXT_ENCODERS=0 turns that off).",
    )
    vae_file: Optional[str] = Field(
        None,
        description = "Separate VAE file to use instead of the base repo's, e.g. a ComfyUI models/vae file "
        "(ae.safetensors, qwen_image_vae.safetensors, wan_2.1_vae.safetensors). Same path rules as "
        "text_encoder_file. Only with a gguf / single_file load.",
    )
    family_override: Optional[str] = Field(
        None, description = "Force a family when it can't be inferred from the repo id"
    )
    hf_token: Optional[str] = Field(None, description = "HuggingFace token for gated repos")
    engine: Optional[Literal["auto", "diffusers", "sd_cpp"]] = Field(
        None,
        description = "Inference engine for this load: auto (default: diffusers on a GPU, native "
        "sd.cpp without one), diffusers, or sd_cpp (native; GGUF only, applies LoRA to GGUF "
        "models). UNSLOTH_DIFFUSION_ENGINE wins over it. A pick the engine cannot serve is "
        "refused, not swapped.",
    )
    cpu_offload: bool = Field(False, description = "Enable model CPU offload to fit low-VRAM cards")
    memory_mode: Optional[Literal["auto", "fast", "balanced", "low_vram"]] = Field(
        None,
        description = "Memory policy: auto (measured), fast (resident), balanced "
        "(stream the transformer, near-resident speed, moderate VRAM "
        "cut), low_vram (stream the transformer and text encoders block by block, tiled VAE "
        "decode; lowest VRAM, slowest). "
        "Overrides cpu_offload when set.",
    )
    allow_oversized_load: bool = Field(
        False,
        description = "Attempt the load even when the unified-memory check (Apple Silicon, integrated "
        "GPUs) estimates its weights will not fit. The check stays on by default; an oversized load "
        "can exhaust memory, swap heavily, stop the server or make the computer unresponsive. Same "
        "effect as the server's UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD=1, for this load only.",
    )
    speed_mode: Optional[Literal["off", "eager", "default", "max"]] = Field(
        None,
        description = "Speed optims. Unset: off for a dense load, default for a GGUF load "
        "(near-lossless compile profile). off: bit-identical output (a quantized transformer "
        "still compiles). "
        "eager (channels_last + cudnn + attention + fused RMSNorm/AdaLayerNorm patches, "
        "NO torch.compile -> fast first image, no compile tax), "
        "default (also regional torch.compile where eligible), "
        "max (also TF32 + fused QKV).",
    )
    local_files_only: bool = Field(
        False,
        description = "Load only local or cached model files. Stop if a required file is missing "
        "instead of downloading it. Applies to this image load only. Without it, a load with missing files unloads "
        "the chat model first and downloads then. To keep that model until the files are here, send true: missing "
        "files are a 409 before anything is unloaded, and POST /api/inference/images/download-plan names them.",
    )
    planned_te_bf16_auto: bool = Field(
        False,
        description = "Replay the download plan's automatic BF16 encoder on this cache-only load.",
    )
    require_cached_text_encoder: Optional[Literal["fp8", "int8"]] = Field(
        None,
        description = "Require the selected Qwen-Image-2.1 text encoder to be cached. "
        "If unavailable, stop the load before downloading any replacement encoder.",
    )
    text_encoder_quant: Optional[
        Literal["auto", "none", "off", "fp8", "fp8_dynamic", "int8", "nvfp4"]
    ] = Field(
        None,
        description = "Quantise the companion text encoder(s). Unset or 'auto' lets the family "
        "choose (Qwen-Image-2.1 takes its hosted pre-cast fp8 encoder, 8.75 GiB against 16.33 "
        "dense); 'none'/'off' pins the released bf16 encoder. Explicit: fp8 (layerwise cast, "
        "~2x smaller, "
        "CUDA cc>=8.9), fp8_dynamic (torchao compute fp8 on the tensor cores, ~2x + faster, "
        "cc>=8.9), int8 (torchao compute int8 with per-family keep-bf16 layers; falls back to "
        "fp8 where no schedule exists; cc>=8.0), or nvfp4 (torchao weight-only, ~3.5x smaller, "
        "dequantised to bf16 per forward so the prompt encode is slower; cc>=8.0). A "
        "memory-vs-quality tradeoff (shifts fine detail), not free; pairs well with balanced mode. "
        "Fails CLOSED when NOTHING could be cast (409, or a load-progress error); an int8 request "
        "downgraded to fp8 loads and is reported through the status resolved record instead.",
    )
    transformer_quant: Optional[Literal["auto", "none", "off", "int8", "fp8", "nvfp4", "mxfp8"]] = (
        Field(
            None,
            description = "Transformer compute dtype. UNSET or auto (the default) picks the "
            "fastest precision the hardware supports: the DENSE bf16 transformer "
            "is loaded instead of the GGUF and torchao-quantised onto the "
            "low-precision tensor cores (int8 first on every tier, then fp8 on sm_89+), "
            "falling back to the GGUF when the device, VRAM or disk cannot take "
            "it. none/off pins running the GGUF as-is; an explicit scheme forces "
            "that scheme. Dense path needs CUDA + bf16. An EXPLICIT scheme fails "
            "CLOSED: where it cannot be honored the load is refused (409, or an "
            "error phase on load-progress for the footprint-dependent declines) "
            "rather than silently running the GGUF at another precision. Only "
            "auto falls back.",
        )
    )
    transformer_quant_fast_accum: Optional[bool] = Field(
        None,
        description = "fp8 only: FP8 matmul accumulate. null auto-detects by GPU class "
        "(fast FP16 accumulate on consumer/workstation cards, where FP32 "
        "accumulate is ~2x slower; precise FP32 accumulate on data-center "
        "HBM cards, which are not nerfed). true/false force it. Negligible "
        "quality effect (below the fp8 quant noise floor); no overflow risk.",
    )
    transformer_prequant_path: Optional[str] = Field(
        None,
        description = "Local path to a pre-quantized transformer checkpoint (built by "
        "scripts/build_prequant_checkpoint.py) for the requested transformer_quant "
        "scheme. Loads the already-quantized weights with the dense bf16 never on the "
        "GPU (~half the load VRAM and a smaller download). null uses the family's hosted "
        "checkpoint if configured, else quantises the dense transformer at load time. "
        "A local path installs arbitrary weights into the served model, so it is "
        "ignored unless the path resolves inside a directory the operator allowlisted "
        "via UNSLOTH_ALLOW_LOCAL_PREQUANT_PATH (one or more directories, separated by "
        "the OS path separator). A bare on/off value such as '1' is deliberately not "
        "accepted -- it must name an allowed directory.",
    )
    loras: Optional[list[LoraSpec]] = Field(
        None,
        max_length = 8,
        description = "LoRA adapters to BAKE into a torchao int8/fp8 build: they attach on "
        "the dense transformer before quantisation and compilation (the only ordering the "
        "quantized fast path supports), so they ride inside the compiled build. Weight "
        "changes and disabling apply live at generation time; CHANGING the adapter set "
        "needs a reload with the new selection. Ignored by every other load kind (bf16 / "
        "bnb-4bit loads take adapters at generation time; GGUF-as-is has no dense "
        "transformer). Also forces the dense build path: a baked-LoRA load skips the "
        "hosted pre-quantized checkpoint and pays the dense load peak.",
    )
    attention_backend: Optional[
        Literal[
            "auto",
            "native",
            "sdpa",
            "cudnn",
            "flash",
            "flash2",
            "flash3",
            "flash4",
            "sage",
            "xformers",
            "aiter",
            "unsloth_int8",
            "flash_sdpa",
        ]
    ] = Field(
        None,
        description = "Attention kernel via the diffusers dispatcher. auto picks the best "
        "exact backend for the device (cuDNN fused attention on NVIDIA, ~1.18x and "
        "near-lossless, when a speed profile is active; native SDPA elsewhere and when "
        "speed=off). native (alias sdpa) forces default SDPA; cudnn/flash/flash3/flash4 are exact "
        "(kernel/arch-gated); sage is INT8 attention (a small quality cost, consumer "
        "friendly); unsloth_int8 is Studio's own INT8 attention kernel on the families with "
        "strided attention processors; xformers/aiter are memory-efficient (NVIDIA) / AMD ROCm (aiter needs "
        "diffusers' local AITER backend, gone in 0.41+; without it ROCm runs the auto pick); flash_sdpa "
        "pins torch SDPA's flash kernel. diffusers dispatcher names (_native_flash, _native_cudnn, _flash_3_hub, "
        "flash_4_hub, sage_hub) are accepted as the matching alias. An unavailable kernel falls back to the auto "
        "pick (native SDPA when speed=off).",
    )
    int8_attention: Optional[Literal["auto", "on", "off"]] = Field(
        None,
        description = "Studio's own INT8 attention kernel for this load. auto (the default, also when unset) "
        "engages it where it is measured accurate and faster for this model and GPU (it passes the per-card "
        "accuracy check against fp32 attention and wins a timed race against the selected attention); the "
        "UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL environment switch still applies. on engages it wherever it "
        "passes the accuracy check, over the env switch (attention_backend=unsloth_int8 is the same). off never "
        "engages it on this load, over the env switch; it does not change an explicit attention_backend such as "
        "sage. The status record reports what engaged under resolved.int8_attention.",
    )
    lora_fuse: Optional[Literal["auto", "on", "off"]] = Field(
        None,
        description = "Fold an unchanged LoRA set into the denoiser weights on this load, so renders skip the "
        "adapter GEMMs (faster; the merged weights are rounded once to the model dtype, so output is slightly "
        "less exact than the unfolded adapters). auto (the default, also when unset) follows the "
        "UNSLOTH_DIFFUSION_LORA_FUSE environment switch, else off. on folds on a resident denoiser, or a group "
        "offload that keeps every denoiser whole on the card, over the env switch. off never folds on this load, "
        "over the env switch. Speed mode off still keeps the unfolded forward. The status record reports the choice "
        "under resolved.lora_fuse (origin per_load / env / default) and the outcome under lora_fuse.",
    )
    transformer_cache: Optional[Literal["off", "fbcache", "static"]] = Field(
        None,
        description = "Step caching. fbcache = First-Block-Cache: reuse the transformer tail "
        "across denoise steps when the first block's residual barely changes (~1.4x on Flux "
        "28-step at LPIPS ~0.08). Unset = auto: engages only on speed_mode=max with a 20+ step "
        "schedule, otherwise uncached. An explicit fbcache engages on every speed tier; off "
        "never caches. Composes with compile (drops fullgraph automatically); incompatible "
        "models run uncached. static = skip denoiser calls on a fixed schedule (first 20% and "
        "last 10% of the steps always run, every other middle step is extrapolated from the "
        "last two outputs; 12+ steps only), which keeps compile fullgraph and the CUDA graph. "
        "Never picked automatically.",
    )
    transformer_cache_threshold: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 1.0,
        description = "FBCache residual threshold (higher = skips more steps = faster, lower "
        "quality). null auto-picks 0.08 (0.12 when the transformer is quantised, which "
        "shifts the residual distribution). Ignored by static.",
    )
    gpu_ids: Optional[List[int]] = Field(
        None,
        description = "CUDA / ROCm physical indices this load may use, or null for automatic. "
        "With several cards the one with the most free VRAM is primary and the others may take "
        "the text encoders, part of a denoiser too big for one card, or a denoiser copy for the "
        "guidance pass or a token split; null may do the same on the other visible cards. "
        "Component placement and the guidance split match one card bit for bit; a batch or token "
        "split may differ in the last bits (UNSLOTH_DIFFUSION_BATCH_SPLIT=0, "
        "UNSLOTH_DIFFUSION_CFG_PARALLEL_UNET=0 for U-Nets, UNSLOTH_DIFFUSION_SEQUENCE_PARALLEL=0 "
        "keep those on one card). Refused with a 400 when an index does not exist here; ignored "
        "on XPU / MPS / CPU, which have no applicator for a physical index.",
    )

    @field_validator("lora_fuse", mode = "before")
    @classmethod
    def _normalize_lora_fuse(cls, value):
        # "" reads as unset, like int8_attention.
        if isinstance(value, str):
            value = value.strip().lower()
            return value or None
        return value

    @field_validator("int8_attention", mode = "before")
    @classmethod
    def _normalize_int8_attention(cls, value):
        # Folded like attention_backend: the Literal above is validated after this; "" reads as unset.
        if isinstance(value, str):
            value = value.strip().lower()
            return value or None
        return value

    @field_validator("attention_backend", mode = "before")
    @classmethod
    def _normalize_attention_backend(cls, value):
        # The dispatcher accepts case/whitespace variants, but the Literal above is validated before any normaliser runs, so fold it here.
        from core.inference.diffusion_attention import canonical_attention_request
        return canonical_attention_request(value)

    @field_validator("text_encoder_file")
    @classmethod
    def _normalize_text_encoder_file(cls, value):
        if value is None:
            return None
        items = [value] if isinstance(value, str) else list(value)
        items = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        if len(set(items)) != len(items):
            raise ValueError("text_encoder_file lists the same file twice")
        if len(items) > 4:
            raise ValueError("at most 4 text_encoder_file entries (one per encoder slot)")
        return items or None

    @field_validator("vae_file")
    @classmethod
    def _blank_vae_file(cls, value):
        return (value or "").strip() or None

    def supplied_text_encoder_files(self) -> Optional[list[str]]:
        value = self.text_encoder_file
        if value is None:
            return None
        return [value] if isinstance(value, str) else list(value)

    @field_validator("loras")
    @classmethod
    def _unique_lora_ids(cls, value: Optional[list["LoraSpec"]]) -> Optional[list["LoraSpec"]]:
        # Repeated ids would stack the same adapter past the weight bound.
        if value:
            seen: set[str] = set()
            for spec in value:
                if spec.id in seen:
                    raise ValueError(
                        f"duplicate LoRA id '{spec.id}'; list each adapter at most once"
                    )
                seen.add(spec.id)
        return value

    @model_validator(mode = "after")
    def _redirect_retired_full_copy(self) -> "DiffusionLoadRequest":
        # unsloth/flux-3-image-klein[-base] are retired full copies of the gated BFL repos; Studio's copy of those files
        # lives in the -FP8 repo now. Naming one, or a downloaded snapshot of one (its path, with the copy as the display
        # id), loads the base it copies, exactly as the picker's own row does, so the load fetches what the plan prices
        # (hosted encoder, mirror folders) instead of the whole bf16 repo. Its root bf16 ``model.safetensors`` is that
        # base's transformer, so a single-file pick of it is the pipeline load; supplied encoder / VAE files or another
        # companion base make it a different build, which stays on the copy. A copy complete on disk loads from disk.
        from core.inference.diffusion_families import (
            retired_copy_loads_from_disk,
            retired_full_copy_base,
        )

        base = retired_full_copy_base(self.model_path) or retired_full_copy_base(
            self.display_repo_id
        )
        if base is not None:
            single = (self.gguf_filename or "").strip().replace("\\", "/")
            root_pick = (
                single == "model.safetensors"
                and self.text_encoder_file is None
                and self.vae_file is None
                # An explicit companion base other than the one it copies is a different build too.
                and (
                    not (self.base_repo or "").strip()
                    or (retired_full_copy_base(self.base_repo) or self.base_repo) == base
                )
            )
            if (not single or root_pick) and retired_copy_loads_from_disk(self.model_path):
                # As a pipeline: a cached snapshot's root file links into blobs/, which single-file validation refuses.
                if root_pick:
                    self.gguf_filename, self.model_kind = None, "pipeline"
            elif not single or root_pick:
                self.model_path, self.display_repo_id = base, None
                self.gguf_filename, self.model_kind = None, "pipeline"
        # A companion base serving a single file only needs the transformer config; a pipeline opens its weights.
        if retired_full_copy_base(self.base_repo) is not None and not retired_copy_loads_from_disk(
            self.base_repo, companion = bool((self.gguf_filename or "").strip())
        ):
            self.base_repo = retired_full_copy_base(self.base_repo)
        return self


class HiresSpec(BaseModel):
    """Hires fix: render, upscale, then refine with img2img at ``denoise`` (txt2img only).

    ``steps`` is the exact refine count; None = the base pass's steps."""

    scale: float = Field(1.5, ge = 1.0, le = 4.0, description = "Upscale factor (A1111 'Hires upscale')")
    denoise: float = Field(
        0.5,
        ge = 0.0,
        le = 1.0,
        description = "Refine-pass denoising strength (A1111 'Denoising strength'); 0 = upscale only",
    )
    steps: Optional[int] = Field(
        None,
        ge = 1,
        le = 100,
        description = "Exact refine-pass steps (A1111 'Hires steps'); omitted = the base pass's steps",
    )
    upscaler: Optional[str] = Field(
        None,
        max_length = 160,
        description = "Upscaler id from status `hires.upscalers` (latent | lanczos | a model id); omitted = "
        "status `hires.default_upscaler`",
    )
    guidance: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 20.0,
        description = "Refine-pass guidance (Forge 'Hires CFG Scale'); omitted = guidance",
    )


class LoraSpec(BaseModel):
    """One LoRA adapter to apply for a generation, referenced by its discovery id.

    The id is resolved against the backend's own LoRA catalog + local scan (see
    core/inference/diffusion_lora.py); the client never supplies a raw filesystem
    path, so an arbitrary file can't be loaded. Weight 0 disables the adapter.
    """

    id: str = Field(
        ..., min_length = 1, max_length = 512, description = "LoRA discovery id (repo id or local stem)"
    )
    weight: float = Field(
        1.0, ge = 0.0, le = 2.0, description = "Adapter strength; 0 disables, 1.0 is full strength"
    )


class ControlNetSpec(BaseModel):
    """A ControlNet to condition this generation on: a discovery id plus a control image.

    The id resolves against the backend's ControlNet catalog + local scan (see
    core/inference/diffusion_controlnet.py); the client never supplies a raw filesystem path.
    ``image`` is either an already-made control map (``control_type='passthrough'``) or a source
    image the backend turns into a map (``control_type='canny'``). strength 0 disables it.
    """

    id: str = Field(
        ...,
        min_length = 1,
        max_length = 512,
        description = "ControlNet discovery id (repo id or local name)",
    )
    image: str = Field(
        ...,
        min_length = 1,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL control image (a source image or a preprocessed map)",
    )
    control_type: str = Field(
        "passthrough",
        description = "How to derive the control map: 'passthrough' (already a map) or 'canny'",
    )
    strength: float = Field(
        1.0, ge = 0.0, le = 2.0, description = "ControlNet conditioning scale; 0 disables"
    )
    guidance_start: float = Field(
        0.0, ge = 0.0, le = 1.0, description = "Fraction of steps at which ControlNet begins"
    )
    guidance_end: float = Field(
        1.0, ge = 0.0, le = 1.0, description = "Fraction of steps at which ControlNet ends"
    )

    @model_validator(mode = "after")
    def _check_guidance_range(self) -> "ControlNetSpec":
        # An inverted range means "act over no steps"; reject it as a clean 422 instead of a 500 deep in the denoise.
        if self.guidance_start > self.guidance_end:
            raise ValueError("guidance_start must be <= guidance_end")
        return self


class LocalizedEditSpec(BaseModel):
    """A localized edit for the unified-edit workflow (Qwen-Image-2.1). It guides a generative edit;
    unlike inpainting it does not keep the pixels outside the region."""

    mode: Literal["annotate", "paint", "mask"] = Field(
        ...,
        description = "annotate: `image` is an RGBA layer of marks composited over the source. "
        "paint: `image` is a mask whose white area is painted white onto the source. mask: `image` "
        "is a white-on-black mask sent as Image 2, right after the source.",
    )
    image: str = Field(
        ...,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL layer at the source image's geometry",
    )


# All images of one request, base64: ten maximal uploads would otherwise buffer ~320 MiB.
_MAX_CONDITION_PAYLOAD = 128 * 1024 * 1024

MAX_XY_CELLS = 64

XYAxisField = Literal[
    "seed",
    "steps",
    "guidance",
    "sampler",
    "schedule_type",
    "shift",
    "base_shift",
    "max_shift",
    "strength",
    "clip_skip",
    "cfg_rescale",
    "variation_seed",
    "variation_strength",
    "lora_weight",
    "prompt_sr",
]


class XYAxisSpec(BaseModel):
    """One axis of an X/Y grid: a request field and the values its cells take."""

    field: XYAxisField = Field(
        ...,
        description = "Request field the axis varies. lora_weight sets the weight of loras[index]; "
        "prompt_sr (AUTOMATIC1111 Prompt S/R) replaces the first value in the prompt and negative "
        "prompt with each value in turn, so the first cell keeps the prompt as typed.",
    )
    values: list[Union[StrictInt, StrictFloat, str]] = Field(
        ...,
        min_length = 1,
        max_length = MAX_XY_CELLS,
        description = "Values, one column (X) or row (Y) each",
    )
    index: Optional[int] = Field(
        None, ge = 0, le = 7, description = "lora_weight only: which `loras` entry the axis weights"
    )

    @model_validator(mode = "after")
    def _index_only_for_lora(self) -> "XYAxisSpec":
        if (self.field == "lora_weight") != (self.index is not None):
            raise ValueError("`index` is required for a lora_weight axis and only allowed there")
        if self.field == "prompt_sr" and not all(isinstance(v, str) for v in self.values):
            raise ValueError("prompt_sr values must be strings")
        if self.field == "prompt_sr" and not self.values[0]:
            raise ValueError(
                "prompt_sr: the first value is the text searched for and cannot be empty"
            )
        return self


class XYGridSpec(BaseModel):
    """X/Y grid: every combination of the axes' values renders as its own gallery image, plus one
    labelled grid image (X values across the top, Y values down the left)."""

    x: XYAxisSpec = Field(..., description = "Column axis")
    y: Optional[XYAxisSpec] = Field(None, description = "Row axis; omitted = a single row")

    @model_validator(mode = "after")
    def _bounded(self) -> "XYGridSpec":
        cells = len(self.x.values) * (len(self.y.values) if self.y else 1)
        if cells > MAX_XY_CELLS:
            raise ValueError(
                f"{cells} grid cells is over the limit of {MAX_XY_CELLS}; use fewer values"
            )
        y = self.y
        if y and y.field == self.x.field and y.field != "prompt_sr" and y.index == self.x.index:
            raise ValueError(f"x and y both vary {y.field}")
        return self


class DiffusionDetailerSpec(BaseModel):
    """Detailer (face fix) post-pass, after ADetailer and ComfyUI-Impact-Pack's FaceDetailer: SAM 3 finds the targets,
    each is inpainted in an enlarged crop and pasted back through a feathered mask. Defaults follow FaceDetailer
    (core/inference/diffusion_detailer.py). Needs a model whose status `workflows` has 'inpaint' and a downloaded SAM 3."""

    targets: str = Field(
        "face",
        min_length = 1,
        max_length = 500,
        description = "What to fix, as Mask from text takes it: comma-separated, `:N` caps a target "
        "(default 8 each, at most 20), e.g. 'face' or 'face, hand:2'",
    )
    prompt: Optional[str] = Field(
        None,
        max_length = 20000,
        description = "Prompt for the detail pass; omitted = the image's prompt. [PROMPT] inserts it, [SEP] gives "
        "later detections their own text (ADetailer).",
    )
    negative_prompt: Optional[str] = Field(
        None, max_length = 20000, description = "Negative prompt for the pass; omitted = the image's"
    )
    confidence: float = Field(
        0.5, ge = 0.0, le = 1.0, description = "SAM 3 score a detection must exceed"
    )
    denoise: float = Field(
        0.5,
        ge = 0.01,
        le = 1.0,
        description = "Inpaint strength of the pass (the UI request builder's floor)",
    )
    crop_factor: float = Field(
        3.0, ge = 1.0, le = 10.0, description = "Crop around each detection, times its box"
    )
    guide_size: int = Field(
        512, ge = 64, le = 2048, description = "The box's (or crop's) short side is enlarged to this"
    )
    guide_size_for: Literal["bbox", "crop_region"] = Field(
        "bbox", description = "What guide_size measures: the detection box or the whole crop"
    )
    max_size: int = Field(
        1024,
        ge = 64,
        le = 2048,
        description = "Caps the enlargement: an enlarged crop's sides stay within this. A crop "
        "already larger renders at its own size, never shrunk (FaceDetailer's force_inpaint)",
    )
    dilation: int = Field(
        10, ge = -128, le = 128, description = "Grow (or, negative, shrink) each mask by this many px"
    )
    feather: int = Field(5, ge = 0, le = 100, description = "Paste-back blur (px) at the mask's edge")
    drop_size: int = Field(
        10,
        ge = 1,
        le = 1024,
        description = "Detections with a box side at or below this (px) are skipped",
    )
    steps: Optional[int] = Field(
        None, ge = 1, le = 200, description = "Steps for the pass; omitted = the image's"
    )
    guidance: Optional[float] = Field(
        None, ge = 0.0, le = 100.0, description = "Guidance for the pass; omitted = the image's"
    )


# -1 = random (A1111, sd.cpp). le = 2**53-1: seeds round-trip through JSON recipes, where JavaScript rounds larger integers.
MediaSeed = Annotated[
    Optional[int], Field(ge = -1, le = 2**53 - 1), AfterValidator(lambda v: None if v == -1 else v)
]


class DraftSpec(BaseModel):
    """The full settings a quick, small render stands for, so it can be enhanced to them later."""

    width: int = Field(..., ge = 64, le = 8192)
    height: int = Field(..., ge = 64, le = 8192)
    steps: int = Field(..., ge = 1, le = 100)


class ExtendCanvas(BaseModel):
    """How Images built the padded input. A recipe, not an instruction to pad it again."""

    percent: int = Field(..., ge = 10, le = 100, multiple_of = 5)
    top: bool
    bottom: bool
    left: bool
    right: bool

    @model_validator(mode = "after")
    def _at_least_one_side(self) -> "ExtendCanvas":
        if not (self.top or self.bottom or self.left or self.right):
            raise ValueError("Choose at least one side to extend.")
        return self


class DiffusionGenerateRequest(BaseModel):
    """Request to generate one image from the loaded diffusion model."""

    prompt: str = Field(..., min_length = 1, description = "Text prompt")
    negative_prompt: Optional[str] = Field(
        None,
        description = "What to avoid (if the model supports it). Omitted: the model's own text "
        "(default_negative_prompt of the status), if it has one. An empty string: none.",
    )
    width: int = Field(
        1024,
        ge = 256,
        le = MAX_REQUEST_SIDE,
        description = "Image width in pixels (multiple of 16; the loaded model may require more). "
        "Without width and height an edit or reference keeps the shape of init_image.",
    )
    height: int = Field(
        1024,
        ge = 256,
        le = MAX_REQUEST_SIDE,
        description = "Image height in pixels (multiple of 16; the loaded model may require more). "
        "Without width and height an edit or reference keeps the shape of init_image.",
    )
    steps: int = Field(
        9,
        ge = 1,
        le = 100,
        description = "Number of denoising steps. Omitted: the loaded model's default "
        "(status generation_defaults).",
    )
    guidance: float = Field(
        0.0,
        ge = 0.0,
        le = 20.0,
        description = "Classifier-free guidance scale. Omitted: the loaded model's default.",
    )
    seed: MediaSeed = Field(None, description = "Seed for reproducibility (random if omitted or -1)")
    seed_is_random: bool = Field(
        False,
        description = "The client drew `seed` itself (the user picked none). The image still uses it, but the request "
        "may share a batched call with others like a request without a seed.",
    )
    batch_size: int = Field(
        1, ge = 1, le = 32, description = "Images generated in one forward pass (VRAM-heavy)"
    )
    # Batched multi-image generation: a prompt list renders one image per prompt (txt2img only), a seed list one per seed. Each image carries its OWN seed.
    prompts: Optional[list[str]] = Field(
        None,
        min_length = 1,
        max_length = 32,
        description = "Prompt list for batched generation: one image per prompt in a single "
        "forward pass (plain text-to-image only). Overrides `prompt` for the images; "
        "`prompt` is still required as the fallback/display value.",
    )
    enhance_prompt: Optional[bool] = Field(
        None,
        description = "Rewrite the prompt with the FLUX.3 prompt upsampler before encoding. Null = the "
        "family default (on for every FLUX.3 Klein family); ignored by every other family. An "
        "unavailable or failing upsampler leaves the prompt as typed.",
    )
    seeds: Optional[list[int]] = Field(
        None,
        min_length = 1,
        max_length = 32,
        description = "Per-image seeds for batched generation: one image per seed (with "
        "`prompts`, lengths must match; alone, every image uses `prompt`). Each image is "
        "individually reproducible from its own seed.",
    )

    @field_validator("prompts")
    @classmethod
    def _non_empty_prompts(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is not None and any(not p.strip() for p in value):
            raise ValueError("every prompt in prompts must be non-empty")
        return value

    @field_validator("seeds")
    @classmethod
    def _seeds_json_safe(cls, value: Optional[list[int]]) -> Optional[list[int]]:
        # Same JSON safe-integer bound as `seed`, so every per-image seed survives the gallery recipe.
        if value is not None and any(s < 0 or s > 2**53 - 1 for s in value):
            raise ValueError("every seed must be between 0 and 2**53 - 1")
        return value

    @model_validator(mode = "after")
    def _prompts_seeds_lengths_match(self) -> "DiffusionGenerateRequest":
        if (
            self.prompts is not None
            and self.seeds is not None
            and len(self.prompts) != len(self.seeds)
        ):
            raise ValueError(
                f"prompts and seeds must have the same length (got {len(self.prompts)} "
                f"prompts, {len(self.seeds)} seeds)"
            )
        return self

    # Cap each base64 string so one request cannot buffer a multi-GB payload; ~32 MiB fits a full 4096px image.
    init_image: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL source image for img2img or inpaint (omit for txt2img)",
    )
    mask_image: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL mask for inpaint (white = repaint, black = keep). "
        "Requires init_image.",
    )
    strength: Optional[float] = Field(
        None,
        # EXCLUSIVE lower bound: strength 0 leaves zero denoising steps, which raises in FLUX/Qwen/Z-Image and crashes SDXL img2img.
        gt = 0.0,
        le = 1.0,
        description = "img2img/inpaint denoise strength: low values stay close to the "
        "source, 1 fully redraws it. Must be greater than 0. Ignored for txt2img.",
    )
    upscale: Optional[float] = Field(
        None,
        ge = 1.0,
        le = 4.0,
        description = "Upscale (hires fix) factor for an init_image: enlarges the source "
        "by this multiple and re-denoises at low strength. Requires init_image; "
        "ignored for txt2img/inpaint/edit.",
    )
    saved_prompt: Optional[str] = Field(
        None,
        max_length = 20_000,
        description = "What the gallery lists the image under, when `prompt` also tells the model how to read the "
        "picture (drawn marks, a flat backdrop). The full prompt is then kept as enhanced_prompt.",
    )
    source_image: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "The picture before notes were drawn on it or its canvas was enlarged, kept as the original "
        "when init_image is not it. Unused with source_image_id.",
    )
    init_has_marks: bool = Field(
        False,
        description = "init_image is the picture in source_image_id or source_image with notes drawn on it. Marks "
        "the model copies into its result are replaced with that picture's own pixels.",
    )
    temporary_chat: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Id of the unsaved chat the picture was opened in (its draft key before the first message). The "
        "result is listed nowhere until that chat is saved.",
    )
    unfinished: Optional[str] = Field(
        None,
        pattern = r"^[A-Za-z0-9_-]{8,64}$",
        description = "Set by a page that still has a last step to do with the picture (erase, remove background): "
        "a key it finds the picture by. The gallery lists the picture only a few minutes later, marked unfinished, "
        "unless the page has put the finished one in its place.",
    )
    live_preview: Optional[bool] = Field(
        None,
        description = "Stream a small live preview of the image while it denoises (generate-progress "
        "'preview'). Null = the server default (on unless UNSLOTH_DIFFUSION_PREVIEW=0).",
    )
    allow_oversized: bool = Field(
        False,
        description = "Run even when the generate-time memory check estimates this size will not "
        "fit the free GPU memory. Sizes that fit once the VAE decodes tile by tile already run "
        "without it; this is for the rest. An oversized run can fail with an out-of-memory error, "
        "or on Windows spill into system RAM and run very slowly. Same effect as the server's "
        "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_GENERATE=1, per request.",
    )
    reference_images: Optional[list[str]] = Field(
        None,
        max_length = 15,
        description = "Additional images (base64/data-URL) for the reference and edit workflows, "
        "after init_image and in this order. The loaded family bounds the total including "
        "init_image (FLUX.2: 4, Qwen-Image-2.1: 10), as does a connected model; more is refused, "
        "never truncated.",
    )
    extend_canvas: Optional[ExtendCanvas] = Field(
        None,
        description = "How the padded init_image of an Extend was built. Only saved with the picture, "
        "so that Restore can set it again.",
    )
    workflow: Optional[Literal["edit", "reference", "outpaint"]] = Field(
        None,
        description = "Explicit image-conditioned workflow; every one needs init_image. edit: "
        "follow the prompt as an instruction over init_image (and reference_images); reference: "
        "draw a new image from init_image plus reference_images; outpaint: runs as inpaint over "
        "the padded init_image under mask_image (required) and is recorded as outpaint. Omitted "
        "keeps the workflow implied by the other fields.",
    )
    reference_resolution: Optional[int] = Field(
        None,
        ge = 256,
        le = 2048,
        description = "Resolution each condition image is resized to (by area) before encoding, "
        "for families that expose it (Qwen-Image-2.1: 512, 1024 or 2048; default 1024). "
        "Separate from the output size.",
    )
    localized_edit: Optional[LocalizedEditSpec] = Field(
        None,
        description = "Localized edit layer for the edit workflow on a unified-edit model.",
    )
    snapback: Optional[bool] = Field(
        None,
        description = "Edit workflow: put the original pixels back where the picture barely changed. Leave it off "
        "for edits meant to change the whole picture's color or light. Omitted, only models made for it "
        "(Ideogram 4.6) do this, when the output has the source's size.",
    )
    connection_options: Optional[Dict[str, str]] = Field(
        None,
        description = "Settings of a connected OpenAI or Gemini image model, as listed by "
        "GET /images/connected-models (for example {'quality': 'high'}). Another computer running Unsloth takes "
        "this request's own fields instead.",
    )
    source_image_id: Optional[str] = Field(
        None,
        max_length = 64,
        description = "Gallery id of the image init_image came from, recorded so the edit's history can be "
        "followed. Without it the uploaded input images are kept next to the gallery until the image is deleted.",
    )
    loras: Optional[list[LoraSpec]] = Field(
        None,
        max_length = 8,
        description = "LoRA adapters to apply for this generation (by discovery id + weight). "
        "Omitted: the adapters the model was loaded with (baked in, or named on a dense load), at "
        "their load weights; none for a load that named none. An empty list applies none. "
        "Rejected with a clear message when the loaded model or its quantisation can't apply LoRA.",
    )
    controlnet: Optional[ControlNetSpec] = Field(
        None,
        description = "ControlNet conditioning for this generation (id + control image + strength). "
        "Omitted applies none and behaves exactly as before. Rejected with a clear message when "
        "the loaded model or its quantisation can't apply ControlNet.",
    )
    sampler: Optional[
        Literal["default", "euler", "euler_a", "dpmpp_2m", "dpmpp_2m_sde", "unipc_2m"]
    ] = Field(
        None,
        description = "Sampler for this generation, one of the loaded model's status `samplers` ids. "
        "Omitted or 'default' keeps the model's shipped scheduler.",
    )
    schedule_type: Optional[Literal["automatic", "uniform", "karras", "exponential"]] = Field(
        None,
        description = "Noise schedule for the sampler. Omitted or 'automatic' uses the sampler's "
        "usual schedule (Karras for DPM++ 2M, Exponential for DPM++ 2M SDE, else the model's).",
    )
    prompt_weighting: Optional[bool] = Field(
        None,
        description = "AUTOMATIC1111 prompt syntax on SDXL: (word:1.2), (word), [word], \\( escapes and "
        "BREAK. Omitted: on. A prompt without that syntax that fits in 75 CLIP tokens renders exactly "
        "as before; a longer one is encoded in 75-token chunks instead of truncated. false reads "
        "brackets literally (long prompts still chunk). "
        "true is refused for a model without the control.",
    )
    clip_skip: Optional[int] = Field(
        None,
        ge = 1,
        le = 12,
        description = "CLIP skip in AUTOMATIC1111 numbering: 1 = the model's own layer. On SDXL 1 and 2 "
        "both read the penultimate layer the model already uses (as in A1111 and Forge), 3 reads one "
        "layer earlier. Values above 1 are refused for models without the control.",
    )
    cfg_rescale: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 1.0,
        description = "CFG rescale (diffusers guidance_rescale, arXiv 2305.08891): 0 = off. Mostly for "
        "v-prediction / zero-terminal-SNR checkpoints, where 0.7 is the paper's value. Above 0 is "
        "refused for models without the control.",
    )
    variation_seed: Optional[int] = Field(
        None,
        ge = 0,
        # The variation seed saved for image i is base + i, possibly past uint32.
        le = 2**32 - 1 if os.environ.get("UNSLOTH_SD_WIDE_VARIATION_SEEDS") == "0" else 2**53 - 1,
        description = "Variation seed (AUTOMATIC1111 subseed): the seed's noise is slerped toward this "
        "seed's noise by variation_strength. Omitted with a strength: random. Text-to-image only.",
    )
    variation_strength: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 1.0,
        description = "How far toward the variation seed's noise: 0 = off, 1 = the variation seed alone. "
        "With a batch, every image keeps the seed and image i uses variation_seed + i.",
    )
    cfg_interval_end: Optional[float] = Field(
        None,
        gt = 0.0,
        le = 1.0,
        description = "Fast CFG (lossy, off by default): fraction of the denoising steps after which "
        "the unconditional branch is skipped, e.g. 0.8 runs CFG for the first 80% of the steps and the "
        "conditional branch alone for the rest (about 10% faster at 50 steps on FLUX.3 Klein base). Only "
        "on models whose status has supports_cfg_interval; omitted or 1 keeps full CFG.",
    )
    shift: Optional[float] = Field(
        None,
        gt = 0.0,
        le = 100.0,
        description = "Static flow shift for this generation, as ComfyUI's ModelSamplingSD3 / "
        "ModelSamplingAuraFlow `shift`, on models whose status `shift_control.node` is 'sd3'. "
        "Omitted keeps the model's schedule.",
    )
    base_shift: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 100.0,
        description = "ComfyUI ModelSamplingFlux `base_shift` (default 0.5) for models whose status "
        "`shift_control.node` is 'flux'. Omitted with `max_shift` keeps the model's schedule.",
    )
    max_shift: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 100.0,
        description = "ComfyUI ModelSamplingFlux `max_shift` (default 1.15), applied at the output "
        "size, for models whose status `shift_control.node` is 'flux'.",
    )
    mask_blur: Optional[int] = Field(
        None,
        ge = 0,
        le = 64,
        description = "Inpaint only: Gaussian blur radius (px) applied to the mask before inpainting "
        "(AUTOMATIC1111 'Mask blur'). Omitted or 0 uses the mask as painted.",
    )
    inpaint_only_masked: Optional[bool] = Field(
        None,
        description = "Inpaint only: render just the masked region (plus `inpaint_padding`) at full "
        "resolution and paste it back (AUTOMATIC1111 'Inpaint area: Only masked', diffusers "
        "padding_mask_crop). Requires status `supports_inpaint_only_masked`; omitted or false "
        "inpaints the whole picture.",
    )
    inpaint_padding: Optional[int] = Field(
        None,
        ge = 0,
        le = 256,
        description = "Padding (px) around the mask when `inpaint_only_masked` is set; omitted = 32.",
    )
    detailer: Optional[DiffusionDetailerSpec] = Field(
        None,
        description = "Detailer (face fix) post-pass on every image of the run. Omitted = off. Refused (400) "
        "when the loaded model has no inpaint pipeline or SAM 3 is not downloaded.",
    )
    hires: Optional[HiresSpec] = Field(
        None,
        description = "Hires fix for text to image: upscale the render and refine it in the same request. "
        "Requires status `hires` to be non-null; omitted = off.",
    )
    draft: Optional[DraftSpec] = Field(
        None,
        description = "Marks this render as a draft and records the full size and steps it stands for. "
        "It does not change the render.",
    )
    upscale_model: Optional[str] = Field(
        None,
        max_length = 160,
        description = "Upscale workflow only: a model upscaler id from status `upscale_models` used in place of "
        "the Lanczos resize. Omitted = Lanczos.",
    )
    provider_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Saved connection ID. When set, the prompt goes to that "
        "connection's /images/generations as `model` and the results are saved to the gallery. "
        "With `workflow` edit, init_image (then reference_images) and the prompt go to its "
        "/images/edits instead. No size is sent with an edit, so width and height are not used and "
        "the server picks the output size. No other image-input workflow runs on a connection, except on another "
        "computer running Unsloth (a Remote Unsloth connection), which takes every field of this request.",
    )
    model: Optional[str] = Field(
        None, description = "Model name on the connection named by `provider_id`."
    )
    xy: Optional[XYGridSpec] = Field(
        None,
        description = "X/Y grid: render one image per combination of the axes' values, each saved to "
        "the gallery with its own recipe, plus one labelled grid image (returned as `grid`). Every "
        "cell runs at batch size 1 on the same seed unless seed is an axis. Local models only.",
    )

    @field_validator("loras")
    @classmethod
    def _unique_lora_ids(cls, value: Optional[list[LoraSpec]]) -> Optional[list[LoraSpec]]:
        # Both apply paths suffix colliding adapter names, so a repeated id would load the SAME adapter twice and stack its effect past the weight bound.
        if value:
            seen: set[str] = set()
            for spec in value:
                if spec.id in seen:
                    raise ValueError(
                        f"duplicate LoRA id '{spec.id}'; list each adapter at most once"
                    )
                seen.add(spec.id)
        return value

    @field_validator("reference_images")
    @classmethod
    def _bounded_reference_items(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        # Each reference is a base64 image; bound its length like init_image so several cannot buffer a multi-GB payload.
        if value is not None:
            for item in value:
                if len(item) > 32 * 1024 * 1024:
                    raise ValueError("each reference image must be at most 32 MiB (base64)")
        return value

    @model_validator(mode = "after")
    def _bounded_condition_payload(self) -> "DiffusionGenerateRequest":
        total = len(self.init_image or "") + sum(len(r) for r in self.reference_images or [])
        if self.localized_edit is not None:
            total += len(self.localized_edit.image)
        if total > _MAX_CONDITION_PAYLOAD:
            raise ValueError(
                "the input images together must be at most 128 MiB (base64); use smaller images"
            )
        return self

    @model_validator(mode = "before")
    @classmethod
    def _the_picture_sets_the_size(cls, data: Any) -> Any:
        # Inpaint, Extend and Upscale ignore the size sent, so a saved picture's own can be sent back.
        if not isinstance(data, dict) or data.get("provider_id") or not data.get("init_image"):
            return data
        factor = data.get("upscale")
        if not (data.get("mask_image") or (isinstance(factor, (int, float)) and factor > 1)):
            return data
        sizes = {k: data[k] for k in ("width", "height") if type(data.get(k)) is int}
        fits = {k: min(max(round(v / 16) * 16, 256), MAX_REQUEST_SIDE) for k, v in sizes.items()}
        return {**data, **fits}

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_16(cls, value: int) -> int:
        # Z-Image requires dimensions divisible by 16 (8x VAE downsample + 2x patch); non-multiples crash deep in the pipeline.
        if value % 16 != 0:
            raise ValueError("must be a multiple of 16")
        return value

    @model_validator(mode = "after")
    def _outpaint_has_its_pictures(self) -> "DiffusionGenerateRequest":
        if self.workflow == "outpaint" and not (self.init_image and self.mask_image):
            raise ValueError(
                "workflow outpaint needs init_image, the picture with its padded border, and mask_image, "
                "white where the border is"
            )
        return self

    @model_validator(mode = "after")
    def _local_image_count(self) -> "DiffusionGenerateRequest":
        if not self.provider_id and len(self.reference_images or []) > MAX_REQUEST_IMAGES - 1:
            raise ValueError(
                f"reference_images holds at most {MAX_REQUEST_IMAGES - 1} images on a local model"
            )
        return self

    @model_validator(mode = "after")
    def _xy_single_image_cells(self) -> "DiffusionGenerateRequest":
        if self.xy is None:
            return self
        if self.batch_size != 1 or self.prompts is not None or self.seeds is not None:
            raise ValueError(
                "xy runs every cell at batch size 1: drop batch_size, prompts and seeds"
            )
        if self.provider_id:
            raise ValueError("xy runs on the loaded local model, not a connection")
        for axis in (self.xy.x, self.xy.y):
            if axis and axis.field == "lora_weight" and axis.index >= len(self.loras or []):
                raise ValueError(f"lora_weight axis index {axis.index} has no entry in loras")
        return self

    @model_validator(mode = "after")
    def _batch_seeds_json_safe(self) -> "DiffusionGenerateRequest":
        # A batch derives seeds as seed..seed+batch_size-1, so a derived top-of-batch seed can exceed the 2**53-1 JSON-safe cap.
        if self.seed is not None and self.seed + self.batch_size - 1 > 2**53 - 1:
            raise ValueError(
                "seed + batch_size - 1 must not exceed 2**53 - 1 so every per-image seed "
                "stays JSON-safe (lower the seed or the batch_size)"
            )
        if self.variation_strength and self.variation_seed is not None:
            count = len(self.prompts or self.seeds or []) or self.batch_size
            if self.variation_seed + count - 1 > 2**53 - 1:
                raise ValueError("variation_seed plus the last image index must be JSON-safe")
        return self


class GalleryImage(BaseModel):
    """A persisted image's full generation recipe (embedded in the PNG too)."""

    id: str = Field(..., description = "Stable id (the on-disk filename stem)")
    url: str = Field(..., description = "Relative URL to fetch the PNG bytes")
    prompt: str = Field(..., description = "Prompt used")
    enhanced_prompt: Optional[str] = Field(
        None,
        description = "The caption the prompt upsampler wrote and the model encoded; null when "
        "not enhanced. Replaying it with enhance_prompt=false reproduces the image.",
    )
    prompt_enhancement: Optional[
        Literal["applied", "off", "unavailable", "failed", "token_limit"]
    ] = Field(
        None,
        description = "Prompt upsampling outcome for families that have one: applied | off | "
        "unavailable (not downloaded or no llama-server) | failed; null otherwise.",
    )
    negative_prompt: Optional[str] = Field(None, description = "Negative prompt, if any")
    width: int = Field(..., description = "Image width")
    height: int = Field(..., description = "Image height")
    steps: int = Field(..., description = "Denoising steps")
    guidance: float = Field(..., description = "Guidance scale")
    seed: int = Field(..., description = "Seed used for THIS image")
    batch_seed: Optional[int] = Field(
        None,
        description = (
            "Seed restore must replay this image from. For a batch_size batch that is the base "
            "seed the batch launched with (the native engine derives per-image seeds as "
            "base + index, so the derived seed alone would not reproduce it); for a "
            "prompts/seeds list, where each image carries its own seed, it equals seed. "
            "Older records without it fall back to seed."
        ),
    )
    batch_index: int = Field(0, description = "Position within its batch (0-based)")
    batch_size: int = Field(
        1, description = "Batch size used; with batch_index it lets restore replay this image"
    )
    coalesced_batch_size: Optional[int] = Field(
        None,
        description = "Images in the shared call this one rendered in, when concurrent requests were batched",
    )
    coalesced_index: Optional[int] = Field(
        None, description = "This image's position in that shared call (0-based)"
    )
    generation_seconds: Optional[float] = Field(
        None,
        description = "Elapsed generation seconds until images are ready to save, shared by the request",
    )
    generation_count: Optional[int] = Field(
        None, description = "Number of images in the timed request; absent on older records"
    )
    warmup_render: Optional[bool] = Field(
        None,
        description = "True when this was the first render of the load (or the one that engaged the deferred "
        "compile), so generation_seconds includes one-time compile, kernel tuning and graph capture",
    )
    model: Optional[str] = Field(None, description = "Model repo id that produced it")
    # The load-time BUILD. The repo id alone does not identify a pipeline (quant choice, torchao scheme, baked adapters), so without these a recipe cannot be rebuilt.
    engine: Optional[str] = Field(
        None,
        description = "Engine that ran it (diffusers, sd_cpp or mlx); the same seed draws different noise on each",
    )
    model_kind: Optional[str] = Field(
        None, description = "How the model was loaded: gguf, single_file or pipeline"
    )
    gguf_filename: Optional[str] = Field(
        None,
        description = "The single-file checkpoint the load committed, for a gguf/single_file load",
    )
    transformer_quant: Optional[str] = Field(
        None,
        description = "Transformer quantisation scheme actually engaged on the dense fast path "
        "(int8/fp8/nvfp4/mxfp8), or null when the GGUF ran as-is",
    )
    text_encoder_quant: Optional[str] = Field(
        None,
        description = "Text-encoder quantisation actually engaged (fp8/fp8_dynamic/int8/nvfp4), "
        "or null when the dense bf16 encoder ran. Absent on records written before this existed.",
    )
    memory_mode: Optional[str] = Field(
        None, description = "Memory mode the load ran under: auto | fast | balanced | low_vram"
    )
    offload_policy: Optional[str] = Field(
        None,
        description = "Offload policy actually engaged: none | group | model | sequential. Part of "
        "the build: an offloaded pipeline declines the torchao text-encoder modes.",
    )
    denoiser_offload: Optional[str] = Field(
        None,
        description = "Under group offload, where this generation's denoiser ran: resident | partial | "
        "streamed (streamed blocks move from CPU on every step). Null for other policies and older records.",
    )
    speed_mode: Optional[str] = Field(
        None,
        description = "Speed profile engaged for this generation (eager | default | max | off), after "
        "any deferred compile. Absent on records written before this existed.",
    )
    attention_backend: Optional[str] = Field(
        None,
        description = "Attention backend engaged for this generation, or null for default SDPA. "
        "Absent on records written before this existed.",
    )
    transformer_cache: Optional[str] = Field(
        None,
        description = "Step cache engaged for this generation (fbcache | static), or null when off. "
        "Absent on records written before this existed.",
    )
    cpu_offload: Optional[bool] = Field(
        None,
        description = "Whether CPU offload was active for this generation. Absent on records written "
        "before this existed.",
    )
    schema_version: Optional[int] = Field(
        None,
        description = "Recipe format version embedded in the PNG unsloth chunk. Absent on older images.",
    )
    baked_loras: list[str] = Field(
        default_factory = list,
        description = "Adapter ids baked into the transformer AT LOAD TIME (before quantize + "
        "compile). Part of the build, not of this generation: reloading without them gives a "
        "different pipeline even though disabling them here contributes nothing to the image.",
    )
    loras: list[str] = Field(
        default_factory = list, description = "LoRA adapters applied, formatted as 'id:weight'"
    )
    controlnet: Optional[str] = Field(
        None, description = "ControlNet applied, formatted as 'id:control_type:strength'"
    )
    # The input images are not persisted; these fields record what ran.
    workflow: Optional[str] = Field(
        None,
        description = "Workflow that produced it: txt2img, img2img, inpaint, upscale, edit, "
        "reference or controlnet. Absent on records written before this was recorded.",
    )
    strength: Optional[float] = Field(
        None, description = "img2img/inpaint denoise strength, when the workflow used one"
    )
    upscale: Optional[float] = Field(None, description = "Upscale factor, for the upscale workflow")
    draft: Optional[DraftSpec] = Field(
        None, description = "Set on a draft: the full size and steps it stands for"
    )
    upscale_model: Optional[str] = Field(
        None, description = "Model upscaler id the upscale workflow used; null = Lanczos"
    )
    hires_scale: Optional[float] = Field(
        None, description = "Hires fix upscale factor; null = no Hires fix"
    )
    hires_denoise: Optional[float] = Field(None, description = "Hires fix refine denoising strength")
    hires_steps: Optional[int] = Field(
        None, description = "Hires fix refine steps as requested; null = the base pass's steps"
    )
    hires_upscaler: Optional[str] = Field(None, description = "Hires fix upscaler id")
    hires_guidance: Optional[float] = Field(
        None, description = "Hires fix refine guidance; null = the base guidance"
    )
    hires_base_width: Optional[int] = Field(None, description = "Hires fix base-pass width")
    hires_base_height: Optional[int] = Field(None, description = "Hires fix base-pass height")
    controlnet_guidance: Optional[str] = Field(
        None, description = "ControlNet guidance interval, formatted as 'start:end'"
    )
    reference_image_count: Optional[int] = Field(
        None,
        description = "How many ADDITIONAL images (reference_images, beyond the source) the "
        "reference or edit workflow used",
    )
    reference_resolution: Optional[int] = Field(
        None, description = "Condition-image preprocessing resolution, when the model has one"
    )
    edit_match_source: Optional[bool] = Field(
        None, description = "The edit took its size from Image 1, not an explicit width and height"
    )
    localized_edit: Optional[str] = Field(
        None, description = "Localized edit convention used: annotate, paint or mask"
    )
    snapback: Optional[bool] = Field(
        None,
        description = "True when unchanged areas were restored from the source image, false when that was asked for "
        "but the edit left nothing to restore",
    )
    connection_options: Optional[Dict[str, str]] = Field(
        None, description = "Settings a connected image model ran with, such as quality"
    )
    provider_name: Optional[str] = Field(
        None, description = "The other computer that drew it, by its connection's name"
    )
    provider_type: Optional[str] = Field(None, description = "That connection's type")
    provider_id: Optional[str] = Field(None, description = "The saved connection that drew it")
    sources: Optional[Dict[str, Any]] = Field(
        None,
        description = "Which input images were kept: init, mask and references, each a gallery id or a content "
        "key. Fetch one from /images/gallery/{id}/source/{slot}.",
    )
    parent_id: Optional[str] = Field(
        None,
        description = "The gallery image this one was edited from; set by the versions route only",
    )
    sampler: Optional[str] = Field(
        None, description = "Sampler id the image ran with; null = the model's shipped scheduler"
    )
    schedule_type: Optional[str] = Field(
        None, description = "Schedule type the sampler ran with (resolved); null = the config's"
    )
    prompt_weighting: Optional[bool] = Field(
        None,
        description = "True when AUTOMATIC1111 weight syntax was applied; false when the request turned "
        "it off (literal prompt); null = nothing to weight",
    )
    clip_skip: Optional[int] = Field(
        None, description = "CLIP skip (AUTOMATIC1111 numbering) above 1; null = the model's layer"
    )
    cfg_rescale: Optional[float] = Field(None, description = "CFG rescale; null = off")
    variation_seed: Optional[int] = Field(
        None, description = "Variation seed THIS image used; null = no variation"
    )
    variation_strength: Optional[float] = Field(
        None, description = "Variation strength; null = no variation"
    )
    cfg_interval_end: Optional[float] = Field(
        None, description = "Fast CFG step fraction the image used; null = full CFG"
    )
    shift: Optional[float] = Field(
        None, description = "Requested static flow shift; null = the model's"
    )
    base_shift: Optional[float] = Field(
        None, description = "Requested ModelSamplingFlux base shift; null = the model's"
    )
    max_shift: Optional[float] = Field(
        None, description = "Requested ModelSamplingFlux max shift; null = the model's"
    )
    embeddings: Optional[list[str]] = Field(
        None, description = "Textual-inversion embeddings the prompts used (filename stems)"
    )
    extend_canvas: Optional[ExtendCanvas] = Field(
        None, description = "Sides and percentage of an Extend; null = not recorded"
    )
    mask_blur: Optional[int] = Field(
        None, description = "Inpaint mask blur radius (px) applied; null = none"
    )
    inpaint_only_masked: Optional[bool] = Field(
        None,
        description = "True when the inpaint rendered only the masked area; null = whole picture",
    )
    inpaint_padding: Optional[int] = Field(
        None, description = "Padding (px) around the mask for an only-masked inpaint"
    )
    xy_grid: Optional[dict[str, Any]] = Field(
        None,
        description = "Set on an X/Y grid image: its axes ({field, index, values, labels}) and the "
        "cell image ids row by row. Its other recipe fields are the first cell's, as in AUTOMATIC1111.",
    )
    detailer: Optional[Dict[str, Any]] = Field(
        None,
        description = "The Detailer pass this image ran: its settings, each detection (target, score, box, crop, "
        "size, seed) and timing, or `error` when it did not run; null = no pass",
    )
    created_at: float = Field(..., description = "Creation time (epoch seconds)")
    unfinished: Optional[str] = Field(
        None,
        description = "Set on a picture whose page was closed before the last step of its edit; null = finished",
    )
    # Library state, not recipe: stored beside the PNG, so older files simply read as unset.
    archived: bool = Field(False, description = "Moved to the archived shelf, hidden from the strip")
    order_at: Optional[float] = Field(
        None,
        description = "Sort key (epoch-second scale): the manual key once dragged, else the file mtime",
    )


class GalleryFlagsPatch(BaseModel):
    """Partial update of one gallery item; omitted fields are left alone."""

    archived: Optional[bool] = Field(None, description = "Archive (True) or restore (False) the item")


class GalleryCopyRequest(BaseModel):
    image: str = Field(
        # Any 4096 px picture as a PNG: a lossy one would change what the edit left alone.
        ...,
        max_length = 96 * 1024 * 1024,
        description = "Base64/data-URL picture to save",
    )
    workflow: Literal["resize", "cutout", "markup", "erase"] = Field(
        ...,
        description = "What was done: a new shape, the background removed, notes drawn on it, or part of it erased",
    )
    prompt: str = Field("", max_length = 20_000, description = "The title it is listed under")
    source_image_id: Optional[str] = Field(
        None, description = "Gallery id of the picture it was made from"
    )
    source_image: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "The picture it was made from, kept as the original when that is not in the gallery",
    )
    temporary_chat: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Id of the unsaved chat the picture was opened in (empty before its first message)",
    )


class GalleryMoveRequest(BaseModel):
    """Drag one gallery item to a new place on the active shelf."""

    after_id: Optional[str] = Field(
        None, description = "Id the item now follows, as displayed; null moves it to the front"
    )


class GalleryProjectRequest(BaseModel):
    """Copy one gallery item into a chat project's folder."""

    project_id: str = Field(..., description = "Chat project to add the item to")


class GalleryProjectResponse(BaseModel):
    path: str = Field(..., description = "Where the copy now lives, inside the project's folder")
    already: bool = Field(
        False, description = "The project already held this item; nothing was copied"
    )


class DiffusionGenerateResponse(BaseModel):
    """The persisted gallery records for one generation call (a batch)."""

    images: list[GalleryImage] = Field(..., description = "Saved records, one per image in the batch")
    grid: Optional[GalleryImage] = Field(
        None,
        description = "xy only: the labelled grid image, also saved to the gallery; `images` holds "
        "the cells row by row",
    )


class GalleryListResponse(BaseModel):
    """A newest-first page of persisted images, for infinite scroll."""

    images: list[GalleryImage] = Field(default_factory = list)
    has_more: bool = Field(False, description = "Whether older images remain past this page")


class ImageQueueJob(BaseModel):
    """One job in the image generation queue: the settings that tell it apart, its state and, once done, its images."""

    id: str
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    position: Optional[int] = Field(
        None, description = "0-based place among your queued jobs; null once started"
    )
    place: Optional[int] = Field(
        None,
        description = "0-based place in the whole line, other accounts' jobs included; null once started",
    )
    prompt: str
    width: int
    height: int
    steps: Optional[int] = Field(
        None, description = "Requested steps; null follows the loaded model's default"
    )
    seed: Optional[int] = Field(
        None, description = "Requested seed; null draws one when the job runs"
    )
    batch_size: int
    workflow: Optional[str] = None
    loras: list[str] = Field(default_factory = list, description = "Applied adapters as id:weight")
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    image_ids: list[str] = Field(
        default_factory = list, description = "Gallery ids of the finished images"
    )
    seed_used: Optional[int] = Field(
        None, description = "The run's base seed once done, for Reuse last seed"
    )


class ImageQueueResponse(BaseModel):
    """Your image jobs in run order: running first, then queued, then the most recent finished ones."""

    jobs: list[ImageQueueJob] = Field(default_factory = list)


class ImageQueueMoveRequest(BaseModel):
    """Body of POST /images/queue/{job_id}/move."""

    index: int = Field(..., ge = 0, description = "New 0-based place among your queued jobs (clamped)")


class PromptUpsamplerDownloadRequest(BaseModel):
    """Body of POST /images/prompt-upsampler/download (optional)."""

    hf_token: Optional[str] = Field(None, description = "Hugging Face token for the download")


class MaskSegmenterDownloadRequest(BaseModel):
    """Body of POST /images/segment/download (optional)."""

    hf_token: Optional[str] = Field(
        None,
        description = "Hugging Face token, needed only for a gated segmenter variant (facebook/sam3)",
    )


class MaskSegmentRequest(BaseModel):
    """Make an inpaint / localized-edit mask from text with SAM 3."""

    image: str = Field(
        ...,
        min_length = 1,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL source image (as init_image on /images/generate)",
    )
    prompt: str = Field(
        ...,
        min_length = 1,
        max_length = 2000,
        description = "Comma-separated concepts; a trailing :N keeps up to N of that concept (default 1), "
        "e.g. 'sofa, red lamp, pillow:2'",
    )
    threshold: float = Field(
        0.5,
        ge = 0.0,
        le = 1.0,
        description = "Detection score threshold (ComfyUI SAM3 Detect's default 0.5)",
    )


class PromptUpsamplerPreviewRequest(BaseModel):
    """Enhance one prompt with the FLUX.3 prompt upsampler without generating."""

    prompt: str = Field(..., min_length = 1, description = "The prompt as typed")
    reference_images: Optional[list[str]] = Field(
        None,
        max_length = 10,
        description = "Reference images (base64/data-URL, as /images/generate) for an edit, in order",
    )
    variant: Optional[Literal["distilled", "base"]] = Field(
        None,
        description = "Sampling variant; null = the loaded FLUX.3 family's (distilled when none is loaded)",
    )
    family: Optional[str] = Field(
        None,
        description = "Image family whose enhancer runs (minimax-h3-image: its Qwen3.5-9B enhancer); null = the "
        "loaded family's, FLUX.3's upsampler for every other family",
    )

    @field_validator("reference_images")
    @classmethod
    def _bounded_reference_items(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is not None:
            for item in value:
                if len(item) > 32 * 1024 * 1024:
                    raise ValueError("each reference image must be at most 32 MiB (base64)")
            if sum(len(item) for item in value) > _MAX_CONDITION_PAYLOAD:
                raise ValueError(
                    "the input images together must be at most 128 MiB (base64); use smaller images"
                )
        return value


class PromptUpsamplerPreviewResponse(BaseModel):
    enhanced_prompt: str = Field(..., description = "The caption the upsampler wrote")


class DiffusionGenerateProgressResponse(BaseModel):
    """Live per-step progress for an in-flight generation."""

    active: bool = Field(False, description = "Whether a generation is running")
    step: int = Field(0, description = "Denoising steps completed so far")
    total_steps: int = Field(0, description = "Total denoising steps for this run")
    fraction: float = Field(0.0, description = "step / total_steps, clamped to [0,1]")
    eta_seconds: Optional[float] = Field(None, description = "Estimated seconds remaining")
    phase: Optional[str] = Field(
        None,
        description = "waiting (another computer has not started this image yet) | enhance (FLUX.3 prompt "
        "upsampling, before the run) | encode | denoise | decode; null from engines that report no phase (sd.cpp)",
    )
    preview: Optional[str] = Field(
        None, description = "Live latent preview of the image being denoised, as a JPEG data URL"
    )
    preview_seq: int = Field(0, description = "Moves each time a new preview is published")
    finished: list[str] = Field(
        default_factory = list,
        description = "Gallery ids of the images this account's running batch has finished, oldest first",
    )
    message: Optional[str] = Field(
        None,
        description = "Status text for a phase with no steps (phase 'enhance': 'Enhancing prompt...')",
    )
    target: Optional[Literal["connection"]] = Field(
        None,
        description = "'connection' when the run is on a saved image connection, so a page that "
        "resumed it sends Stop to POST /images/generate/cancel?target=connection",
    )
    run: Optional[str] = Field(
        None, description = "X-Unsloth-Run-Sequence of that connection run, so Stop can name it"
    )
    arriving: int = Field(
        0,
        description = "Images of stopped connection runs that were already ordered and are saved when they come",
    )


class DiffusionLoadProgressResponse(BaseModel):
    """Download/finalize progress for an in-flight diffusion load."""

    phase: Optional[
        Literal["downloading", "finalizing", "saving_chat_context", "ready", "error"]
    ] = Field(None, description = "Load phase; null when idle")
    bytes_downloaded: int = Field(0, description = "Bytes present in the HF cache so far")
    bytes_total: int = Field(0, description = "Estimated total bytes to download (0 = unknown)")
    fraction: float = Field(0.0, description = "bytes_downloaded / bytes_total, clamped to [0,1]")
    error: Optional[str] = Field(None, description = "Failure message when phase is 'error'")
    error_code: Optional[str] = Field(
        None,
        description = "Stable code for error: 'unified-memory-load' when the unified-memory check refused "
        "the load (retry with allow_oversized_load to attempt it anyway); null otherwise.",
    )


class DiffusionResolvedControl(BaseModel):
    """One Advanced control's engaged value + provenance, for the "Auto: X" badges.

    ``value`` is what actually applied (a scheme string, a mode string, ``null`` when the
    control is off, or ``true``/``false`` for cpu_offload), so it is typed ``Any``.
    ``source`` is "auto" when this backend decided it or "explicit" when the caller did;
    ``reason`` is the short human-readable why the frontend shows as a tooltip.

    ``requested`` and ``status`` carry the OTHER half: what was asked for and whether it was
    honored. Without them a declined request was indistinguishable from an honored one -- the
    engaged value was reported truthfully, but the ask it replaced was gone, so the UI kept
    advertising a precision that never engaged.
    """

    value: Any = Field(
        None, description = "The engaged value: a string, a boolean (cpu_offload), or null."
    )
    requested: Any = Field(
        None,
        description = "What the caller asked for, verbatim (a string, a boolean for cpu_offload), "
        "or null when they left this control to the backend. Compare with ``value`` to see "
        "whether the request survived.",
    )
    source: str = Field(..., description = '"auto" (backend decided) or "explicit" (caller set it)')
    status: str = Field(
        "applied",
        description = 'Whether the request was honored: "applied" (it was, or there was no '
        'request), "fell_back" (an explicit request was declined and something else engaged) or '
        '"unsupported" (an explicit request cannot run on this host / model at all). Defaulted '
        "so a client reading an older backend's payload still parses.",
    )
    reason: str = Field("", description = "Short human-readable reason for the resolved value.")
    artifact: Optional[str] = Field(
        None,
        description = "The hosted or local file the engaged value came from, as "
        '"prequant:<repo>/<file>", when a pre-quantized checkpoint was seeded rather than the '
        "weights being quantised in memory. Declared here or pydantic drops it and no API client "
        "ever sees the provenance. Null on every other control and on a runtime quantise.",
    )
    origin: Optional[str] = Field(
        None,
        description = "lora_fuse only: where the fold choice came from, per_load (this load's lora_fuse), env "
        "(UNSLOTH_DIFFUSION_LORA_FUSE) or default (off). Omitted on every other control.",
    )
    replaced: Optional[str] = Field(
        None,
        description = 'The picked checkpoint that did NOT run, as "gguf:<file>", when a GGUF pick whose memory plan '
        "offloads loaded the hosted pre-quantized checkpoint (``artifact``) instead. Null otherwise.",
    )
    steps: Optional[List[Dict[str, Any]]] = Field(
        None,
        description = "speed_mode only: the auto-optimizer's per-step audit for this load, in order, each "
        '{"step", "status": "engaged" | "declined" | "failed", "reason"} (why a step did not engage, or the '
        "error it failed with). Null on every other control.",
    )
    engaged: Any = Field(
        None,
        description = "attention_backend: the backend the attention modules actually run (a string). "
        "int8_attention: whether Studio's INT8 attention kernel engaged (a boolean). Null on every other control.",
    )
    modules: Optional[int] = Field(
        None,
        description = "attention_backend / int8_attention: how many attention modules run the engaged backend; "
        "null when the pipeline has no countable processors and on every other control.",
    )
    routed: Optional[Dict[str, int]] = Field(
        None,
        description = "attention_backend only: how many attention modules route to each backend. Null on every "
        "other control.",
    )

    @model_serializer(mode = "wrap")
    def _omit_unset_origin(self, handler):
        # Only lora_fuse sets it; every other control serializes exactly as before.
        data = handler(self)
        if isinstance(data, dict) and data.get("origin") is None:
            data.pop("origin", None)
        return data


class DiffusionDownloadPlanEntry(BaseModel):
    """One repo the pick needs, with the exact files to fetch from it."""

    repo_id: str = Field(..., description = "Repo to download from")
    files: List[str] = Field(
        default_factory = list,
        description = "Exact files the loader reads. Scoped on purpose: a full snapshot would "
        "also pull the packaged root single, transformer/ shards and fp16 twins the loader "
        "never opens (tens of GB on a FLUX repo).",
    )
    bytes: int = Field(0, description = "Size of the files still to download, 0 when unknown")
    shared_bytes: int = Field(
        0,
        description = "Size of the files that another model on this PC has; not in bytes, because they are linked",
    )
    gguf_filename: Optional[str] = Field(
        None, description = "Set when this entry is the single-file GGUF checkpoint"
    )
    checkpoint: bool = Field(
        False,
        description = "This entry holds the SELECTED model rather than a companion repo. The "
        "planner has to say so: a gated base is staged from its ungated mirror, so the entry's "
        "repo id is not the id the caller picked and the role cannot be recovered downstream.",
    )
    hosted_denoiser: bool = Field(
        False,
        description = "This checkpoint entry holds a hosted denoiser replacing the pipeline's "
        "dense weights, which a pinned snapshot of that pipeline does not contain.",
    )
    download_dir: Optional[str] = Field(
        None, description = "Folder to download these files to; null for the Models folder."
    )


class DiffusionDownloadPlanResponse(BaseModel):
    """Files to stage before loading; plan_failed marks an incomplete listing."""

    entries: List[DiffusionDownloadPlanEntry] = Field(default_factory = list)
    plan_failed: bool = Field(False, description = "Metadata discovery left the file list incomplete")
    total_bytes: int = Field(
        0, description = "Sum of the remaining download entries, 0 when ready or unknown"
    )
    required_bytes: int = Field(
        0,
        description = "Full declared footprint of every file the load requires, including cached files",
    )
    checkpoint_bytes: int = Field(
        0, description = "Declared size of the selected checkpoint within required_bytes"
    )
    planned_te_bf16_auto: bool = Field(
        False, description = "Auto selected the dense BF16 text encoder for this pipeline."
    )
    reused_text_encoder: Optional[Literal["fp8"]] = Field(
        None, description = "Cached text encoder reused by Auto in place of a new download."
    )
    incompatible_reason: Optional[str] = Field(
        None,
        description = "Why this pick cannot load as selected (today: a FLUX.2 GGUF paired with a "
        "different-size base), so the picker can refuse at selection time instead of after a "
        "multi-GB download. Reported rather than raised: the images page falls back to "
        "/images/load on any plan failure, which would start that very download. Null means "
        "nothing is known to be wrong -- the check reads metadata only and stays silent on an "
        "unreadable header, an unmapped base or an offline host.",
    )
    memory_notice: Optional[str] = Field(
        None,
        description = "What to know before the download of a pick that loads but runs slowly here: its weights do "
        "not fit free RAM and are read from disk, or a clip may take an hour or more on its chip. Null when nothing is known.",
    )
    incompatible_code: Optional[str] = Field(
        None,
        description = "Stable code for incompatible_reason: 'unified-memory-load' when the unified-memory "
        "check refused the pick (send allow_oversized_load to attempt it anyway), 'host-ram' when this computer has too "
        "little RAM, or on Windows RAM plus page file, to load it (its files can still be downloaded), 'no-engine-package' when "
        "stable-diffusion.cpp has no build for this system and accelerator, 'needs_pytorch' when the pick needs "
        "PyTorch and this install has none; null otherwise.",
    )
    engine: Optional[Literal["diffusers", "sd_cpp", "mlx"]] = Field(
        None, description = "Engine the files are planned for; null when no family was resolved."
    )
    download_dir: Optional[str] = Field(
        None,
        description = "Folder a load of this plan has to name, where the entries go too; null for the Models folder.",
    )
    folder_notice: Optional[str] = Field(
        None, description = "Where the model was, when that folder cannot be read now."
    )
    precision_options: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "Explicit transformer precision (int8, fp8, nvfp4, mxfp8) -> why a request for it would be "
        "refused for the planned family on the selected card (the family deny list, a measured NVFP4 gate failure, or a recorded kernel-probe failure on "
        "the card), or null when nothing known rules it out. Null as a whole when no family was resolved. The global NVFP4 switch is "
        "reported separately.",
    )
    text_encoder_options: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "Explicit text encoder precision (fp8, fp8_dynamic, int8, nvfp4) -> why it is not offered for the "
        "planned model (the model has no such encoder file and no way to make it, or the card cannot run it), or null when it "
        "can be asked for. Null as a whole when no family was resolved.",
    )
    video_limits: Optional[VideoLimits] = Field(
        None,
        description = "Sizes, lengths and frame rates the planned video model takes; null for an image model.",
    )
    h3_task_open: bool = Field(
        False,
        description = "A MiniMax-H3 file whose name tells neither mode, and the request named none: without h3_task it "
        "loads for text and frames to video.",
    )


class ChatImageModelRow(BaseModel):
    name: str
    repo_id: Optional[str] = Field(None, description = "The Hub repo, for a model in its cache")
    model_path: str
    model_kind: Literal["gguf", "single_file", "pipeline"]
    gguf_filename: Optional[str] = None
    quant: Optional[str] = None
    loaded: bool = False
    max_condition_images: Optional[int] = Field(
        None,
        description = "Most pictures of one edit, the picture to change included. Only with edits=true.",
    )


class ConnectedImageChoice(BaseModel):
    field: str = Field(..., description = "Key in connection_options")
    label: str
    options: list[str]
    default: str
    hint: str = ""


class ConnectedImageSizeLimits(BaseModel):
    multiple: int
    max_side: int
    max_pixels: int
    min_pixels: int = 0


class RemoteImageDefaults(BaseModel):
    steps: int = Field(9, ge = 1, le = 100)
    guidance: float = Field(0.0, ge = 0.0, le = 20.0)
    width: int = Field(1024, ge = 256, le = MAX_REQUEST_SIDE)
    height: int = Field(1024, ge = 256, le = MAX_REQUEST_SIDE)


class RemoteImageConditioning(BaseModel):
    max_condition_images: int = Field(1, ge = 1, le = MAX_REQUEST_IMAGES)
    alpha: bool = False
    dimension_multiple: int = Field(16, ge = 1, le = 256)
    max_output_side: int = Field(2048, ge = 256, le = MAX_REQUEST_SIDE)
    max_output_pixels: int = Field(2048 * 2048, ge = 256 * 256)
    reference_resolutions: list[int] = Field(default_factory = list)
    edit_output_resolution: Optional[int] = None
    unified_edit: bool = False
    multi_image_edit: bool = False
    localized_edit_modes: list[Literal["annotate", "paint", "mask"]] = Field(default_factory = list)
    restores_unchanged_areas: bool = False
    notes: list[str] = Field(default_factory = list, max_length = 10)

    @model_validator(mode = "before")
    @classmethod
    def _what_works_here(cls, value: Any) -> Any:
        """A newer Unsloth may offer more than this one can ask for; that must not hide its model."""
        if not isinstance(value, dict):
            return value
        out = dict(value)
        limits = {"max_condition_images": MAX_REQUEST_IMAGES, "max_output_side": MAX_REQUEST_SIDE}
        for key, most in limits.items():
            if type(out.get(key)) is int:
                out[key] = min(out[key], most)
        if isinstance(modes := out.get("localized_edit_modes"), list):
            out["localized_edit_modes"] = [m for m in modes if m in ("annotate", "paint", "mask")]
        return out


class RemoteImageModel(BaseModel):
    id: str = Field(..., min_length = 1, max_length = 300)
    label: str = Field(..., min_length = 1, max_length = 300)
    family: Optional[str] = Field(None, max_length = 100)
    workflows: list[str] = Field(default_factory = lambda: ["txt2img"], max_length = 32)
    defaults: RemoteImageDefaults = Field(default_factory = RemoteImageDefaults)
    conditioning: RemoteImageConditioning = Field(default_factory = RemoteImageConditioning)
    max_images: int = Field(1, ge = 1, le = 32)
    supports_negative_prompt: bool = False
    negative_prompt_min_guidance: Optional[float] = None
    default_negative_prompt: Optional[str] = Field(None, max_length = 20000)
    default_negative_prompt_workflows: list[str] = Field(default_factory = list, max_length = 32)
    supports_guidance: bool = True
    supports_inpaint_only_masked: bool = False
    prompt_hint: Optional[str] = Field(None, max_length = 1000)

    @field_validator("conditioning", mode = "before")
    @classmethod
    def _no_conditioning(cls, value: Any) -> Any:
        return {} if value is None else value

    @field_validator("max_images", mode = "before")
    @classmethod
    def _most_images_here(cls, value: Any) -> Any:
        return min(value, 32) if type(value) is int else value


class ConnectedImageModel(BaseModel):
    provider_id: str
    provider_name: str
    provider_type: str
    id: str = Field(..., description = "Model id, sent as `model` with provider_id")
    label: str
    note: str
    max_images: int = Field(..., description = "Most images one request may ask for")
    max_inputs: int = Field(..., description = "Most input images an edit takes")
    choices: list[ConnectedImageChoice] = Field(default_factory = list)
    size_limits: Optional[ConnectedImageSizeLimits] = Field(
        None, description = "Bounds for width and height; null when only their shape is used"
    )
    remote: Optional[RemoteImageModel] = Field(
        None,
        description = "Set for a model on another computer running Unsloth: it takes the settings of a local model",
    )


class UnreachableImageComputer(BaseModel):
    provider_id: str
    provider_name: str
    problem: str = Field(..., description = "Why its image model cannot be used now")


class ConnectedImageModelsResponse(BaseModel):
    models: list[ConnectedImageModel] = Field(default_factory = list)
    unreachable: list[UnreachableImageComputer] = Field(
        default_factory = list,
        description = "Other computers running Unsloth whose image model cannot be used now",
    )
    checking: list[str] = Field(
        default_factory = list,
        description = "provider_id of the computers that have not answered yet; ask again shortly",
    )


class PeerImageModel(BaseModel):
    id: str = Field(..., min_length = 1, max_length = 300)
    label: str = Field(..., min_length = 1, max_length = 300)


class ReplacedModel(BaseModel):
    # Not a Literal: an unknown kind of a newer Unsloth must not hide its whole list.
    kind: str = Field(..., max_length = 20)
    model: str = Field("", max_length = 300)


class PeerImageModelsResponse(BaseModel):
    """The downloaded image models another Unsloth may load here."""

    models: list[PeerImageModel] = Field(default_factory = list, max_length = 500)
    may_unload: list[ReplacedModel] = Field(
        default_factory = list,
        max_length = 16,
        description = "Loaded models that such a load may take out of memory",
    )
    problem: Optional[str] = Field(
        None, max_length = 500, description = "Why its models are not listed, as a code or in words"
    )


class PeerImageLoadRequest(BaseModel):
    model: str = Field(..., min_length = 1, max_length = 300, description = "An id from peer-models")
    load_token: str = Field(..., pattern = r"^[A-Za-z0-9_-]{8,128}$")


class ComputerImageModels(PeerImageModelsResponse):
    provider_id: str
    provider_name: str


class ComputerImageModelsResponse(BaseModel):
    computers: list[ComputerImageModels] = Field(default_factory = list)


class ComputerImageLoadRequest(BaseModel):
    provider_id: str = Field(..., max_length = 200)
    model: str = Field(..., min_length = 1, max_length = 300)


class ComputerImageLoadResponse(BaseModel):
    load_id: str
    provider_id: str
    model: str
    label: str
    phase: Literal["loading", "ready", "error", "cancelled"]
    fraction: Optional[float] = None
    message: Optional[str] = None
    error: Optional[str] = None


class ChatImageModelsResponse(BaseModel):
    models: List[ChatImageModelRow] = Field(default_factory = list)


class DiffusionStatusResponse(BaseModel):
    """Current diffusion backend state."""

    chat_swap_available: bool = False
    chat_swap_model: Optional[str] = Field(
        None,
        description = "The image model a chat swap loads when the chat names none. Only answered to "
        "explicit_image, and only when a swap is available.",
    )

    load_id: Optional[str] = Field(
        None,
        description = "The load_token of the load in flight or resident (one Studio made up for a "
        "load sent without one); POST unload with expected_load_id set to it unloads that load only.",
    )
    resident_load_id: Optional[str] = Field(
        None,
        description = "The load_token of the model resident in the slot, also while another load is "
        "in flight over it (equal to load_id when none is); a failed replacement leaves this model loaded.",
    )
    model_ref: Optional[str] = Field(
        None,
        description = "Names the loaded model; POST generate or queue with expect_model set to it never runs on another.",
    )
    resident_mib: Optional[int] = Field(
        None,
        description = "Best-effort memory the resident model holds, in MiB; null when unknown.",
    )
    precision_options: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "Explicit transformer precision (int8, fp8, nvfp4, mxfp8) -> why a request for it would be "
        "refused for the loaded family on its card (the family deny list, a measured NVFP4 gate failure, or a recorded kernel-probe failure on "
        "the card), or null when nothing known rules it out. Null as a whole when nothing is loaded. The global NVFP4 switch is "
        "reported separately.",
    )
    text_encoder_options: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "Explicit text encoder precision (fp8, fp8_dynamic, int8, nvfp4) -> why it is not offered for the "
        "loaded model (the model has no such encoder file and no way to make it, or the card cannot run it), or null when it "
        "can be asked for. Null as a whole when nothing is loaded.",
    )
    precision_options_card: Optional[int] = Field(
        None,
        description = "The PHYSICAL GPU id (the index space of gpu_ids and the UI's GPU picker, not the torch "
        "ordinal under a CUDA_VISIBLE_DEVICES mask) precision_options was judged on (a kernel-probe verdict is per "
        "card), so a pick for another card does not inherit it; null when unknown or not on a GPU.",
    )
    multi_gpu: Optional[Dict[str, Any]] = Field(
        None,
        description = "Multi-GPU placement (component -> card, primary, secondary) and CFG-parallel state (armed, "
        "call counts, or why it declined); null when the load had one card to use. A multi-card load that kept "
        "everything on its primary card reports why it declined.",
    )
    replicas: Optional[Dict[str, Any]] = Field(
        None,
        description = "Native (sd.cpp) card replicas: one sd-server per card once a request waits, per card its role, "
        "status (planned, spawning, ready, busy, dead, refused), --mmap, host RAM priced and requests dispatched, plus "
        "waiting / in-flight counts; null when the load runs one sd-server.",
    )
    graph_engagement: Optional[Dict[str, Any]] = Field(
        None,
        description = "Compile / CUDA-graph engagement counters: this load's graph captures, replays and ungraphed "
        "denoiser calls (whole-step, per block, per-card segments, and the per-block graphs a whole-step graph falls "
        "back to), and the process's dynamo frame and graph-break totals; null when nothing is loaded.",
    )
    request_batching: Optional[Dict[str, str]] = Field(
        None,
        description = "How concurrent text-to-image requests share pipeline calls on this load: mode 'any', "
        "'compiled_sizes' (static compile, only batch sizes already compiled), 'measured' (an idle race measured a faster "
        "shared call on this card: only the winning batch sizes and shapes) or 'serial' (every request renders alone), "
        "with the reason; null when nothing is loaded.",
    )
    batch_race: Optional[Dict[str, Any]] = Field(
        None,
        description = "The batch race Studio runs by itself in idle time for this load's default shape: state "
        "'pending' (waiting for the first image and an idle spell, or resuming after a request stopped it), 'running', "
        "'measured' (the batch sizes with a stored verdict) or 'skipped' (with the reason), plus a one-line label; "
        "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE=0 turns it off.",
    )
    batch_trace: Optional[Dict[str, Any]] = Field(
        None,
        description = "Process counters for request batching: requests admitted, idle direct dispatches, joins, "
        "realized call sizes, why requests rendered alone, rows per pipeline call, and (with "
        "UNSLOTH_STUDIO_IMAGE_BATCH_TRACE=1) denoiser invocations, rows and block executions.",
    )
    fp8_gemm: Optional[Dict[str, Any]] = Field(
        None,
        description = "Which fp8 GEMM an fp8 load runs: path 'torchao_rowwise', or 'unit_scale_fallback' when this "
        "torch build has no row-wise fp8 kernel on the card (Windows wheels), plus the per-card probe verdict and "
        "eager call counts; null for a load without fp8.",
    )
    loaded: bool = Field(False, description = "Whether a diffusion model is loaded")
    evicted: List[str] = Field(
        default_factory = list,
        description = "Models this load unloaded to make room. Filled only on the load answer.",
    )
    evicted_slots: List[EvictedSlot] = Field(
        default_factory = list,
        description = "The same models as evicted, each with its kind and public model id.",
    )
    repo_id: Optional[str] = Field(None, description = "Loaded repo id or local path")
    display_repo_id: Optional[str] = Field(None, description = "Logical Hub id of a local snapshot")
    family: Optional[str] = Field(None, description = "Detected diffusion family")
    supported_families: List[str] = Field(default_factory = list, description = "Loadable families")
    modular_families: List[str] = Field(
        default_factory = list, description = "Loadable families shipped as Modular Diffusers pipelines"
    )
    supports_prompt_upsampler: bool = Field(
        False,
        description = "Whether the loaded family can enhance prompts with the FLUX.3 prompt upsampler",
    )
    prompt_upsampler_default: bool = Field(
        False, description = "Whether enhance_prompt defaults to on for the loaded family"
    )
    base_repo: Optional[str] = Field(None, description = "Companion diffusers base repo")
    device: Optional[str] = Field(None, description = "Device the pipeline is on")
    dtype: Optional[str] = Field(None, description = "Compute dtype")
    model_kind: Optional[str] = Field(
        None, description = "Resolved load kind: gguf | single_file | pipeline (gates GGUF-only UI)"
    )
    gguf_filename: Optional[str] = Field(
        None, description = "Loaded single-file checkpoint filename, or null for a pipeline"
    )
    gguf_variant: Optional[str] = Field(
        None, description = "Selected GGUF quantisation variant (for example Q8_0)"
    )
    component_files: Optional[Dict[str, str]] = Field(
        None,
        description = "Supplied text-encoder / VAE files by pipeline component (e.g. text_encoder_2: "
        "t5xxl_fp8_e4m3fn_scaled.safetensors); null when every companion came from the base repo",
    )
    cpu_offload: bool = Field(False, description = "Whether CPU offload is engaged")
    offload_policy: Optional[str] = Field(
        None, description = "Resolved offload policy: none | group | model | streaming | sequential"
    )
    denoiser_offload: Optional[str] = Field(
        None,
        description = "Under group offload, where the denoiser lives now: resident (only the text encoders "
        "stream) | partial | streamed (blocks move from CPU on every step). Null for other policies.",
    )
    vae_tiling: bool = Field(False, description = "Whether VAE tiling/slicing is enabled")
    memory_mode: Optional[str] = Field(None, description = "Requested memory mode")
    speed_mode: Optional[str] = Field(None, description = "Requested speed mode")
    speed_optims: list[str] = Field(
        default_factory = list, description = "Speed optimisations actually engaged"
    )
    text_encoder_quant: Optional[str] = Field(
        None, description = "Text-encoder quantisation engaged: fp8 | nvfp4 | null"
    )
    transformer_quant: Optional[str] = Field(
        None,
        description = "Transformer quant engaged on the dense fast path: int8 | fp8 | "
        "nvfp4 | mxfp8 | null (null = the GGUF transformer was loaded)",
    )
    transformer_stored_precision: Optional[str] = Field(
        None,
        description = "Precision a pre-quantized checkpoint is published in (bnb-4bit, fp8, ...), "
        "or null for a dense or GGUF one. `dtype` is the compute dtype.",
    )
    text_encoder_stored_precision: Optional[str] = Field(
        None,
        description = "bnb-4bit or bnb-8bit when the loaded text encoder is a pre-quantized one, else null.",
    )
    transformer_quant_backend: Optional[str] = Field(
        None,
        description = "Which NVFP4 kernel path the loaded DiT actually runs: flashinfer | "
        "torchao | null (null for every scheme but nvfp4). The scheme alone does not say: "
        "flashinfer is selected per device and falls back to torchao on a preflight failure, so "
        "this is the only place a render's speed can be attributed to the backend that served it.",
    )
    transformer_quant_backend_reason: Optional[str] = Field(
        None,
        description = "Why flashinfer is not serving an NVFP4 load that runs torchao: the on-demand "
        "install was refused (offline, opt-out, ineligible host) or failed and was rolled back. "
        "null when the backend is flashinfer, the scheme is not nvfp4, or no reason was recorded.",
    )
    attention_backend: Optional[str] = Field(
        None,
        description = "Attention backend engaged via the diffusers dispatcher (e.g. "
        "_native_cudnn), or null for the default SDPA",
    )
    transformer_cache: Optional[str] = Field(
        None, description = "Step cache engaged: fbcache | static | null"
    )
    baked_loras: list[str] = Field(
        default_factory = list,
        description = "Adapter ids baked into the transformer at load time, as GalleryImage.baked_loras "
        "records them; empty when the load baked none",
    )
    baked_lora_specs: list[dict] = Field(
        default_factory = list,
        description = "The baked adapters as the load requested them, [{id, weight}]; empty when none. The "
        "Images page compares a LoRA selection against it to tell whether Generate needs a reload first",
    )
    lora_slots: int = Field(
        0,
        description = "How many other LoRAs a request can put in the place of the baked ones without a reload, "
        "where they fit; 0 when any other LoRA needs one",
    )
    lora_fuse: Optional[str] = Field(
        None,
        description = "Whether the attached LoRA set is folded into the denoiser weights: fused | pending | "
        "disabled | bit_exact (speed mode off) | offload | quantized | unsupported; null without LoRAs",
    )
    transformer_cache_stats: Optional[dict] = Field(
        None,
        description = "Static step skip only: mode, schedule and the last generation's "
        "calls / computed / skipped transformer calls; null for any other cache",
    )
    render_engagement: Optional[dict] = Field(
        None,
        description = "What the last generation actually ran: fbcache = {computed, skipped} head-block "
        "decisions of First-Block-Cache (null when it is not installed). null before the first generation.",
    )
    workflows: list[str] = Field(
        default_factory = list,
        description = "Image workflows the loaded family supports (drives UI tab gating): "
        "txt2img, img2img, inpaint. Empty when nothing is loaded or on the native engine.",
    )
    conditioning: Optional[Dict[str, Any]] = Field(
        None,
        description = "Image-conditioning limits of the loaded model on the active engine: "
        "max_condition_images (total, including the source), alpha, dimension_multiple, "
        "max_output_side, max_output_pixels, reference_resolutions, edit_output_resolution (the output "
        "size an edit should default to, or null) and localized_edit_modes. "
        "Null when nothing is loaded.",
    )
    default_size: Optional[Dict[str, int]] = Field(
        None,
        description = "The width and height text-to-image starts at on this load when it is not the family's usual "
        "size: 512x512 for a load that renders on the CPU. Null = the usual size.",
    )
    engine: Optional[str] = Field(
        None,
        description = "Active diffusion engine: diffusers | sd_cpp | mlx (opt-in, Apple Silicon)",
    )
    native_mode: Optional[str] = Field(
        None,
        description = "Native sd.cpp execution mode: server (resident sd-server) | oneshot "
        "(per-image sd-cli) | null (diffusers engine)",
    )
    parses_prompt_attention: Optional[bool] = Field(
        None,
        description = "Native sd.cpp engine only: whether it reads (word:1.2) and [word] in the loaded model's prompts "
        "as weights (true) or as plain text (false). Null on the other engines and when nothing is loaded.",
    )
    fallback_reason: Optional[str] = Field(
        None,
        description = "Why diffusers was chosen over the native sd.cpp engine (null when none)",
    )
    mlx_fallback_reason: Optional[str] = Field(
        None,
        description = "Why an Apple Silicon load did not get the MLX engine (null when MLX is off, the host is "
        "not an Apple Silicon Mac, or MLX is in use)",
    )
    engine_routing: Optional[dict[str, Any]] = Field(
        None,
        description = "Per-request routing of the default Apple Silicon MLX engine: mode, default_engine, resident "
        "engines, txt2img_engine (where plain text-to-image runs next), engines_fit_together, last_served_by and "
        "last_reason. Null for every other engine.",
    )
    engine_forced: Optional[str] = Field(
        None,
        description = "Engine UNSLOTH_DIFFUSION_ENGINE pins (diffusers | sd_cpp); a load's own engine pick "
        "is ignored while set. Null when unset.",
    )
    native_unused_settings: Optional[Dict[str, Dict[str, str]]] = Field(
        None,
        description = "Load setting -> value -> why it does nothing on the native engine (stable-diffusion.cpp). Sent when the "
        "loaded pick runs or can run on it, and always on an install without PyTorch.",
    )
    native_engine_eligible: bool = Field(
        False,
        description = "Whether the loaded pick is a GGUF of a family the native sd.cpp engine can run "
        "(the binary itself is checked when a load asks for it).",
    )
    gguf_diffusers_allowed: Optional[bool] = Field(
        None,
        description = "False on a CPU-only host, where a GGUF of this family runs on the native sd.cpp "
        "engine only. Null unless native_engine_eligible.",
    )
    workflows_on_other_engine: List[str] = Field(
        default_factory = list,
        description = "Workflows the native sd.cpp engine lacks for the loaded GGUF and PyTorch has.",
    )
    lora_via_native: bool = Field(
        False,
        description = "LoRA is unavailable on the current engine for this GGUF, but reloading it on the "
        "native sd.cpp engine would apply LoRAs.",
    )
    supports_lora: bool = Field(
        False,
        description = "Whether the loaded model + quantisation can apply LoRA adapters (drives the "
        "LoRA picker's enabled state). torchao int8/fp8 builds support LoRA via the load-time "
        "bake: select the adapters when loading; weight changes apply live, a different adapter "
        "set needs a reload. False on unsupported families/quant (e.g. nvfp4/mxfp8, "
        "a whole-pipeline SDXL GGUF, or Qwen-Image on the native engine).",
    )
    lora_unavailable_reason: Optional[str] = Field(
        None,
        description = "Why the loaded model cannot apply LoRA adapters on its current engine, shown on the "
        "Images page in place of the LoRA picker. Null when supports_lora is true or nothing is loaded.",
    )
    tp_lora: bool = Field(
        False,
        description = "Whether the tensor-parallel denoiser runs LoRA adapters as side branches on its shards: "
        "adapters apply per request (no load-time bake), whatever the transformer quantization.",
    )
    supports_controlnet: bool = Field(
        False,
        description = "Whether the loaded model can apply a ControlNet (drives the ControlNet "
        "picker's enabled state). Diffusers only, for families with a ControlNet pipeline; False "
        "for the native engine, GGUF-via-diffusers, and torchao fp8/int8 dense.",
    )
    supports_inpaint_only_masked: bool = Field(
        False,
        description = "Whether the loaded model's inpaint pipeline can render only the masked area "
        "(`inpaint_only_masked`, diffusers padding_mask_crop). Diffusers only; False for the "
        "native and MLX engines and when nothing is loaded.",
    )
    supports_negative_prompt: bool = Field(
        True,
        description = "Whether the loaded model applies a negative prompt on this engine "
        "(drives the Negative prompt field). False for FLUX and Ideogram 4 on diffusers, and "
        "for FLUX.1 / Kontext / FLUX.2-dev on the native engine.",
    )
    negative_prompt_min_guidance: Optional[float] = Field(
        None,
        description = "The guidance Unsloth passes a negative prompt above (1 for classifier-free guidance, 0 "
        "for Z-Image and Krea 2 on diffusers); null when guidance does not gate it. Drives the Negative prompt hint.",
    )
    default_negative_prompt: Optional[str] = Field(
        None,
        description = "The negative prompt a guided request gets when it names none, or null for no text",
    )
    default_negative_prompt_workflows: list[str] = Field(
        default_factory = list,
        description = "The workflows that get default_negative_prompt; `hires` stands for Hires fix. Every other "
        "request that names no negative prompt runs without one.",
    )
    supports_guidance: bool = Field(
        True,
        description = "Whether the loaded model reads the guidance value on this engine (drives the Guidance "
        "control). False on diffusers for FLUX.3 Klein (distilled), whose pipeline has no guidance, and for "
        "distilled FLUX.2 klein checkpoints, which Flux2KleinPipeline runs without it.",
    )
    supports_live_preview: bool = Field(
        True,
        description = "Whether generations on this load can stream live denoise previews (drives the Live preview "
        "switch). False on the native and MLX engines and for families without a fitted preview map.",
    )
    prompt_hint: Optional[str] = Field(
        None,
        description = "How the loaded model reads prompts, in one or two sentences; null when "
        "it has no tip.",
    )
    samplers: list[Dict[str, Any]] = Field(
        default_factory = list,
        description = "Samplers the loaded model can run, each {id, label, schedule_types}; the "
        "first is 'default' (the shipped scheduler). Empty when there is no choice: flow-matching "
        "models, the native and MLX engines, or nothing loaded.",
    )
    sd_controls: Optional[Dict[str, Any]] = Field(
        None,
        description = "SDXL prompt weighting, CLIP skip, CFG rescale and variation seed: "
        "{prompt_weighting, clip_skip {min, max, default, same_as_default_through}, cfg_rescale "
        "{min, max, default, recommended}, variation_seed, vary_strength, prediction_type}. Null when "
        "the loaded model has none of them (every non-SDXL family, the native and MLX engines).",
    )
    supports_cfg_interval: bool = Field(
        False,
        description = "Whether generate accepts cfg_interval_end (Fast CFG) for the loaded model.",
    )
    shift_control: Optional[Dict[str, Any]] = Field(
        None,
        description = "The Shift control the loaded flow-matching model takes, or null to hide it: "
        "{node: 'sd3', shift} (one static shift, ComfyUI ModelSamplingSD3 / AuraFlow; shift = the "
        "loaded value or null when resolution-dependent) or {node: 'flux', base_shift, max_shift} "
        "(ComfyUI ModelSamplingFlux defaults). Diffusers engine only.",
    )
    hires: Optional[Dict[str, Any]] = Field(
        None,
        description = "The Hires fix control the loaded model takes, or null to hide it: {upscalers: [{id, label, "
        "kind}], default_upscaler, defaults: {scale, denoise}, max_side}.",
    )
    hires_unavailable_reason: Optional[str] = Field(
        None,
        description = "Why Hires fix is hidden for the loaded model, when there is a reason worth showing",
    )
    upscale_models: list[Dict[str, Any]] = Field(
        default_factory = list,
        description = "Model upscalers ({id, label, scale}) the Upscale workflow can use; empty = Lanczos only.",
    )
    textual_inversion: Optional[str] = Field(
        None,
        description = "Textual-inversion embedding format the loaded model takes ('sdxl'), or null when "
        "it takes none. Embeddings are listed by GET /api/models/diffusion-embeddings.",
    )
    load_notice: Optional[str] = Field(
        None,
        description = "What to tell the user about the last load: a damaged model file it did not use (null when none)",
    )
    weights_notice: Optional[str] = Field(
        None,
        description = "Why a local folder's own weights are used instead of the smaller hosted file (null when there is nothing to tell)",
    )
    slower_notice: Optional[str] = Field(
        None,
        description = "Why the loaded model runs uncompiled and slower, and what to install (null when it does not)",
    )
    slower_command: Optional[str] = Field(
        None,
        description = "The install command in slower_notice (null when it has none)",
    )
    processor_notice: Optional[str] = Field(
        None,
        description = "Why the loaded model runs on the processor of a computer with a graphics card (null when it does not)",
    )
    engine_build: Optional[Dict[str, str]] = Field(
        None,
        description = "{name, reason} of the native engine's build when it is not the usual one for the card, else null",
    )
    # declare provenance explicitly because Pydantic extra="ignore" would otherwise discard it.
    resolved: Optional[Dict[str, DiffusionResolvedControl]] = Field(
        None,
        description = "Per-control resolved value + provenance (source auto|explicit + reason), "
        "keyed by Advanced control name; null when unloaded or unavailable.",
    )
    generation_defaults: Optional[Dict[str, float]] = Field(
        None,
        description = "Default steps and guidance for the loaded model (file header before base repo); "
        "null when unloaded or on an engine that does not report it.",
    )
    generation_defaults_from_header: bool = Field(
        False,
        description = "The model that the load found decides the defaults, not the name of its file",
    )


class DiffusionLoadUnloadedResponse(DiffusionStatusResponse):
    """POST /images/unload with expected_load_id that unloaded that load: the state it left behind."""

    unloaded: Literal[True] = Field(..., description = "Always true: that load was unloaded")
    outcome: Literal["unloaded"] = Field(..., description = "Always unloaded")


DiffusionUnloadResponse = Union[
    DiffusionLoadUnloadedResponse, MediaUnloadOutcome, DiffusionStatusResponse
]


class DiffusionInferenceInfo(BaseModel):
    """bf16 component sizes and 0.1 GB resident estimates by transformer quantization scheme."""

    family: str = Field(..., description = "Diffusion family name (auto-policy table key).")
    transformer_bf16_gb: float = Field(..., description = "bf16-resident transformer size in GB.")
    text_encoders_bf16_gb: float = Field(
        ..., description = "bf16-resident text encoder(s) size in GB."
    )
    vae_bf16_gb: float = Field(..., description = "bf16-resident VAE size in GB.")
    estimated_resident_gb: Dict[str, float] = Field(
        ...,
        description = "Estimated resident GB keyed by scheme: bf16, int8, fp8, mxfp8, nvfp4.",
    )


class ImageModelToolsRequest(BaseModel):
    repo_ids: List[Annotated[str, Field(max_length = 512)]] = Field(..., max_length = 1000)


class ImageModelToolsResponse(BaseModel):
    models: Dict[str, List[str]]


class DiffusionInferenceInfoResponse(BaseModel):
    """Static per-family footprint summary for the Advanced Dtype tradeoff (GET
    /api/inference/images/info). Hardware-independent: no GPU probing, so it is served
    from the pure auto-policy tables and is safe to fetch before anything is loaded."""

    families: List[DiffusionInferenceInfo] = Field(default_factory = list)


_PHOTO_FIELDS = (
    "image",
    "images",
    "image[]",
    "init_image",
    "reference_images",
    "mask",
    "mask_image",
)


class ImageGenerationRequest(BaseModel):
    """OpenAI ``CreateImageRequest`` for ``POST /v1/images/generations``.

    ``prompt`` is the only required field, per the spec. Unlisted OpenAI fields
    are ignored (Pydantic's default), matching dall-e-2's treatment of the
    GPT-image-only parameters."""

    prompt: str = Field(..., min_length = 1, description = "Text description of the image(s).")
    model: Optional[str] = Field(
        None, description = "Model id (informational; the loaded image model is used)."
    )
    n: int = Field(1, ge = 1, le = 10, description = "Number of images to generate (1-10).")
    size: str = Field(
        "auto", description = "'auto' or '<width>x<height>' (256-2048, each a multiple of 16)."
    )
    response_format: Literal["url", "b64_json"] = Field(
        "url",
        description = "Return each image as a URL or a base64-encoded PNG. Omitted: a URL, or base64 when "
        "model is one of OpenAI's GPT Image names or stream is set.",
    )
    output_format: Literal["png", "jpeg", "webp"] = Field(
        "png",
        description = "Encoding of the returned images: 'png' (default, lossless), 'jpeg' or "
        "'webp' (lossy, smaller and faster). jpeg and webp come back as b64_json; the gallery "
        "copy is always a lossless PNG.",
    )
    output_compression: Optional[int] = Field(
        None,
        ge = 0,
        le = 100,
        description = "Compression level (0-100) for jpeg and webp, used as the encoder quality; "
        "100 when omitted. Ignored for png.",
    )
    user: Optional[str] = Field(None, description = "End-user identifier (accepted, unused).")
    stream: Optional[bool] = Field(
        None,
        description = "Return the finished images as OpenAI's image_generation events instead of JSON.",
    )
    partial_images: Optional[int] = Field(
        None,
        description = "With stream: more than 0 also sends each finished image as one partial_image "
        "event. There are no unfinished previews.",
    )
    width: Optional[int] = Field(
        None,
        ge = 256,
        le = 2048,
        description = "[x-unsloth] Image width in pixels (multiple of 16); send with height "
        "instead of size.",
    )
    height: Optional[int] = Field(
        None,
        ge = 256,
        le = 2048,
        description = "[x-unsloth] Image height in pixels (multiple of 16); send with width "
        "instead of size.",
    )
    steps: Optional[int] = Field(
        None, ge = 1, le = 100, description = "[x-unsloth] Denoising steps (default per model)."
    )
    guidance: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 20.0,
        description = "[x-unsloth] Classifier-free guidance scale (default per model).",
    )
    seed: MediaSeed = Field(
        None,
        description = "[x-unsloth] Seed for a repeatable image (random if omitted or -1). With n > 1 "
        "each image derives its own seed from it.",
    )
    negative_prompt: Optional[str] = Field(
        None,
        description = "[x-unsloth] What to avoid, on models that take a negative prompt. Omitted: the model's own "
        "text, if it has one. An empty string: none.",
    )
    loras: Optional[list[LoraSpec]] = Field(
        None,
        max_length = 8,
        description = "[x-unsloth] LoRA adapters for this generation (discovery id + weight), as on "
        "/images/generate. Omitted: the adapters a diffusers load was loaded with (baked in, or applied "
        "per generation on a dense build), at their load weights; none for a load that named none, and "
        "none on the native sd.cpp and MLX engines. An empty list renders without any.",
    )

    @model_validator(mode = "before")
    @classmethod
    def _photos_go_to_the_edits_address(cls, data):
        # Dropped without a word, the answer would be a new picture that has nothing to do with the photo.
        if isinstance(data, dict) and any(data.get(name) for name in _PHOTO_FIELDS):
            from core.inference.openai_image_edits import SEND_TO_EDITS_MSG, holds_photo
            if any(holds_photo(data.get(name)) for name in _PHOTO_FIELDS):
                raise PydanticCustomError("photo_not_supported", SEND_TO_EDITS_MSG)
        return data

    @model_validator(mode = "before")
    @classmethod
    def _null_response_format_is_omitted(cls, data):
        # An explicit null response_format is the default, so it counts as omitted: jpeg/webp then answer inline.
        if isinstance(data, dict) and data.get("response_format", ...) is None:
            data = {k: v for k, v in data.items() if k != "response_format"}
        return data

    @field_validator("n", "size", "response_format", "output_format", mode = "before")
    @classmethod
    def _null_means_default(cls, value, info):
        # OpenAI marks these nullable WITH a default, so an explicit null means "use the default": coalesce rather than 400.
        if value is None:
            return cls.model_fields[info.field_name].default
        return value

    @field_validator("loras")
    @classmethod
    def _unique_lora_ids(cls, value: Optional[list[LoraSpec]]) -> Optional[list[LoraSpec]]:
        # Repeated ids would stack the same adapter past the weight bound.
        if value:
            seen: set[str] = set()
            for spec in value:
                if spec.id in seen:
                    raise ValueError(
                        f"duplicate LoRA id '{spec.id}'; list each adapter at most once"
                    )
                seen.add(spec.id)
        return value


class ImageGenerationData(BaseModel):
    """One image in an ``ImagesResponse`` (OpenAI ``Image``). Exactly one of
    ``url`` / ``b64_json`` is set, per the request's ``response_format``; the
    route serializes with ``exclude_none`` so the unused key is omitted."""

    b64_json: Optional[str] = Field(
        None,
        description = "Base64-encoded image (response_format=b64_json), PNG unless "
        "output_format asked for jpeg or webp.",
    )
    url: Optional[str] = Field(None, description = "URL to the PNG bytes (response_format=url).")


class ImageGenerationResponse(BaseModel):
    """OpenAI ``ImagesResponse``. dall-e-shaped: the GPT-image-only top-level
    fields (background/size/quality/usage) are omitted, since our sizes wouldn't
    satisfy their fixed enums and we report no token usage. ``output_format`` is
    echoed only when the request set it, so a default response is unchanged."""

    created: int = Field(..., description = "Unix timestamp (seconds) the images were created.")
    data: list[ImageGenerationData] = Field(..., description = "The generated images.")
    output_format: Optional[Literal["png", "jpeg", "webp"]] = Field(
        None,
        description = "Encoding of data[].b64_json; present only when the request sent output_format.",
    )


class AudioSpeechRequest(BaseModel):
    """OpenAI ``CreateSpeechRequest`` for ``POST /v1/audio/speech``.

    ``voice`` picks a saved voice or a built-in speaker; OpenAI's own voice names are accepted
    and ignored. ``reference`` clones from uploaded audio, a history clip or a saved voice."""

    input: str = Field(..., min_length = 1, description = "The text to synthesize.")
    model: Optional[str] = Field(
        None,
        description = (
            "Model id. A downloaded text-to-speech model named here is loaded first when "
            "model auto-switch is on; otherwise the loaded audio model is used."
        ),
    )
    voice: Optional[Union[str, "AudioSpeechVoice"]] = Field(
        None,
        description = (
            'A saved voice\'s id (or {"id": ...}), else a built-in speaker of the model. Other '
            "names, such as OpenAI's, are ignored."
        ),
    )
    reference: Optional["AudioSourceRef"] = Field(
        None,
        description = "[x-unsloth] Audio to clone: an uploaded input, a history clip or a saved voice.",
    )
    reference_text: Optional[str] = Field(
        None,
        max_length = 4000,
        description = "[x-unsloth] What is said in the reference, for models that use it.",
    )
    response_format: Optional[str] = Field(
        None,
        description = (
            "Output format: wav, mp3, flac, opus, aac or pcm. If omitted, local /v1 requests "
            "use MP3 when available. Other defaults and explicit null use WAV."
        ),
    )
    stream_format: Optional[Literal["audio", "sse"]] = Field(
        None, description = "Only 'audio' (the whole file in one response) is supported."
    )
    speed: Optional[float] = Field(
        None, ge = 0.25, le = 4.0, description = "Speech rate, applied where the model supports it."
    )
    instructions: Optional[str] = Field(
        None,
        description = "Scene or music-description instructions for compatible audio models.",
    )
    language: Optional[str] = Field(
        None,
        description = "Target-language hint for compatible audio models.",
    )
    seed: Optional[int] = Field(
        None,
        ge = -(2**63),
        le = 2**64 - 1,
        description = "Best-effort deterministic generation seed.",
    )
    max_new_tokens: Optional[int] = Field(
        None,
        ge = 1,
        description = (
            "Maximum generated audio tokens/frames; MiniMax Music 3 uses 25 frames per second."
        ),
    )
    audio_options: Optional[Dict[str, Any]] = Field(
        None,
        description = (
            "[x-unsloth] Per-model request options ({name: value}) for audio GGUF models, as listed "
            "in the loaded model's audio_options. Unknown names are dropped."
        ),
    )
    provider_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Saved connection ID. When set, Studio synthesizes speech "
        "using the connection's provider and the requested model, voice, and speed.",
    )
    provider_base_url: Optional[str] = Field(
        None,
        description = "[x-unsloth] Browser-snapshotted connection base URL. Required with a "
        "legacy encrypted_api_key so an edit cannot route that key to another endpoint.",
    )
    encrypted_api_key: Optional[str] = Field(
        None,
        description = "[x-unsloth] Per-request key for a browser still holding a legacy "
        "provider key, used when the connection has none saved server side.",
    )

    @field_validator("response_format", mode = "before")
    @classmethod
    def _null_format_means_default(cls, value):
        # openai marks response_format nullable with a default, so an explicit null means wav
        return "wav" if value is None else value


class AudioGalleryItem(BaseModel):
    """One persisted TTS clip. ``url`` serves the WAV bytes (auth required)."""

    id: str
    url: str
    prompt: str
    model: str
    audio_type: str
    sample_rate: int
    duration_s: float
    created_at: str
    archived: bool = Field(False, description = "Moved to the archived shelf, hidden from history")
    workflow: Optional[str] = Field(
        None,
        description = "Audio page workflow that made the clip: speak, clone, edit, convert, music or separate",
    )
    order_at: Optional[float] = Field(
        None,
        description = "Sort key (epoch-second scale): the manual key once dragged, else the file mtime",
    )
    group_id: Optional[str] = Field(None, description = "Clips made by one run share this id")
    role: Optional[str] = Field(None, description = "The clip's part in its run, e.g. output")
    source_clip_id: Optional[str] = Field(
        None, description = "History clip the run took its reference from"
    )
    voice_id: Optional[str] = Field(None, description = "Saved voice the run spoke in")
    settings: Optional[Dict[str, Any]] = Field(
        None, description = "Language, options, speed and whether a transcript was used"
    )
    reference_name: Optional[str] = Field(None, description = "Name of the reference clip or voice")
    source_input_id: Optional[str] = Field(
        None, description = "Uploaded input a conversion took its recording from"
    )
    source_name: Optional[str] = Field(None, description = "Name of the recording a run converted")
    target_builtin: Optional[str] = Field(
        None, description = "Built-in voice a conversion converted to"
    )
    target_clip_id: Optional[str] = Field(
        None, description = "History clip a conversion took its target voice from"
    )
    target_input_id: Optional[str] = Field(
        None, description = "Uploaded input a conversion took its target voice from"
    )
    source_saved: bool = Field(False, description = "Served at /audio/gallery/{id}/source/file")


_AUDIO_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"
# A run names audio by id only. Option names with these words carry a location...
_AUDIO_FILE_OPTION_WORDS = frozenset({"path", "paths", "file", "files", "dir", "url", "uri"})
# Options ending in audio, ref, video etc. name clip files; min_new_audio_steps is a setting.
_AUDIO_CLIP_OPTION_ENDINGS = frozenset({"audio", "wav", "ref", "video", "image", "img", "midi"})


def _names_a_file(name: str, value: Any) -> bool:
    words = re.split(r"[^a-z0-9]+", name.lower())
    # Vevo2's target_voice, VibeVoice's voice_samples: files, but no word of theirs gives that away.
    if name.lower() in FILE_OPTIONS or any(word in _AUDIO_FILE_OPTION_WORDS for word in words):
        return True
    return isinstance(value, str) and words[-1] in _AUDIO_CLIP_OPTION_ENDINGS


class AudioSourceRef(BaseModel):
    """Audio named by id: an uploaded input, a history clip or a saved voice. Exactly one."""

    model_config = ConfigDict(extra = "forbid")

    input_id: Optional[str] = Field(None, pattern = _AUDIO_ID_PATTERN)
    clip_id: Optional[str] = Field(None, pattern = _AUDIO_ID_PATTERN)
    voice_id: Optional[str] = Field(None, pattern = _AUDIO_ID_PATTERN)

    @model_validator(mode = "after")
    def _exactly_one(self):
        named = [v for v in (self.input_id, self.clip_id, self.voice_id) if v]
        if len(named) != 1:
            raise ValueError("Name exactly one of input_id, clip_id or voice_id.")
        return self


class AudioSpeechVoice(BaseModel):
    """OpenAI's custom-voice object: here a saved voice's id."""

    id: str = Field(..., pattern = _AUDIO_ID_PATTERN)


class AudioPronunciation(BaseModel):
    """Say ``word`` as ``say``: the model reads the respelling, history keeps the word."""

    model_config = ConfigDict(extra = "forbid", str_strip_whitespace = True)

    word: str = Field(..., min_length = 1, max_length = 80)
    say: str = Field(..., min_length = 1, max_length = 200)


class AudioGenerateRequest(ChatCompletionRequest):
    """``POST /audio/generate``: speak the last user message, as chat's read aloud does."""

    voice_id: Optional[str] = Field(
        None,
        pattern = _AUDIO_ID_PATTERN,
        description = (
            "[x-unsloth] A saved voice to speak in, as the Audio page's Speak does; the loaded "
            "model must clone. Language, instructions, options, seed and the token cap apply."
        ),
    )
    persist: bool = Field(
        True, description = "[x-unsloth] Keep the clip in Audio history. Read aloud sends false."
    )
    voice: Optional[str] = Field(
        None, max_length = 200, description = "[x-unsloth] A built-in speaker from audio_voices."
    )
    take: Optional[int] = Field(
        None,
        ge = 1,
        le = 4,
        description = "[x-unsloth] One of several takes of a text; its clips share group_id.",
    )
    group_id: Optional[str] = Field(None, pattern = r"^[0-9a-f]{32}$")
    part: bool = Field(
        False,
        description = "[x-unsloth] One line of a story: reachable by id, never listed in history, "
        "deleted once joined or after 7 days.",
    )
    pronunciations: Optional[List[AudioPronunciation]] = Field(
        None,
        max_length = 200,
        description = "[x-unsloth] How to say words in this clip, over the saved pronunciations.",
    )
    use_pronunciations: bool = Field(
        True, description = "[x-unsloth] False reads the text exactly as written."
    )

    @model_validator(mode = "after")
    def _take_fields(self):
        if (self.take is None) != (self.group_id is None):
            raise ValueError("take and group_id go together.")
        if self.part and self.take is not None:
            raise ValueError("A part is not a take: send part without take and group_id.")
        return self


class AudioRunInputs(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    reference: Optional[AudioSourceRef] = None
    source: Optional[AudioSourceRef] = None
    reference_text: Optional[str] = Field(None, max_length = 4000)
    emotion: Optional[AudioSourceRef] = None
    target: Optional[AudioSourceRef] = None
    # A 5 minute source (CONVERT_SOURCE_MAX_SECONDS) runs well past 4000 characters of speech.
    source_text: Optional[str] = Field(None, max_length = 16000)


class AudioConvertParams(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    mode: Literal["speech", "singing"] = "speech"
    pitch: Optional[int] = Field(None, ge = -24, le = 24)
    pitch_auto: bool = False
    style: Literal["source", "target"] = "source"
    voice: Optional[Literal["default", "manthos", "chocola", "fraise"]] = None


class AudioRunEdit(BaseModel):
    """Words: client-rendered DotTTS markup or FireRedAudio instructions, checked against both
    transcripts. Delivery (FireRedAudio): numbers only."""

    model_config = ConfigDict(extra = "forbid")

    mode: Literal["words", "delivery"] = "words"
    markup: Optional[str] = Field(None, max_length = 8000)
    instructions: Optional[List[Annotated[str, Field(min_length = 1, max_length = 300)]]] = Field(
        None, max_length = 8
    )
    speed: Optional[float] = Field(None, ge = 0.5, le = 2.0)
    pitch_steps: Optional[int] = Field(None, ge = 1, le = 12)


class AudioMusicRange(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    start_s: float = Field(..., ge = 0, le = 24 * 3600)
    end_s: float = Field(..., gt = 0, le = 24 * 3600)

    @model_validator(mode = "after")
    def _ordered(self):
        if self.end_s <= self.start_s:
            raise ValueError("A range must end after it starts.")
        return self


class AudioMusicEdit(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    action: Literal["repaint", "extend", "cover", "continue", "inpaint", "restyle"]
    ranges: List[AudioMusicRange] = Field(default_factory = list, max_length = 8)
    strength: Optional[float] = Field(None, ge = 0, le = 1)
    extend_s: Optional[float] = Field(None, gt = 0, le = 600)


class AudioRunRequest(BaseModel):
    """``POST /audio/run``: one Audio page run. Audio is named by id; the server picks the files."""

    model_config = ConfigDict(extra = "forbid")

    workflow: Literal["clone", "speak", "edit", "convert", "music", "separate"]
    model: Optional[str] = Field(
        None,
        max_length = 512,
        description = "A downloaded audio model to load first when model auto-switch is on; "
        "otherwise the loaded model runs it",
    )
    # Required except for a conversion or a separation (the routes answer those given text with a 400).
    text: Optional[str] = None
    language: Optional[str] = Field(None, max_length = 64)
    instructions: Optional[str] = Field(None, max_length = 4000)
    inputs: AudioRunInputs = Field(default_factory = AudioRunInputs)
    mode: Optional[Literal["song", "sfx", "edit"]] = None
    lyrics: Optional[str] = Field(None, max_length = 20000)
    instrumental: bool = False
    duration_s: Optional[float] = Field(
        None,
        ge = 0.5,
        allow_inf_nan = False,
        description = "Length wanted. More than the model can make becomes its longest; "
        "see applied and warnings.",
    )
    variations: int = Field(1, ge = 1, le = 4)
    # Music edits carry an action; speech edits (workflow edit) never do.
    edit: Optional[Union[AudioMusicEdit, AudioRunEdit]] = None
    options: Optional[Dict[str, Any]] = Field(
        None, description = "Per-model options, as listed in audio_options or by a tool panel"
    )
    speed: Optional[float] = Field(None, ge = 0.25, le = 4.0)
    seed: Optional[int] = Field(None, ge = -(2**63), le = 2**64 - 1)
    max_tokens: Optional[int] = Field(None, ge = 1)
    convert: Optional[AudioConvertParams] = None
    take: Optional[int] = Field(None, ge = 1, le = 4)
    group_id: Optional[str] = Field(None, pattern = r"^[0-9a-f]{32}$")
    part: bool = Field(
        False,
        description = "One line of a story, for speak and clone: reachable by id, never listed in "
        "history, deleted once joined or after 7 days",
    )
    cancel_id: Optional[str] = Field(
        None,
        min_length = 8,
        max_length = 64,
        pattern = r"^[A-Za-z0-9_-]+$",
        description = "Your id for this run; POST it to /audio/cancel to stop the run",
    )
    provider_id: Optional[str] = Field(
        None,
        description = "[x-unsloth] Saved connection ID. When set, Speak synthesizes the text on "
        "that connection with `model` and the clip is saved to history.",
    )
    voice: Optional[str] = Field(
        None, max_length = 256, description = "Voice on the connection named by `provider_id`."
    )
    pronunciations: Optional[List[AudioPronunciation]] = Field(
        None,
        max_length = 200,
        description = "How speak and clone say words in this run, over the saved pronunciations",
    )
    use_pronunciations: bool = Field(True, description = "False reads the text exactly as written")

    @model_validator(mode = "after")
    def _take_fields(self):
        if (self.take, self.group_id) != (None, None) and (
            self.workflow not in ("music", "speak", "clone")
            or self.variations != 1
            or None in (self.take, self.group_id)
        ):
            raise ValueError(
                "take and group_id go together, for music, speak or clone with variations 1."
            )
        if self.part and (self.take is not None or self.workflow not in ("speak", "clone")):
            raise ValueError("part is for speak or clone, without take and group_id.")
        return self

    @model_validator(mode = "after")
    def _fields_of_the_workflow(self):
        inputs = self.inputs
        if self.workflow == "convert":
            if self.text is not None:
                raise ValueError("A conversion takes no text.")
            if inputs.reference is not None or inputs.emotion is not None:
                raise ValueError("A conversion takes inputs.source and inputs.target.")
            if self.convert is None:
                self.convert = AudioConvertParams()
            return self
        if self.text is None and self.workflow != "separate":
            raise ValueError("text is required.")
        # inputs.source also carries a Music edit's clip; the route refuses it elsewhere.
        if self.convert is not None or any(
            v is not None for v in (inputs.target, inputs.source_text)
        ):
            raise ValueError("convert and the target inputs are for workflow convert.")
        return self

    @model_validator(mode = "after")
    def _edit_fields(self):
        if self.workflow == "edit" and not isinstance(self.edit, AudioRunEdit):
            raise ValueError("Send edit with workflow edit.")
        if isinstance(self.edit, AudioRunEdit) and self.workflow != "edit":
            raise ValueError("A speech edit is for workflow edit.")
        if self.workflow == "edit" and (
            self.inputs.reference is not None or self.inputs.emotion is not None
        ):
            raise ValueError("An edit takes inputs.source, not a reference or emotion clip.")
        return self

    @field_validator("options")
    @classmethod
    def _no_file_options(cls, value):
        if value is None:
            return value
        for name, option in value.items():
            if _names_a_file(str(name), option):
                raise ValueError(f"Option '{name}' is not accepted; name audio by id in inputs.")
            if isinstance(option, (dict, list)):
                raise ValueError(f"Option '{name}' must be a single value.")
        return value

    @model_validator(mode = "after")
    def _workflow_fields(self):
        if self.workflow == "music":
            if self.mode is None:
                raise ValueError("Pick a music mode: song, sfx or edit.")
            if self.text is None:
                raise ValueError("text is required for music.")
        elif self.workflow not in ("convert", "separate") and not self.text:
            raise ValueError("text must not be empty.")
        return self


class AudioRunClip(BaseModel):
    id: str
    role: str = "output"
    url: str
    sample_rate: int
    duration_s: float
    workflow: str
    seed: Optional[int] = None
    voice_id: Optional[str] = None
    source_clip_id: Optional[str] = None


class AudioRunAudio(BaseModel):
    data: str
    format: str = "wav"
    sample_rate: int
    seed: Optional[int] = None


class AudioRunResponse(BaseModel):
    clips: List[AudioRunClip] = Field(default_factory = list)
    # One separation's stems share it; None for a single clip.
    group_id: Optional[str] = None
    model: str
    audio: Optional[AudioRunAudio] = Field(
        None, description = "The audio inline, only when saving it to history failed"
    )
    ignored_options: List[str] = Field(
        default_factory = list, description = "Sent options the model does not take; not sent"
    )
    applied: Dict[str, Any] = Field(
        default_factory = dict,
        description = "Values Unsloth Studio used for settings it can change, e.g. duration_s",
    )
    warnings: List[str] = Field(default_factory = list)

    @model_validator(mode = "after")
    def _ignored_option_warnings(self):
        # FastAPI validates the response model again, so add each line once.
        for name in self.ignored_options:
            line = f"Ignored option {name}: the model does not take it."
            if line not in self.warnings:
                self.warnings.append(line)
        return self


class AudioInputRecord(BaseModel):
    id: str
    name: str
    duration_s: float
    sample_rate: int
    channels: int
    url: str
    expires_at: str


class AudioInputTranscribeRequest(SttContextSettings):
    model_config = ConfigDict(extra = "forbid")

    model: str = Field(..., min_length = 1, max_length = 512)
    engine: Optional[str] = Field(None, max_length = 64)
    device: Optional[Literal["auto", "cpu", "gpu"]] = None
    language: Optional[str] = Field(None, max_length = 64)
    purpose: Literal["reference", "convert", "edit"] = "reference"


class AudioInputTranscript(BaseModel):
    text: str
    language: Optional[str] = None
    model: str


class TranscribeSourceRef(BaseModel):
    """The audio to transcribe, by id: an upload, a history clip or a saved voice. Exactly one."""

    model_config = ConfigDict(extra = "forbid")

    input_id: Optional[str] = Field(None, pattern = _AUDIO_ID_PATTERN)
    clip_id: Optional[str] = Field(None, pattern = _AUDIO_ID_PATTERN)
    voice_id: Optional[str] = Field(None, pattern = _AUDIO_ID_PATTERN)

    @model_validator(mode = "after")
    def _exactly_one(self):
        named = [v for v in (self.input_id, self.clip_id, self.voice_id) if v]
        if len(named) != 1:
            raise ValueError("Name exactly one of input_id, clip_id or voice_id.")
        return self


class TranscribeSourceRequest(SttContextSettings):
    """``POST /audio/transcribe/source``: Audio page audio named by id, transcribed and saved."""

    model_config = ConfigDict(extra = "forbid")

    source: TranscribeSourceRef
    model: str = Field(..., min_length = 1, max_length = 512)
    engine: Optional[str] = Field(None, max_length = 64)
    device: Optional[Literal["auto", "cpu", "gpu"]] = None
    language: Optional[str] = Field(None, max_length = 64)
    timestamps: bool = Field(False, description = "Ask for segment and word timestamps")
    speakers: bool = Field(False, description = "Keep who spoke each segment, when the model tells")
    speaker_accent: Optional[str] = Field(
        None,
        max_length = 200,
        description = (
            "Optional accent of the speaker, such as 'Chinese-accented English'. Sent as a text hint "
            "to models that take one (stt capabilities 'accent_hint'); the transcript stays in the "
            "spoken language."
        ),
    )
    vocabulary: Optional[str] = Field(
        None,
        max_length = 2000,
        description = (
            "Optional names and unusual words to listen for. Sent as a text hint to models that take "
            "one (stt capabilities 'vocabulary')."
        ),
    )
    translate: bool = Field(
        False, description = "Write the speech in English (stt capabilities 'translate')"
    )
    title: Optional[str] = Field(None, max_length = 255, description = "Defaults to the source's name")
    persist: bool = Field(True, description = "Save the transcript to history")
    provider_id: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Saved connection ID. When set, the audio goes to that connection's "
        "/audio/transcriptions as `model`; engine and device are ignored.",
    )


class AudioAnalyzeRequest(TranscribeSourceRef):
    """``POST /audio/analyze``: measure one clip, upload or voice; nothing is saved."""

    expected_text: Optional[str] = Field(
        None, max_length = 20000, description = "Text the audio should say; adds match_score"
    )


class AudioAnalyzeResponse(BaseModel):
    duration_s: float
    sample_rate: int
    channels: int
    integrated_lufs: Optional[float] = Field(None, description = "BS.1770 loudness; None for silence")
    true_peak_dbtp: Optional[float] = None
    clipped_samples: int
    clipping_ratio: float
    speech_start_s: Optional[float] = None
    speech_end_s: Optional[float] = None
    transcript: Optional[str] = None
    match_score: Optional[float] = Field(
        None,
        description = "1 - word error rate against expected_text; null when the texts are too "
        "long to align",
    )
    stt_model: Optional[str] = None


class AudioCancelRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    cancel_id: str = Field(..., min_length = 8, max_length = 64, pattern = r"^[A-Za-z0-9_-]+$")


class TranscriptPatch(BaseModel):
    """``PATCH /audio/transcripts/{id}``: archive or restore, name speakers (None clears), fix words."""

    model_config = ConfigDict(extra = "forbid")

    archived: Optional[bool] = None
    # transcript_gallery.set_speaker_names validates ids and lengths against the record.
    speaker_names: Optional[Dict[str, Optional[str]]] = None
    text: Optional[str] = Field(None, min_length = 1, max_length = 4_000_000)
    segments: Optional[List[Dict[str, Any]]] = None
    words: Optional[List[Dict[str, Any]]] = None


class AudioVoice(BaseModel):
    id: str
    name: str
    transcript: Optional[str] = None
    language: Optional[str] = None
    description: Optional[str] = None
    tags: List[str] = Field(default_factory = list)
    duration_s: float
    sample_rate: int
    created_at: str
    url: str


AudioVoiceTags = Annotated[List[Annotated[str, Field(max_length = 32)]], Field(max_length = 8)]


class AudioVoiceCreate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    source: AudioSourceRef
    name: str = Field(..., min_length = 1, max_length = 80)
    transcript: Optional[str] = Field(None, max_length = 4000)
    language: Optional[str] = Field(None, max_length = 64)
    description: Optional[str] = Field(None, max_length = 160)
    tags: Optional[AudioVoiceTags] = None

    @model_validator(mode = "after")
    def _from_input_or_clip(self):
        if self.source.voice_id:
            raise ValueError("A voice is saved from an input or a history clip.")
        return self


class AudioVoicePatch(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: Optional[str] = Field(None, min_length = 1, max_length = 80)
    transcript: Optional[str] = Field(None, max_length = 4000)
    language: Optional[str] = Field(None, max_length = 64)
    description: Optional[str] = Field(None, max_length = 160)
    tags: Optional[AudioVoiceTags] = None


class AudioVoiceListResponse(BaseModel):
    voices: List[AudioVoice] = Field(default_factory = list)


class AudioCatalogModel(BaseModel):
    """One audio.cpp model Unsloth Studio can offer: an umbrella folder or a Community repo."""

    id: str
    repo_id: str
    folder: str = ""
    source: Literal["umbrella", "community"]
    display_name: str
    family: Optional[str] = None
    task: Literal["tts", "music", "asr", "sep", ""] = ""
    separation_goal: Optional[Literal["stems", "speakers", "voice", "restore"]] = None
    workflows: List[
        Literal["speak", "clone", "edit", "convert", "music", "separate", "transcribe"]
    ] = Field(default_factory = list)
    tools: Dict[str, str] = Field(default_factory = dict)
    description: Optional[str] = None
    languages: Optional[List[str]] = None
    status: Optional[Literal["supported", "community", "experimental", "testing", "wip"]] = None
    size_bytes: Optional[int] = None
    # GiB of GPU memory the load check requires for size_bytes; 0: another card than PyTorch's, not checked.
    estimated_resident_gb: Optional[float] = None
    # The smallest variant a GPU runs: a row fits a card when that variant does.
    smallest_size_bytes: Optional[int] = None
    smallest_estimated_resident_gb: Optional[float] = None
    sings: Optional[bool] = None
    downloaded: bool = False
    downloaded_tools: List[str] = Field(default_factory = list)
    unsupported_reason: Optional[str] = None
    downloads: Optional[int] = None
    likes: Optional[int] = None
    last_modified: Optional[str] = None
    gated: bool = False


class AudioCatalogResponse(BaseModel):
    """The audio.cpp model catalog, with where its umbrella listing came from."""

    source: Literal["hub", "saved", "cache"]
    fetched_at: float
    runtime_specs: bool = False
    models: List[AudioCatalogModel] = Field(default_factory = list)


class AudioSearchResponse(BaseModel):
    """Community audio.cpp models found on the Hub, beyond the catalog's."""

    models: List[AudioCatalogModel] = Field(default_factory = list)
    pending: int = 0
    complete: bool = True


class AudioGalleryListResponse(BaseModel):
    """A window of the audio gallery for infinite scroll, newest first."""

    audio: List[AudioGalleryItem] = Field(default_factory = list)
    has_more: bool = False
    next_before_mtime: Optional[float] = None
    next_before_id: Optional[str] = None


class VideoJobCreateRequest(BaseModel):
    prompt: str = Field(..., min_length = 1)
    model: Optional[str] = None
    seconds: Optional[str] = Field(
        None, description = "Clip duration in seconds, snapped to the loaded family's frame lattice."
    )
    size: Optional[str] = Field(
        None,
        description = "'<width>x<height>', a resolution preset of the loaded family (before a load: video_limits of "
        "GET /api/inference/media/catalog). Left out, a clip with a start or end picture takes a canvas near the "
        "picture's shape.",
    )
    # Unsloth Studio extensions; a plain OpenAI request leaves them all out.
    seed: MediaSeed = Field(
        None,
        description = "Seed for a repeatable take. Omitted or -1: Unsloth Studio draws one and returns "
        "it on the job.",
    )
    negative_prompt: Optional[str] = Field(
        None,
        description = "What the video should avoid, on models that take a negative prompt. Omitted: the text the "
        "model's makers recommend, if there is one. An empty string: none.",
    )
    steps: Optional[int] = Field(
        None, ge = 1, le = 100, description = "Number of denoising steps (default per model)."
    )
    guidance: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 20.0,
        description = "Classifier-free guidance scale (default per model).",
    )
    num_frames: Optional[int] = Field(
        None,
        ge = 1,
        le = MAX_VIDEO_NUM_FRAMES,
        description = "Frame count on the model's frame lattice; send seconds or num_frames, "
        "not both.",
    )
    fps: Optional[int] = Field(
        None, ge = 1, le = 120, description = "Playback frame rate (default per model)."
    )
    input_reference_is_first_frame: Optional[bool] = Field(
        None,
        description = "The clip must start on input_reference. MiniMax-H3 loaded for references is then "
        "refused; left out, that load takes the picture as a subject.",
    )
    last_frame: Optional[str] = Field(
        None,
        # A 32 MB image, the input_reference limit, as a base64 data URL.
        max_length = VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES,
        description = "Image the clip ends on (MiniMax-H3 only, status supports_last_frame): a "
        'file upload, a base64 data URL or {"image_url": ...}.',
    )
    reference_images: Optional[list[str]] = Field(
        None,
        max_length = 9,
        description = "Subject, style or scene references, at most 9, in the shapes "
        "input_reference takes. The prompt calls them <Picture 1>, <Picture 2>, ... in order. "
        "One request body carries about 32 MB of images and audio in all.",
    )
    reference_audios: Optional[list[Union[str, AudioSourceRef]]] = Field(
        None,
        max_length = 3,
        description = "Voice or score references, at most 3 of up to 24 MB each: a file upload, a "
        'base64 data URL or an Unsloth Studio audio id {"input_id" | "clip_id" | "voice_id": ...}. '
        "The prompt calls them <Audio 1>, <Audio 2>, ... in order. They need a reference image "
        "to go with. Inline audio counts toward the request body's 32 MB, so send larger or "
        "several clips as ids (POST /v1/audio/inputs stores one).",
    )

    @field_validator("model", "seconds", "size", mode = "before")
    @classmethod
    def _blank_means_default(cls, value, info):
        if value is None:
            return None
        text = str(value).strip()
        # "auto" is OpenAI's omitted duration, so it must not count against num_frames.
        if info.field_name == "seconds" and text.lower() == "auto":
            return None
        return text or None

    @field_validator(
        "seed",
        "steps",
        "guidance",
        "num_frames",
        "fps",
        "last_frame",
        mode = "before",
    )
    @classmethod
    def _blank_means_omitted(cls, value):
        # A multipart form sends an empty field as "".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("reference_images", "reference_audios")
    @classmethod
    def _bounded_references(cls, value, info):
        # Bound each item, so a list cannot buffer what a single field may not.
        image = info.field_name == "reference_images"
        cap = VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES if image else _VIDEO_REFERENCE_AUDIO_MAX_CHARS
        for item in value or []:
            if isinstance(item, str) and len(item) > cap:
                raise ValueError(
                    "each reference image must be at most 32 MB"
                    if image
                    else "each reference audio must be at most 24 MB"
                )
        return value

    @model_validator(mode = "after")
    def _one_length_and_one_conditioning(self) -> "VideoJobCreateRequest":
        if self.seconds is not None and self.num_frames is not None:
            raise ValueError("Send seconds or num_frames, not both.")
        if self.last_frame and (self.reference_images or self.reference_audios):
            raise ValueError(
                "keyframes and references cannot be combined: MiniMax-H3 runs them against "
                "different denoiser partitions"
            )
        return self


class VideoJobError(BaseModel):
    code: str
    message: str


class VideoJob(BaseModel):
    id: str
    object: Literal["video"] = "video"
    model: str
    status: Literal["queued", "in_progress", "completed", "failed"]
    progress: int = Field(0, ge = 0, le = 100)
    created_at: int
    completed_at: Optional[int] = None
    expires_at: Optional[int] = None
    prompt: Optional[str] = None
    size: str
    seconds: str
    # Unsloth Studio extension: the seed this take used; null on jobs from before seeds were kept.
    seed: Optional[int] = None
    error: Optional[VideoJobError] = None
    remixed_from_video_id: Optional[str] = None
    # Unsloth Studio extension, while queued: 1-based queue place (1 is next) and estimated seconds until start.
    queue_position: Optional[int] = None
    eta_seconds: Optional[float] = None


class VideoJobListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: List[VideoJob] = Field(default_factory = list)
    first_id: Optional[str] = None
    last_id: Optional[str] = None
    has_more: bool = False


class VideoJobDeleteResponse(BaseModel):
    id: str
    object: Literal["video.deleted"] = "video.deleted"
    deleted: bool = True


class VideoLoadRequest(BaseModel):
    """Request to load a local text-to-video checkpoint."""

    download_dir: Optional[str] = Field(
        None,
        max_length = 4096,
        description = "Folder the files are in when that is not the Models folder. A download plan takes the folder "
        "downloads go to here and answers with the one to use; a load takes that answer. Empty: the Models folder. "
        "Omitted: only the Models folder is read, as for a folder Unsloth does not know. Owner only.",
    )
    same_folder: bool = Field(
        False,
        description = "Load only, without download_dir: read the folder this model was last loaded from.",
    )

    local_files_only: bool = Field(
        False,
        description = "Load only local or cached model files. Stop if a required file is missing "
        "instead of downloading it. Applies to this video load only. Without it, a load with missing files unloads "
        "the chat model first and downloads then. To keep that model until the files are here, send true: missing "
        "files are a 409 before anything is unloaded, and POST /api/inference/video/download-plan names them.",
    )

    load_token: Optional[str] = Field(
        None,
        max_length = 128,
        description = "Opaque id the client picks for this load; POST /video/unload with "
        "expected_load_id set to it unloads this load only, and cancels it if it has not started yet.",
    )
    model_path: str = Field(..., description = "Video repo id or local path")
    display_repo_id: Optional[str] = Field(None, description = "Logical Hub id of a local snapshot")
    _blank_display_id = field_validator("display_repo_id")(lambda v: (v or "").strip() or None)
    pinned_path: Optional[str] = Field(
        None,
        description = "Download plans only: the cached snapshot that the load will name in place of model_path, so "
        "that no hosted file is planned which such a load does not read.",
    )
    _resolve_the_pinned_handle = field_validator("pinned_path")(resolve_inventory_handle)
    # The same inventory handle the picker was shown; see `resolve_inventory_handle`.
    _resolve_the_handle = field_validator("model_path")(resolve_inventory_handle)
    gguf_filename: Optional[str] = Field(
        None,
        description = "The chosen single-file checkpoint (GGUF or safetensors) inside "
        "model_path. Required for the gguf / single_file kinds; omit for a full pipeline.",
    )
    model_kind: Optional[Literal["gguf", "single_file", "pipeline"]] = Field(
        None,
        description = "How to load the model (null = auto-detect from gguf_filename): gguf "
        "(single-file GGUF transformer, dequantised on-device), single_file (single-file "
        "safetensors transformer, e.g. fp8), or pipeline (a full diffusers repo via "
        "from_pretrained). A single_file .safetensors loads from any repo; pipeline loads are "
        "restricted to unsloth/* repos, the official family base repos, or a local path.",
    )
    base_repo: Optional[str] = Field(
        None,
        description = "Companion diffusers repo for VAE/text-encoders (default: family base)",
    )
    # As on the diffusion request above: referenced out, so resolved back in.
    _resolve_the_base_handle = field_validator("base_repo")(resolve_inventory_handle)
    _fp8_repo_as_its_model = model_validator(mode = "after")(fp8_repo_as_its_model)
    family_override: Optional[str] = Field(
        None, description = "Force a family when it can't be inferred from the repo id"
    )
    hf_token: Optional[str] = Field(None, description = "HuggingFace token for gated repos")
    memory_mode: Optional[Literal["auto", "fast", "balanced", "low_vram"]] = Field(
        None,
        description = "Memory policy: auto (measured), fast (resident), balanced "
        "(stream the transformer, near-resident speed, moderate VRAM cut), low_vram "
        "(stream the transformer and text encoders block by block, tiled VAE decode; lowest "
        "VRAM, slowest).",
    )
    allow_oversized_load: bool = Field(
        False,
        description = "Attempt the load even when the unified-memory check (Apple Silicon, integrated "
        "GPUs) estimates its weights will not fit. The check stays on by default; an oversized load "
        "can exhaust memory, swap heavily, stop the server or make the computer unresponsive. Same "
        "effect as the server's UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD=1, for this load only.",
    )
    loras: Optional[list[LoraSpec]] = Field(
        None,
        max_length = 8,
        description = "LoRA adapters to BAKE into the denoiser at load time, by discovery id (the same "
        "catalog the Images load reads, family-gated by the adapter's sidecar). Each is merged into the "
        "dense bfloat16 DiT before any quantisation, compile or offload, so changing the set or a weight "
        "needs a reload (on MiniMax-H3 a load that only changes weights is applied to the loaded model). "
        "Needs a full diffusers pipeline load (no gguf_filename); skips any hosted "
        "pre-quantized denoiser (the dense load peak is paid) and, on MiniMax-H3, pins the released "
        "bfloat16 denoiser. null / empty / all weights 0 = a plain load.",
    )
    speed_mode: Optional[Literal["off", "eager", "default", "max"]] = Field(
        None,
        description = "Speed optims. Unset: default for every video load, dense or GGUF (regional "
        "torch.compile where eligible; output is close to, not bit-identical with, off). "
        "off (bit-identical output; a quantized transformer still compiles), "
        "eager (channels_last + cudnn + attention + fused norm patches, NO torch.compile), "
        "default (also regional torch.compile where eligible), "
        "max (also TF32 + fused QKV).",
    )
    attention_backend: Optional[
        Literal[
            "auto",
            "native",
            "sdpa",
            "cudnn",
            "flash",
            "flash2",
            "flash3",
            "flash4",
            "sage",
            "xformers",
            "aiter",
            "unsloth_int8",
            "flash_sdpa",
        ]
    ] = Field(
        None,
        description = "Attention kernel via the diffusers dispatcher. auto picks the best "
        "exact backend for the device (cuDNN fused attention on NVIDIA when a speed profile "
        "is active; native SDPA elsewhere and when speed=off). native (alias sdpa) forces "
        "default SDPA; cudnn/flash/flash3/flash4 are exact (kernel/arch-gated); sage is INT8 "
        "attention; unsloth_int8 is Studio's own INT8 attention kernel on the families with strided "
        "attention processors; xformers/aiter are memory-efficient (NVIDIA) / AMD ROCm (aiter needs diffusers' "
        "local AITER backend, gone in 0.41+; without it ROCm runs the auto pick); flash_sdpa pins torch "
        "SDPA's flash kernel. diffusers dispatcher names (_native_flash, _native_cudnn, _flash_3_hub, "
        "flash_4_hub, sage_hub) are accepted as the matching alias. An unavailable kernel falls back to the "
        "auto pick (native SDPA when speed=off).",
    )
    int8_attention: Optional[Literal["auto", "on", "off"]] = Field(
        None,
        description = "Studio's own INT8 attention kernel for this load. auto (the default, also when unset) "
        "engages it where it is measured accurate and faster for this model and GPU (it passes the per-card "
        "accuracy check against fp32 attention and wins a timed race against the selected attention); the "
        "UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL environment switch still applies. on engages it wherever it "
        "passes the accuracy check, over the env switch (attention_backend=unsloth_int8 is the same). off never "
        "engages it on this load, over the env switch; it does not change an explicit attention_backend such as "
        "sage. The status record reports what engaged under resolved.int8_attention.",
    )
    transformer_cache: Optional[Literal["off", "fbcache", "static"]] = Field(
        None,
        description = "Step caching. fbcache = First-Block-Cache: reuse the transformer tail "
        "across denoise steps when the first block's residual barely changes. Unset = auto: "
        "engages only on speed_mode=max with a 20+ step schedule, otherwise uncached. An "
        "explicit fbcache engages on every speed tier; incompatible models run uncached. "
        "static = skip denoiser calls on a fixed schedule (first 20% and last 10% of the steps "
        "always run, every other middle step is extrapolated from the last two computed "
        "outputs; 12+ steps only), which keeps compile fullgraph and the CUDA graph. "
        "Single-denoiser video-only families: a two-expert MoE (Wan2.2 A14B), a joint "
        "audio + video denoiser (LTX-2) and the MiniMax-H3 modular workflow run uncached. "
        "Never picked automatically.",
    )
    transformer_cache_threshold: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 1.0,
        description = "FBCache residual threshold (higher = skips more steps = faster, lower "
        "quality). null auto-picks the family default. Ignored by static.",
    )
    transformer_quant: Optional[Literal["auto", "none", "off", "int8", "fp8", "nvfp4", "mxfp8"]] = (
        Field(
            None,
            description = "Precision of the DiT(s) on a full-pipeline load. UNSET or auto (the default) "
            "picks it for this machine: bf16 or int8 by family and card, int8 being read from the hosted "
            "checkpoint where the family has one and quantised at load otherwise; under Speed off it "
            "keeps bf16. none/off keeps the DiT(s) at bf16; an explicit scheme forces it. For a "
            "dual-expert MoE family (Wan2.2-A14B) BOTH experts take the same scheme. Ignored on "
            "gguf/single_file loads (they carry their own precision). Mirrors the image backend's "
            "transformer_quant field.",
        )
    )
    text_encoder_quant: Optional[
        Literal["auto", "none", "off", "fp8", "fp8_dynamic", "int8", "nvfp4"]
    ] = Field(
        None,
        description = "Quantise the dense companion text encoder (Gemma3 / UMT5 / Qwen2.5-VL), "
        "which loads bf16 from the base repo regardless of how the DiT was sourced and is often "
        "the largest resident component. fp8 = diffusers layerwise casting (memory only, cc >= "
        "8.9); fp8_dynamic = torchao per-row fp8 COMPUTE on the tensor cores (cc >= 8.9); int8 = "
        "torchao int8 COMPUTE with per-family keep-bf16 selection (cc >= 8.0; falls back to fp8 "
        "for a family without a measured schedule); nvfp4 = torchao 4-bit weight-only, "
        "dequantised to bf16 per forward (cc >= 8.0). null/auto leaves the choice to the backend, "
        "which takes the hosted pre-quantized encoder matching ComfyUI's template for the family: "
        "fp8 for Wan, LTX-2 / LTX-2.3 and HunyuanVideo-1.5, int8 ConvRot for LTX-2.5, and the "
        "hosted quantized conditioner on MiniMax-H3; a host that cannot run it keeps the dense "
        "encoder. none/off always keeps the released bf16 encoder. Mirrors the image backend's "
        "field.",
    )

    h3_task: Optional[Literal["fl2va", "ref2va"]] = Field(
        None,
        description = "Which MiniMax-H3 denoiser partition to bring up: fl2va (text-to-video "
        "and first/last-frame video, the default) or ref2va (omni-reference video). They are "
        "separate ~62 GB partitions, so a load serves one of them. Ignored for a GGUF pick, "
        "whose filename already names the partition; rejected if it contradicts that filename.",
    )
    gpu_ids: Optional[List[int]] = Field(
        None,
        description = "CUDA / ROCm physical indices this load may use, or null for automatic. "
        "With several cards the one with the most free VRAM is primary and the others may take "
        "the text encoders, part of a denoiser too big for one card, or a denoiser copy for the "
        "guidance pass or a token split; null may do the same on the other visible cards. "
        "Component placement and the guidance split match one card bit for bit; a batch or token "
        "split may differ in the last bits (UNSLOTH_DIFFUSION_BATCH_SPLIT=0, "
        "UNSLOTH_DIFFUSION_SEQUENCE_PARALLEL=0 keep those on one card). Refused with a 400 when "
        "an index does not exist here; ignored on XPU / MPS / CPU, which have no applicator for a "
        "physical index. Mirrors the image backend's field.",
    )

    @field_validator("loras")
    @classmethod
    def _unique_video_lora_ids(
        cls, value: Optional[list["LoraSpec"]]
    ) -> Optional[list["LoraSpec"]]:
        # Repeated ids would bake the same adapter twice, past the weight bound.
        if value:
            seen: set[str] = set()
            for spec in value:
                if spec.id in seen:
                    raise ValueError(
                        f"duplicate LoRA id '{spec.id}'; list each adapter at most once"
                    )
                seen.add(spec.id)
        return value

    @field_validator("int8_attention", mode = "before")
    @classmethod
    def _normalize_int8_attention(cls, value):
        # Folded like attention_backend: the Literal above is validated after this; "" reads as unset.
        if isinstance(value, str):
            value = value.strip().lower()
            return value or None
        return value

    @field_validator("attention_backend", mode = "before")
    @classmethod
    def _normalize_attention_backend(cls, value):
        # The dispatcher accepts case/whitespace variants, but the Literal above is validated before any normaliser runs, so fold it here.
        from core.inference.diffusion_attention import canonical_attention_request
        return canonical_attention_request(value)


class VideoReferenceVideo(BaseModel):
    """One reference video, with the soundtrack MiniMax-H3 conditions on alongside it."""

    video: str = Field(
        ...,
        max_length = 96 * 1024 * 1024,
        description = "Base64/data-URL video file, 2 to 15 seconds. Resampled onto the model's "
        "24 fps and onto the canvas its own aspect ratio resolves to.",
    )
    audio: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL soundtrack for THIS video. Omitted takes the track "
        "embedded in the file, if it has one; sent explicitly it replaces it.",
    )
    trim_start_seconds: Optional[float] = Field(
        None, ge = 0.0, description = "Inclusive start of an explicit video trim, in seconds."
    )
    trim_end_seconds: Optional[float] = Field(
        None, gt = 0.0, description = "Exclusive end of an explicit video trim, in seconds."
    )

    @model_validator(mode = "after")
    def _trim_is_a_complete_h3_interval(self) -> "VideoReferenceVideo":
        from core.inference.video_minimax_h3 import validate_h3_reference_trim
        validate_h3_reference_trim(self.trim_start_seconds, self.trim_end_seconds)
        return self


class VideoGenerateRequest(BaseModel):
    """Request to generate one clip from the loaded video model."""

    prompt: str = Field(..., min_length = 1, description = "Text prompt")
    negative_prompt: Optional[str] = Field(
        None,
        description = "What to avoid (if the model supports it). Omitted: the model's own text "
        "(defaults.negative_prompt of GET /video/status), if it has one. An empty string: none.",
    )
    generator: Optional[str] = Field(
        None,
        max_length = 512,
        description = "A saved connection's video model from GET /video/connected-models, as "
        "external::<provider_id>::<model id>. The clip is then made there: no local model is "
        "loaded, waited for or unloaded. Omit for the loaded model.",
    )
    request_id: Optional[str] = Field(
        None,
        min_length = 8,
        max_length = 64,
        description = "Made by the caller, one per clip. Sending the same request again with it, after a lost "
        "answer, returns the clip it already started instead of starting (and paying for) another.",
    )
    connection_options: Optional[Dict[str, str]] = Field(
        None,
        description = "Settings of the connection's own model, as offered by "
        "GET /video/connected-models (for example {'resolution': '1080p'}). Only read with generator.",
    )
    duration_s: Optional[float] = Field(
        None,
        gt = 0,
        le = 600,
        description = "Clip length in seconds, one of the model's durations. Only read with generator.",
    )
    aspect_ratio: Optional[str] = Field(
        None,
        max_length = 16,
        description = "Clip shape, one of the model's ratios (for example 16:9). Only read with generator.",
    )
    model: Optional[str] = Field(
        None,
        description = "Video model to generate on. Only read when media auto-switch is on, "
        "where a downloaded model that is not the resident one is loaded first; omit to use "
        "whatever is loaded. The Video page never sends it.",
    )
    live_preview: Optional[bool] = Field(
        None,
        description = "Stream a small live preview of the first frame while the clip denoises "
        "(generate-progress 'preview'). Null = the server default (on unless UNSLOTH_DIFFUSION_PREVIEW=0).",
    )
    draft_decode: Optional[bool] = Field(
        None,
        description = "Wan families only: decode the finished latent with the tiny Wan VAE instead of the full one "
        "(much faster and lighter, visibly softer; for drafts on CPU, Apple Silicon or small GPUs). Falls back to the "
        "full decode when the tiny decoder is unavailable. Null = the server default (off unless "
        "UNSLOTH_VIDEO_DRAFT_DECODE=1).",
    )
    # Coarse family-agnostic bounds; the route enforces the loaded family's own rules.
    width: Optional[int] = Field(
        None,
        ge = 32,
        le = 2048,
        description = "Frame width in pixels (a multiple of the loaded family's resolution_multiple near its presets; "
        "status defaults list both). Before a load they are in video_limits of GET /api/inference/media/catalog and "
        "POST /api/inference/video/download-plan.",
    )
    height: Optional[int] = Field(
        None,
        ge = 32,
        le = 2048,
        description = "Frame height in pixels (see width)",
    )
    num_frames: Optional[int] = Field(
        None,
        ge = 1,
        le = MAX_VIDEO_NUM_FRAMES,
        description = "Number of frames; must lie on the family's temporal lattice (k * frame_step + frame_offset; "
        "for the values see width)",
    )
    fps: Optional[int] = Field(
        None, ge = 1, le = 120, description = "Playback frame rate (default per family)"
    )
    steps: Optional[int] = Field(
        None, ge = 1, le = 100, description = "Number of denoising steps (default per model)"
    )
    guidance: Optional[float] = Field(
        None, ge = 0.0, le = 20.0, description = "Classifier-free guidance scale (default per model)"
    )
    guidance_2: Optional[float] = Field(
        None,
        ge = 0.0,
        le = 20.0,
        description = "Low-noise-stage guidance scale for a dual-expert MoE family (Wan2.2-A14B): "
        "the guidance the second transformer uses on the low-noise denoise steps. null lets the "
        "pipeline default it to the main guidance. Ignored by single-DiT families (their pipeline "
        "signature has no second guidance kwarg).",
    )
    seed: MediaSeed = Field(None, description = "Seed for reproducibility (random if omitted or -1)")
    # Bounded so one request cannot buffer a multi-GB payload; ~32 MiB fits a 4096px source.
    first_frame: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL image the clip starts from (image-to-video). With width "
        "and height omitted it picks the canvas: MiniMax-H3 takes the picture's shape on a 768 px short "
        "edge and at most 768x1344 pixels; Wan2.2-TI2V-5B and LTX-2 take the resolution preset nearest its aspect and "
        "centre-crop it on. Omit for text-to-video. Rejected by a family that takes no first "
        "frame (status supports_first_frame).",
    )
    last_frame: Optional[str] = Field(
        None,
        max_length = 32 * 1024 * 1024,
        description = "Base64/data-URL image the clip ends on (MiniMax-H3 only, status "
        "supports_last_frame). Valid on its own (generate up TO a frame) or with first_frame "
        "(first-and-last-frame video), in which case it follows the first and is centre "
        "cover-cropped onto the canvas.",
    )

    continuation_video: Optional[str] = Field(
        None,
        max_length = 96 * 1024 * 1024,
        description = "Base64/data-URL video to continue (Cosmos3-Nano only, status "
        "supports_video_continuation): the clip keeps 5 frames from one end of it and generates "
        "what follows. At most 15 seconds; frames are resampled onto fps and centre-cropped to "
        "the canvas aspect. With width and height omitted the canvas is the preset nearest the "
        "clip's aspect. Cannot be combined with keyframes or references.",
    )
    continuation_keep: Optional[Literal["last", "first"]] = Field(
        None,
        description = "Which end of continuation_video to keep: last (default) continues the "
        "clip from its final frames; first keeps its opening frames and generates on from there.",
    )

    continued_from: Optional[str] = Field(
        None,
        pattern = r"^[A-Za-z0-9_-]{1,128}$",
        description = "Id of the saved clip whose last frame is first_frame. Only kept with the new "
        "clip, so that both can be joined later.",
    )

    # Separate lists preserve the model's image, video, then audio packing order.
    reference_images: Optional[list[str]] = Field(
        None,
        max_length = 9,
        description = "Subject / style / scene reference images (base64/data-URL), at most 9. "
        "The prompt refers to them as <Picture 1>, <Picture 2>, ... in this order.",
    )
    reference_videos: Optional[list[VideoReferenceVideo]] = Field(
        None,
        max_length = 3,
        description = "Motion / camera reference videos, at most 3. The prompt refers to them "
        "as <Video 1>, <Video 2>, ... in this order.",
    )
    reference_audios: Optional[list[str]] = Field(
        None,
        max_length = 3,
        description = "Standalone reference audio (base64/data-URL), at most 3, for voice or "
        "score. The prompt refers to them as <Audio 1>, <Audio 2>, ... in this order. Audio "
        "cannot be the only kind of reference a request carries.",
    )
    flow_shift: Optional[float] = Field(
        None,
        gt = 0.0,
        le = 100.0,
        description = "Sigma shift of the video schedule (MiniMax-H3 ships 12.0). Higher spends "
        "more of the schedule at high noise, which reads as more motion and less detail. null "
        "keeps the released value.",
    )
    audio_flow_shift: Optional[float] = Field(
        None,
        gt = 0.0,
        le = 100.0,
        description = "Sigma shift of the audio schedule (MiniMax-H3 ships 3.0). A custom "
        "value requires Diffusers or a stable-diffusion.cpp build with --audio-flow-shift. "
        "null keeps the released value.",
    )
    sampler: Optional[Literal["unipc", "euler"]] = Field(
        None,
        description = "Wan on the stable-diffusion.cpp engine: how the clip is sampled. null = UniPC, the sampler "
        "the makers ship, where the engine has it and the clip runs with guidance; else Euler. An engine without "
        "UniPC uses Euler, the other models and engines ignore this.",
    )
    reference_image_size: Optional[Literal["match", "max"]] = Field(
        None,
        description = "How reference images are sized: match (default) scales each down to the "
        "generation's pixel area; max uses the reference pipeline's 2048px short edge for "
        "stronger identity fidelity, several times slower. max needs the Diffusers engine -- "
        "stable-diffusion.cpp rescales every reference to the generation area regardless.",
    )

    @field_validator("reference_images", "reference_audios")
    @classmethod
    def _bounded_reference_media(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        # Bound each item like first_frame, so a list cannot buffer what one field may not.
        if value is not None:
            for item in value:
                if len(item) > 32 * 1024 * 1024:
                    raise ValueError("each reference must be at most 32 MiB (base64)")
        return value

    @model_validator(mode = "after")
    def _references_fit_the_models_budget(self) -> "VideoGenerateRequest":
        images = self.reference_images or []
        videos = self.reference_videos or []
        audios = self.reference_audios or []
        total = len(images) + len(videos) + len(audios)
        if total > 12:
            raise ValueError(f"MiniMax-H3 takes at most 12 references in total, got {total}")
        # Standalone audio must accompany an image or video reference.
        if audios and not images and not videos:
            raise ValueError(
                "reference audio needs at least one reference image or video to go with"
            )
        if self.continuation_video and (
            images or videos or audios or self.first_frame or self.last_frame
        ):
            raise ValueError(
                "A clip to continue cannot be combined with a start frame, end frame or references."
            )
        if self.continuation_keep is not None and not self.continuation_video:
            raise ValueError("continuation_keep needs a continuation_video.")
        if (images or videos or audios) and (self.first_frame or self.last_frame):
            raise ValueError(
                "keyframes and references cannot be combined: MiniMax-H3 runs them against "
                "different denoiser partitions"
            )
        return self

    @model_validator(mode = "after")
    def _keyframe_canvas_needs_both_axes(self) -> "VideoGenerateRequest":
        # Keyframe only: a half-specified canvas would silently drop the sent axis for the default canvas; other families resolve the missing axis from a preset.
        if not (self.first_frame or self.last_frame):
            return self
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be sent together, or both omitted")
        return self


class GalleryVideo(BaseModel):
    """A persisted clip's full generation recipe (the JSON sidecar of the MP4)."""

    id: str = Field(..., description = "Stable id (the on-disk filename stem)")
    url: str = Field(..., description = "Relative URL to fetch the MP4 bytes")
    prompt: str = Field(..., description = "Prompt used")
    negative_prompt: Optional[str] = Field(None, description = "Negative prompt, if any")
    width: int = Field(..., description = "Frame width")
    height: int = Field(..., description = "Frame height")
    num_frames: int = Field(..., description = "Number of frames")
    fps: int = Field(..., description = "Playback frame rate")
    duration_s: float = Field(..., description = "Clip duration in seconds")
    steps: Optional[int] = Field(
        None, description = "Denoising steps; null when a connection's model does not say"
    )
    guidance: Optional[float] = Field(None, description = "Guidance scale; null as for steps")
    guidance_2: Optional[float] = Field(
        None, description = "Second-expert guidance scale (dual-expert families), if sent"
    )
    flow_shift: Optional[float] = Field(
        None, description = "Video-schedule sigma shift used, for families that expose it"
    )
    applied_flow_shift: Optional[float] = Field(
        None,
        description = "Static sigma shift the video scheduler ran with (family default included); null when "
        "explicit sigmas or a dynamic / resolution-dependent schedule decide the grid",
    )
    audio_flow_shift: Optional[float] = Field(
        None, description = "Audio-schedule sigma shift used, for families that expose it"
    )
    sampler: Optional[str] = Field(
        None,
        description = "Sampler of a Wan clip made by the stable-diffusion.cpp engine: unipc | euler. "
        "Absent on clips saved before the choice existed (those used euler) and on clips made elsewhere.",
    )
    seed: Optional[int] = Field(
        None, description = "Seed used; null when a connection's model takes none"
    )
    has_audio: bool = Field(False, description = "Whether the MP4 carries an audio track")
    conditioning: Optional[str] = Field(
        None,
        description = "How the clip was conditioned, in MiniMax-H3's own task names: t2va "
        "(prompt only), i2va (first frame), l2va (last frame) or fl2va (both). Absent on "
        "clips saved before keyframes existed.",
    )
    model: Optional[str] = Field(
        None, description = "Model repo id that produced it, or a connection's model name"
    )
    provider: Optional[str] = Field(
        None, description = "Name of the connection that made it; null for a local clip"
    )
    generator: Optional[str] = Field(
        None, description = "The request's generator, for a clip a connection made"
    )
    connection_options: Optional[Dict[str, str]] = Field(
        None, description = "The connection model's own settings used, for example its resolution"
    )
    aspect_ratio: Optional[str] = Field(
        None, description = "Shape asked of a connection's model, for example 16:9"
    )
    # All optional so old sidecars still list; the repo id alone omits the checkpoint and precision.
    model_kind: Optional[str] = Field(
        None,
        description = "How the model was loaded: gguf, single_file or pipeline; connection for a cloud clip",
    )
    gguf_filename: Optional[str] = Field(
        None,
        description = "The single-file checkpoint the load committed, for a gguf/single_file load",
    )
    transformer_quant: Optional[str] = Field(
        None,
        description = "Dense DiT quantisation actually engaged (int8/fp8/nvfp4/mxfp8), or null "
        "when the DiT(s) ran at their loaded bf16 precision",
    )
    text_encoder_quant: Optional[str] = Field(
        None,
        description = "Text-encoder quantisation actually engaged (fp8/fp8_dynamic/int8/nvfp4), "
        "or null when the dense bf16 encoder ran",
    )
    memory_mode: Optional[str] = Field(
        None, description = "Memory mode the load ran under: auto | fast | balanced | low_vram"
    )
    offload_policy: Optional[str] = Field(
        None, description = "Offload policy actually engaged: none | group | model | sequential"
    )
    baked_loras: list[str] = Field(
        default_factory = list,
        description = "Adapters baked into the denoiser at load time (VideoLoadRequest.loras); empty when "
        "the load baked none or the clip predates the field",
    )
    continued_from: Optional[str] = Field(
        None, description = "Id of the clip whose last frame this one starts with"
    )
    joined_from: Optional[list[str]] = Field(
        None, description = "Ids of the clips this one was joined from, in order"
    )
    created_at: str = Field(..., description = "Creation time (ISO 8601 timestamp)")
    # Library state, not recipe: stored beside the clip, so older sidecars simply read as unset.
    archived: bool = Field(False, description = "Moved to the archived shelf, hidden from the strip")
    order_at: Optional[float] = Field(
        None,
        description = "Sort key (epoch-second scale): the manual key once dragged, else the file mtime",
    )


class VideoGenerateResponse(BaseModel):
    """Acknowledgement that a generation was accepted and started.

    Generation runs as a background job (a clip takes minutes, and secure mode's
    tunnel caps the origin response window near 100 seconds, so the POST cannot
    span it). The saved gallery record arrives via GET /video/generate-progress
    when its phase reaches "completed"."""

    status: Literal["started", "queued"] = Field(
        "started",
        description = "started: the generation job runs now; queued: it waits its turn behind "
        "other videos and starts on its own (GET /video/queue)",
    )
    video: Optional[GalleryVideo] = Field(
        None,
        description = "Always null (kept for response-shape compatibility); the saved "
        "record is delivered by generate-progress on completion",
    )
    video_id: Optional[str] = Field(None, description = "This clip's id, also its gallery id")
    queue_position: Optional[int] = Field(
        None, description = "When queued: 1-based place in the queue (1 starts next)"
    )
    eta_seconds: Optional[float] = Field(
        None, description = "When queued: estimated seconds until it starts, null when unknown"
    )


class VideoQueueJob(BaseModel):
    """One of the caller's videos waiting in the queue, or a queued Video page clip that ended
    before it started."""

    video_id: str
    status: Literal["queued", "starting", "failed", "cancelled"]
    queue_position: Optional[int] = None
    eta_seconds: Optional[float] = None
    prompt: Optional[str] = None
    created_at: int
    source: Literal["page", "api", "chat"] = "page"
    error: Optional[str] = None
    provider: Optional[str] = Field(
        None, description = "The connection it waits for; null for a clip on this computer"
    )


class HostedVideoRunning(BaseModel):
    video_id: str
    prompt: str
    created_at: int
    provider: str
    generator: str
    stopped_late: bool = Field(
        False,
        description = "Stopped when the provider could no longer stop it: it is still charged, so it is saved when it comes",
    )


class VideoQueueResponse(BaseModel):
    jobs: list[VideoQueueJob] = Field(default_factory = list)
    running: list[HostedVideoRunning] = Field(
        default_factory = list,
        description = "The caller's clips being made by a connection, which can run beside a local render",
    )
    failed_unseen: list[HostedVideoRunning] = Field(
        default_factory = list,
        description = "The caller's connection clips that failed and whose outcome nobody has read yet",
    )


class VideoGalleryListResponse(BaseModel):
    """A newest-first page of persisted videos, for infinite scroll."""

    videos: list[GalleryVideo] = Field(default_factory = list)
    has_more: bool = Field(False, description = "Whether older videos remain past this page")


class VideoGenerateProgressResponse(BaseModel):
    """Live progress for an in-flight video generation, plus the terminal outcome
    of the background job POST /video/generate started."""

    active: bool = Field(False, description = "Whether a generation is running")
    phase: Optional[str] = Field(
        None,
        description = "Current phase: queued | encode | denoise | decode | export | completed | failed | null. "
        "For a connection's clip: queued | submitting | rendering | downloading | saving | completed | failed",
    )
    step: int = Field(0, description = "Denoising steps completed so far")
    total: int = Field(0, description = "Total denoising steps for this run")
    # Image-endpoint-compatible aliases so one poller works against both APIs.
    total_steps: int = Field(0, description = "Total denoising steps (alias of total)")
    fraction: float = Field(0.0, description = "step / total, clamped to [0,1]")
    eta_seconds: Optional[float] = Field(None, description = "Estimated seconds remaining")
    phase_seconds: Optional[float] = Field(
        None, description = "How long the engine has been decoding, in seconds"
    )
    eta_without_decode: bool = Field(
        False, description = "eta_seconds leaves out a decode whose time is not known yet"
    )
    phase_fraction: Optional[float] = Field(
        None, description = "The part of the decode that is done, when the engine reports it"
    )
    preview: Optional[str] = Field(
        None,
        description = "Live latent preview of the first frame being denoised, as a JPEG data URL",
    )
    preview_seq: int = Field(0, description = "Moves each time a new preview is published")
    video: Optional[GalleryVideo] = Field(
        None, description = "Saved gallery record when phase is 'completed'"
    )
    error: Optional[str] = Field(
        None, description = "Client-safe failure detail when phase is 'failed'"
    )
    video_id: Optional[str] = Field(None, description = "The id of the clip this progress is for")
    provider: Optional[str] = Field(
        None,
        description = "The connection making this clip; step and total are then its own percentage, "
        "or 0 when it reports none",
    )
    can_cancel: Optional[bool] = Field(
        None,
        description = "False when the connection's provider goes on making, and charging for, a clip it has taken",
    )
    can_fetch_again: bool = Field(
        False,
        description = "The connection's provider made this clip, but it could not be fetched: "
        "POST /video/generate/fetch-again asks for it again without a new order",
    )
    stopped_late: bool = Field(
        False,
        description = "Stopped when the connection's provider could no longer stop this clip: it is still saved when it comes",
    )


class ConnectedVideoModel(BaseModel):
    provider_id: str
    provider_name: str
    provider_type: str
    id: str = Field(..., description = "Model id; the generator is external::<provider_id>::<id>")
    label: str
    note: str
    durations: list[int] = Field(..., description = "Clip lengths offered, in seconds")
    default_duration: int
    ratios: list[str]
    default_ratio: str
    choices: list[ConnectedImageChoice] = Field(default_factory = list)
    supports_first_frame: bool = False
    supports_last_frame: bool = Field(
        False, description = "An end frame is taken together with a start frame"
    )
    supports_negative_prompt: bool = False
    supports_seed: bool = False
    has_audio: bool = False
    can_cancel: bool = Field(True, description = "The provider can stop a clip it has started")
    second_prices: Dict[str, float] = Field(
        default_factory = dict,
        description = "USD per second of clip by '<resolution>|<on or off for sound>', where the provider "
        "publishes it",
    )


class ConnectedVideoModelsResponse(BaseModel):
    models: list[ConnectedVideoModel] = Field(default_factory = list)


class VideoFileSettings(BaseModel):
    settings: Optional[Dict[str, Any]] = None
    source: Optional[Literal["unsloth", "comfyui"]] = None
    notes: List[str] = Field(default_factory = list)


class VideoLoadProgressResponse(BaseModel):
    """Download/finalize progress for an in-flight video load."""

    phase: Optional[
        Literal[
            "downloading",
            "waiting_for_previous_load",
            "finalizing",
            "saving_chat_context",
            "ready",
            "error",
        ]
    ] = Field(None, description = "Load phase; null when idle")
    downloaded_bytes: int = Field(0, description = "Bytes present in the HF cache so far")
    expected_bytes: Optional[int] = Field(
        None, description = "Estimated total bytes to download (null = unknown)"
    )
    error: Optional[str] = Field(None, description = "Failure message when phase is 'error'")
    error_code: Optional[str] = Field(
        None,
        description = "Stable code for error: 'unified-memory-load' when the unified-memory check refused "
        "the load (retry with allow_oversized_load to attempt it anyway); null otherwise.",
    )


class VideoLimits(BaseModel):
    """Sizes, lengths and frame rates a video model family takes."""

    num_frames: int = Field(..., description = "Default frame count")
    fps: int = Field(..., description = "Default playback frame rate")
    fps_range: Optional[list[int]] = Field(
        None,
        description = "Inclusive [min, max] frame rate a request may pick, or null (see fps_choices)",
    )
    fps_choices: list[int] = Field(
        default_factory = list,
        description = "Frame rates a request may pick; with neither this nor fps_range the rate is fixed",
    )
    min_num_frames: Optional[int] = Field(None, description = "Smallest frame count the family takes")
    max_num_frames: Optional[int] = Field(
        None, description = "Largest frame count the family takes, or null for no family cap"
    )
    frame_step: int = Field(..., description = "Temporal lattice stride")
    frame_offset: int = Field(
        1, description = "Temporal lattice offset: valid counts are k * frame_step + frame_offset"
    )
    duration_presets: list[float] = Field(
        default_factory = list, description = "Clip durations in seconds the UI offers"
    )
    resolution_multiple: int = Field(..., description = "Width/height must be divisible by this")
    resolution_presets: list[list[int]] = Field(
        default_factory = list, description = "(width, height) presets the UI offers, default first"
    )
    custom_size_min_pixels: Optional[int] = Field(
        None,
        description = "Smallest width * height accepted off the presets, or null when only the snap applies",
    )
    custom_size_max_pixels: Optional[int] = Field(
        None,
        description = "Largest width * height accepted off the presets (see custom_size_min_pixels)",
    )
    custom_size_max_aspect: Optional[float] = Field(
        None,
        description = "Widest long:short ratio accepted off the presets (see custom_size_min_pixels)",
    )


class VideoGenerationDefaults(VideoLimits):
    """Per-family generation defaults + shape constraints for the loaded video model."""

    steps: int = Field(..., description = "Default denoising steps")
    guidance: float = Field(..., description = "Default guidance scale")
    negative_prompt: Optional[str] = Field(
        None,
        description = "The negative prompt a guided request gets when it names none, or null for no text",
    )
    fixed_recipe: bool = Field(
        False,
        description = "Whether every clip runs at these steps and guidance, whatever a request asks",
    )
    from_lora: bool = Field(False, description = "Steps and guidance are those of an active LoRA")
    canvas_short_edge: Optional[int] = Field(
        None,
        description = "Short edge a source-derived canvas aims for, or null when the family "
        "has no keyframe canvas rule. With canvas_max_pixels and resolution_multiple this is "
        "the whole rule: short edge, then cap the area, then round both axes.",
    )
    canvas_max_pixels: Optional[int] = Field(
        None, description = "Area budget of a source-derived canvas, or null (see canvas_short_edge)"
    )
    canvas_from_presets: bool = Field(
        False,
        description = "True when a first frame without width/height takes the resolution preset "
        "nearest its aspect ratio (a declared image-to-video pipeline), instead of the "
        "canvas_short_edge rule",
    )
    keyframe_keeps_canvas: bool = Field(
        False,
        description = "True when a keyframe keeps the pixel count of the chosen size, so the page sends "
        "width and height with it (MiniMax-H3); false when a request without a size asks for the "
        "same canvas",
    )
    keyframe_match_source: bool = Field(
        True, description = "True when a picked keyframe selects Match source on the page"
    )
    default_resolution: Optional[list[int]] = Field(
        None,
        description = "(width, height) of the page's Default preset when it differs from resolution_presets[0] "
        "(MiniMax-H3: the reference templates' 864x480); a request without a size still takes "
        "resolution_presets[0]",
    )
    flow_shift: Optional[float] = Field(
        None,
        description = "Released video-schedule sigma shift, or null when the family does not "
        "expose the control",
    )
    audio_flow_shift: Optional[float] = Field(
        None, description = "Released audio-schedule sigma shift, or null (see flow_shift)"
    )
    supports_audio_flow_shift: bool = Field(
        False,
        description = "Whether the active engine can honour a custom audio_flow_shift",
    )


class VideoStatusResponse(BaseModel):
    """Current video backend state."""

    load_id: Optional[str] = Field(
        None,
        description = "The load_token of the load in flight or resident (one Studio made up for a "
        "load sent without one); POST unload with expected_load_id set to it unloads that load only.",
    )
    resident_load_id: Optional[str] = Field(
        None,
        description = "The load_token of the model resident in the slot, also while another load is "
        "in flight over it (equal to load_id when none is); a failed replacement leaves this model loaded.",
    )
    model_ref: Optional[str] = Field(
        None,
        description = "Names the loaded model; POST generate with expect_model set to it never runs on another.",
    )
    resident_mib: Optional[int] = Field(
        None,
        description = "Best-effort memory the resident model holds, in MiB; null when unknown.",
    )
    precision_options: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "Explicit transformer precision (int8, fp8, nvfp4, mxfp8) -> why a request for it would be "
        "refused for the loaded family on its card (the family deny list, a measured NVFP4 gate failure, or a recorded kernel-probe failure on "
        "the card), or null when nothing known rules it out. Null as a whole when nothing is loaded. The global NVFP4 switch is "
        "reported separately.",
    )
    text_encoder_options: Optional[Dict[str, Optional[str]]] = Field(
        None,
        description = "Explicit text encoder precision (fp8, fp8_dynamic, int8, nvfp4) -> why it is not offered for the "
        "loaded model (the model has no such encoder file and no way to make it, or the card cannot run it), or null when it "
        "can be asked for. Null as a whole when nothing is loaded.",
    )
    native_unused_settings: Optional[Dict[str, Dict[str, str]]] = Field(
        None,
        description = "Load setting -> value -> why it does nothing on the native engine (stable-diffusion.cpp). Null when the "
        "loaded model runs on PyTorch.",
    )
    precision_options_card: Optional[int] = Field(
        None,
        description = "The PHYSICAL GPU id (the index space of gpu_ids and the UI's GPU picker, not the torch "
        "ordinal under a CUDA_VISIBLE_DEVICES mask) precision_options was judged on (a kernel-probe verdict is per "
        "card), so a pick for another card does not inherit it; null when unknown or not on a GPU.",
    )
    multi_gpu: Optional[Dict[str, Any]] = Field(
        None,
        description = "Multi-GPU placement (component -> card, primary, secondary) and CFG-parallel state (armed, "
        "call counts, or why it declined); null when the load had one card to use. A multi-card load that kept "
        "everything on its primary card reports why it declined.",
    )
    graph_engagement: Optional[Dict[str, Any]] = Field(
        None,
        description = "Compile / CUDA-graph engagement counters: this load's graph captures, replays and ungraphed "
        "denoiser calls (whole-step, per block, per-card segments, and the per-block graphs a whole-step graph falls "
        "back to), and the process's dynamo frame and graph-break totals; null when nothing is loaded.",
    )
    loaded: bool = Field(False, description = "Whether a video model is loaded")
    evicted: List[str] = Field(
        default_factory = list,
        description = "Models this load unloaded to make room. Filled only on the load answer.",
    )
    evicted_slots: List[EvictedSlot] = Field(
        default_factory = list,
        description = "The same models as evicted, each with its kind and public model id.",
    )
    repo_id: Optional[str] = Field(None, description = "Loaded repo id or local path")
    display_repo_id: Optional[str] = Field(None, description = "Logical Hub id of a local snapshot")
    family: Optional[str] = Field(None, description = "Detected video family")
    supported_families: List[str] = Field(default_factory = list, description = "Loadable families")
    modular_families: List[str] = Field(default_factory = list, description = "Modular families")
    base_repo: Optional[str] = Field(None, description = "Companion diffusers base repo")
    device: Optional[str] = Field(None, description = "Device the pipeline is on")
    dtype: Optional[str] = Field(None, description = "Compute dtype")
    model_kind: Optional[str] = Field(
        None, description = "Resolved load kind: gguf | single_file | pipeline (gates GGUF-only UI)"
    )
    engine: Optional[str] = Field(None, description = "Active video engine: diffusers | sd_cpp")
    gguf_filename: Optional[str] = Field(None, description = "The loaded transformer file, or null")
    gguf_variant: Optional[str] = Field(
        None, description = "Selected GGUF quantisation variant (for example Q8_0)"
    )
    offload_policy: Optional[str] = Field(
        None, description = "Resolved offload policy: none | group | model | sequential"
    )
    vae_tiling: bool = Field(False, description = "Whether VAE tiling is enabled")
    memory_mode: Optional[str] = Field(None, description = "Requested memory mode")
    speed_mode: Optional[str] = Field(None, description = "Requested speed mode")
    speed_optims: list[str] = Field(
        default_factory = list, description = "Speed optimisations actually engaged"
    )
    attention_backend: Optional[str] = Field(
        None,
        description = "Attention backend engaged via the diffusers dispatcher (e.g. "
        "_native_cudnn), or null for the default SDPA",
    )
    sd_cpp_cudnn_attention: Optional[str] = Field(
        None,
        description = "MiniMax-H3 on stable-diffusion.cpp only: cuDNN fused attention state. ready (a "
        "CUDA 12 cuDNN is named to sd.cpp, no render yet) | engaged | fallback (sd.cpp kept its own "
        "kernels) | unavailable (no CUDA 12 cuDNN could be provided) | off (switched off) | null "
        "(not applicable: the build has no cuDNN attention, or the card, platform or engine is not "
        "eligible).",
    )
    sd_cpp_cudnn_reason: Optional[str] = Field(
        None, description = "Why sd_cpp_cudnn_attention is not engaged or ready, when known"
    )
    transformer_cache: Optional[str] = Field(
        None, description = "Step cache engaged: fbcache | static | null"
    )
    transformer_cache_stats: Optional[dict] = Field(
        None,
        description = "Static step skip only: the schedule (mode, head, tail, every, "
        "planned_skips) and the denoiser call counts (calls, computed, skipped) of the clip in "
        "flight, else of the last one. null for any other step cache.",
    )
    ltx25_fused_guidance: Optional[dict] = Field(
        None,
        description = "LTX-2.5 dev only: mode (auto | on | off from UNSLOTH_LTX25_FUSED_GUIDANCE), engaged (the "
        "last clip ran the uncond, cond, STG and modality rows in one DiT call per step), decision (that request's "
        "on / reason), quality (this card's G2c verdict) and stats (fused_calls, fused_rows, served_stg, "
        "served_modality, misses, fallbacks, oom_fallbacks). null for any other load.",
    )
    render_engagement: Optional[dict] = Field(
        None,
        description = "What the last clip actually ran: vae_decode = {untiled, tiled, wide, oom_fallback} "
        "decodes of the untiled-when-fits VAE wrapper (null when it is not installed), fbcache = "
        "{computed, skipped} First-Block-Cache decisions (null when it is not installed). null before the first clip.",
    )
    transformer_quant: Optional[str] = Field(
        None,
        description = "Dense transformer quant engaged on a pipeline load: int8 | fp8 | nvfp4 | "
        "mxfp8 | null (null = the DiT(s) run at their loaded bf16 precision). For a dual-expert "
        "MoE family both experts share the reported scheme.",
    )
    transformer_stored_precision: Optional[str] = Field(
        None,
        description = "Precision a pre-quantized checkpoint is published in (bnb-4bit, fp8, ...), "
        "or null for a dense or GGUF one. `dtype` is the compute dtype.",
    )
    text_encoder_stored_precision: Optional[str] = Field(
        None,
        description = "bnb-4bit or bnb-8bit when the loaded text encoder is a pre-quantized one, else null.",
    )
    transformer_quant_backend: Optional[str] = Field(
        None,
        description = "Which NVFP4 kernel path the loaded DiT(s) run: flashinfer | torchao | null "
        "(null for every scheme but nvfp4).",
    )
    transformer_quant_backend_reason: Optional[str] = Field(
        None,
        description = "Why flashinfer is not serving an NVFP4 load that runs torchao: the on-demand "
        "install was refused (offline, opt-out, ineligible host) or failed and was rolled back. "
        "null when the backend is flashinfer, the scheme is not nvfp4, or no reason was recorded.",
    )
    baked_loras: list[str] = Field(
        default_factory = list,
        description = "Adapters baked into the denoiser at load time (VideoLoadRequest.loras), by "
        "adapter name; empty when the load baked none",
    )
    baked_lora_specs: list[dict] = Field(
        default_factory = list,
        description = "The baked adapters as the load requested them, [{id, weight}]; empty when none",
    )
    baked_lora_files: dict[str, str] = Field(
        default_factory = dict,
        description = "The file taken from each LoRA repo that the load named without one, by id",
    )
    lora_fuse: Optional[str] = Field(
        None,
        description = "Whether the load's LoRA set is folded into the denoiser weights, as the images status reports "
        "it: baked (merged into the bf16 denoiser at load) or side_branch (kept beside the weights); null without LoRAs",
    )
    lora_strength_in_place: bool = Field(
        False,
        description = "Whether a load that only changes LoRA weights is applied to this build without a reload",
    )
    lora_change_in_place: bool = Field(
        False,
        description = "Whether a load that only changes the LoRAs may keep this build; it still reloads for LoRAs that do "
        "not fit it",
    )
    switchable_loras: list[str] = Field(
        default_factory = list,
        description = "Ids of the LoRAs in this build that a load can leave out or bring back, in this order, without a "
        "reload; empty when it cannot",
    )
    suggested_lora: Optional[str] = Field(
        None,
        description = "Id of a LoRA that makes this loaded model much faster, null without one or while it holds a LoRA",
    )
    lora_refusal: Optional[str] = Field(
        None,
        description = "Why a reload of this model with VideoLoadRequest.loras would be refused (GGUF or "
        "single-file checkpoint, two-expert family); null when it can bake LoRAs or nothing is loaded",
    )
    text_encoder_quant: Optional[str] = Field(
        None,
        description = "Text-encoder quant engaged: fp8 | fp8_dynamic | int8 | nvfp4 | null "
        "(null = the dense bf16 encoder is loaded). An int8 request without a per-family "
        "keep-bf16 schedule is reported as the fp8 it fell back to.",
    )
    fp8_gemm: Optional[Dict[str, Any]] = Field(
        None,
        description = "Which fp8 GEMM an fp8 load runs: path 'torchao_rowwise', or 'unit_scale_fallback' when this "
        "torch build has no row-wise fp8 kernel on the card (Windows wheels), plus the per-card probe verdict and "
        "eager call counts; a ModelOpt FP8 denoiser adds modelopt {runtime, route, calls}. null for a load without "
        "fp8.",
    )
    has_audio: bool = Field(
        False, description = "Whether the loaded family produces a synchronized audio track"
    )
    supports_keyframes: bool = Field(
        False,
        description = "Whether the LOADED checkpoint takes first/last-frame conditioning images "
        "(gates the image-to-video controls)",
    )
    supports_first_frame: bool = Field(
        False,
        description = "Whether the LOADED checkpoint takes a first_frame (image-to-video): "
        "MiniMax-H3 keyframes, or a family's declared image-to-video pipeline (Wan2.2-TI2V-5B, "
        "LTX-2 / LTX-2.3) built over the loaded components",
    )
    supports_last_frame: bool = Field(
        False,
        description = "Whether the LOADED checkpoint takes a last_frame. Only MiniMax-H3's "
        "keyframe partition does; the image-to-video pipelines condition on a first frame alone",
    )
    supports_references: bool = Field(
        False,
        description = "Whether the LOADED checkpoint takes reference images / videos / audio "
        "(gates the reference-to-video controls). Never true at the same time as "
        "supports_keyframes: MiniMax-H3 serves the two from different denoiser partitions.",
    )
    supports_video_continuation: bool = Field(
        False,
        description = "Whether the LOADED checkpoint takes continuation_video (Cosmos3-Nano "
        "only): it keeps frames from one end of a clip and generates what happens next",
    )
    h3_task: Optional[str] = Field(
        None,
        description = "The MiniMax-H3 denoiser partition that is up: fl2va | ref2va, or null "
        "for any other family",
    )
    supports_cfg: bool = Field(
        True, description = "Whether guidance and negative prompts apply to this family"
    )
    defaults: Optional[VideoGenerationDefaults] = Field(
        None, description = "Per-family generation defaults + shape constraints; null when unloaded"
    )
    prompt_hint: Optional[str] = Field(
        None,
        description = "How the loaded model reads prompts, in one or two sentences; null when "
        "it has no tip.",
    )
    load_notice: Optional[str] = Field(
        None,
        description = "What to tell the user about the last load: a damaged model file it did not use (null when none)",
    )
    weights_notice: Optional[str] = Field(
        None,
        description = "Why a local folder's own weights are used instead of the smaller hosted file (null when there is nothing to tell)",
    )
    slower_notice: Optional[str] = Field(
        None,
        description = "Why the loaded model runs uncompiled and slower, and what to install (null when it does not)",
    )
    slower_command: Optional[str] = Field(
        None,
        description = "The install command in slower_notice (null when it has none)",
    )
    processor_notice: Optional[str] = Field(
        None,
        description = "Why the loaded model runs on the processor of a computer with a graphics card (null when it does not)",
    )
    engine_build: Optional[Dict[str, str]] = Field(
        None,
        description = "{name, reason} of the native engine's build when it is not the usual one for the card, else null",
    )
    # Additive per-control provenance, same shape as the diffusion status; null when nothing is loaded.
    resolved: Optional[Dict[str, DiffusionResolvedControl]] = Field(
        None,
        description = "Per-control resolved value + provenance (source auto|explicit + reason), "
        "keyed by Advanced control name; null when unloaded or unavailable.",
    )


class VideoLoadUnloadedResponse(VideoStatusResponse):
    """POST /video/unload with expected_load_id that unloaded that load: the state it left behind."""

    unloaded: Literal[True] = Field(..., description = "Always true: that load was unloaded")
    outcome: Literal["unloaded"] = Field(..., description = "Always unloaded")


VideoUnloadResponse = Union[VideoLoadUnloadedResponse, MediaUnloadOutcome, VideoStatusResponse]
