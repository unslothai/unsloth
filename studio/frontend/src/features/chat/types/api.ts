// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TransformersUpgradeInfo } from "@/features/transformers-upgrade";
import type { ManagedEngineOffer } from "@/features/model-picker";
import type { InferenceEngineId } from "@/lib/managed-engine";
import type { CustomReasoningConfig } from "../custom-reasoning";
import type { CpuFallbackReason } from "../lib/gpu-placement";
import type { GpuIndexKind } from "@/hooks/gpu-selection";

export type { CpuFallbackReason };

export type MmprojFallbackReason =
  | "cpu_offload"
  | "projector_incompatible"
  | "projector_startup_failure";

/** MLX offload: applied fraction read from disk (null = none); reason says why not applied. */
export interface MlxOffloadPart {
  applied: number | null;
  requested: "auto" | "off" | number | null;
  reason: string | null;
}

export interface MlxOffloadReport {
  ple: MlxOffloadPart;
  experts: MlxOffloadPart;
  disk_bytes: number | null;
}

export interface BackendModelDetails {
  id: string;
  name?: string | null;
  is_vision?: boolean;
  is_lora?: boolean;
  is_gguf?: boolean;
  is_mlx?: boolean;
  is_audio?: boolean;
  audio_type?: string | null;
  has_audio_input?: boolean;
  has_video_input?: boolean;
}

export interface ListModelsResponse {
  models: BackendModelDetails[];
  default_models: string[];
}

export interface BackendLoraInfo {
  display_name: string;
  adapter_path: string;
  base_model?: string | null;
  source?: "training" | "exported" | null;
  export_type?: "lora" | "merged" | "gguf" | null;
  size_bytes?: number | null;
  audio_type?: string | null;
  is_decision?: boolean;
  gguf_base?: string | null;
  gguf_adapter?: string | null;
}

export interface ListLorasResponse {
  loras: BackendLoraInfo[];
  outputs_dir: string;
}

export interface LoadModelRequest {
  llama_runtime_id?: string;
  expected_llama_runtime_revision?: string;
  expected_gpu_index_kind?: GpuIndexKind;
  engine_parallelism?: "tensor" | "pipeline" | "data";
  engine_precision?: "auto" | "bf16" | "fp16" | "int4" | "int8" | "fp8";
  engine_kv_cache_dtype?: "auto" | "fp8";
  engine_seed?: number | null;
  engine_gpu_memory_utilization?: number | null;
  engine_mtp?: "auto" | "on" | "off";
  engine_parallel_requests?: number | null;
  engine?: InferenceEngineId;
  model_path: string;
  load_request_id?: string | null;

  force_reload?: boolean;
  alongside?: boolean;
  use_saved_settings?: boolean;
  /** Set only after the user confirms: the load replaces the shared llama-server. */
  force_cancel_active?: boolean;
  nativePathLease?: string | null;
  hf_token: string | null;
  max_seq_length: number;
  load_in_4bit: boolean;
  is_lora: boolean;
  gguf_variant?: string | null;
  /** Only enable for repos you trust. */
  trust_remote_code?: boolean;
  approved_remote_code_fingerprint?: string | null;
  chat_template_override?: string | null;
  cache_type_kv?: string | null;
  mlx_kv_quant?: string | null;
  mlx_int8_prefill?: boolean;
  mlx_ane_prefill?: boolean;
  mlx_fast_verify?: boolean;
  mlx_preserve_dtype?: boolean;
  /** MLX only: share of the PLE tables / routed experts read from disk, "off", or null for Auto. */
  mlx_ple_offload?: "off" | number | null;
  mlx_expert_offload?: "off" | number | null;
  npu_power_mode?: "powersaver" | "balanced" | "performance" | "turbo";
  npu_prefill_chunk_len?: number;
  npu_img_pre_resize?: number;
  /** Speculative decoding mode for GGUF models: "auto" (platform-aware DSpark/DFlash when the model
   *  ships that sidecar, else MTP on MTP GGUFs, ngram-mod for sub-3B), "mtp", "dspark",
   *  "dflash", "ngram", "mtp+ngram", "off". The legacy spellings are still accepted. */
  speculative_type?: string | null;
  spec_draft_n_max?: number | null;
  /** MLX only: a companion drafter, a local directory or an already-cached repo id. */
  spec_draft_model?: string | null;
  /** llama-server --parallel slots, 1..64; null = launch default; VRAM fitter may launch fewer. */
  n_parallel?: number | null;
  /** -1 unrestricted, 0 end immediately, >0 token cap. */
  reasoning_budget?: number;
  reasoning_budget_message?: string;
  n_batch?: number | null;
  n_ubatch?: number | null;
  load_mode?: string | null;
  spec_draft_cache_type?: string | null;
  ctx_checkpoints?: number | null;
  /** MiB; null = default 8192, 0 disables, -1 unlimited */
  cache_ram?: number | null;
  /** Appended after Unsloth's flags (last wins); managed flags get a 4xx. Null inherits, [] none. */
  // biome-ignore lint/style/useNamingConvention: API schema
  llama_extra_args?: string[] | null;
  tensor_parallel?: boolean | null;
  disable_vision?: boolean | null;
  /** GGUF only: load with the repo's standalone Engram table of this precision; null keeps the quant's own. */
  engram_precision?: string | null;
  /** "manual": gpu_layers -1 hands sizing to llama.cpp --fit, >= 0 pins layers/n_cpu_moe. */
  gpu_memory_mode?: "auto" | "manual";
  /** -1 = Auto (--fit). */
  gpu_layers?: number;
  cpu_fallback?: boolean;
  n_cpu_moe?: number;
  tensor_split?: number[] | null;
  gpu_ids?: number[];
  audio_device?: "auto" | "cpu" | "gpu";
}

export interface ValidateModelResponse {
  llama_runtime_id?: string | null;
  llama_runtime_revision?: string | null;
  llama_runtime_stale?: boolean | null;
  valid: boolean;
  message: string;
  identifier?: string | null;
  resident?: boolean;
  display_name?: string | null;
  is_gguf?: boolean;
  is_diffusion?: boolean;
  /** Check was inconclusive: `is_diffusion: false` means not known, not known-false. */
  diffusion_unknown?: boolean;
  is_lora?: boolean;
  is_vision?: boolean;
  requires_trust_remote_code?: boolean;
  custom_code_fallback?: boolean | null;
  requires_security_review?: boolean;
  context_length?: number | null;
  /** gpu-layers ceiling is this + 1, since llama.cpp counts the output layer. */
  layer_count?: number | null;
  moe_layer_count?: number | null;
  chat_template?: string | null;
  requires_transformers_upgrade?: boolean;
  transformers_upgrade?: TransformersUpgradeInfo | null;
  mlx_loads_base_model?: string | null;
  /** The Default engine cannot run this quantization; these optional engines can on this host. */
  managed_engine_offer?: ManagedEngineOffer | null;
}

export interface GgufVariantDetail {
  is_strata_ple?: boolean;
  context_length?: number | null;
  cache_path?: string | null;
  /** Stand-in for a redacted `cache_path`; API-key callers use it to target one copy. */
  cache_ref?: string | null;
  filename: string;
  quant: string;
  display_label?: string | null;
  size_bytes: number;
  download_size_bytes?: number;
  estimated_resident_gb?: number | null;
  /** Streamed lookup-table bytes inside `size_bytes`; 0 when none or on an older backend. */
  lookup_table_bytes?: number;
  pending_drafter_filename?: string | null;
  pending_drafter_size_bytes?: number;
  downloaded?: boolean;
  update_available?: boolean;
  partial?: boolean;
  /** Not repo-wide: one repo can hold several GGUF families. Null means the repo is one group. */
  dependency_key?: string | null;
  /** Precision of the Engram table this quant ships with, when the repo publishes others. */
  engram_precision?: string | null;
  /** Engram precisions this quant loads with without downloading anything. */
  engram_ready?: string[];
}

/** A standalone Engram table a GGUF repo publishes. */
export interface EngramTableDetail {
  precision: string;
  filename: string;
  size_bytes: number;
  downloaded: boolean;
}

export interface GgufVariantsResponse {
  repo_id: string;
  variants: GgufVariantDetail[];
  has_vision: boolean;
  default_variant: string | null;
  dependencies_resolved?: boolean;
  context_length?: number | null;
  /** "mlx" for precision folders of an MLX repo. */
  variant_format?: string | null;
  /** Standalone Engram tables, most precise first; absent or empty when the repo has none. */
  engram_tables?: EngramTableDetail[];
  /** Whether this server's llama.cpp takes --ple; null when there are no tables or no probe. */
  engram_supported?: boolean | null;
}

export function isMultimodalResponse(
  response:
    | {
        is_vision?: boolean;
        is_audio?: boolean;
        audio_type?: string | null;
        has_audio_input?: boolean;
      }
    | null
    | undefined,
): boolean {
  return (
    Boolean(response?.is_vision) ||
    Boolean(response?.is_audio) ||
    Boolean(response?.has_audio_input) ||
    response?.audio_type === "audio_vlm"
  );
}

export interface LoadModelResponse {
  llama_runtime_id?: string | null;
  llama_runtime_revision?: string | null;
  llama_runtime_stale?: boolean | null;
  engine_parallelism?: "tensor" | "pipeline" | "data";
  engine_precision?: "auto" | "bf16" | "fp16" | "int4" | "int8" | "fp8";
  engine_kv_cache_dtype?: "auto" | "fp8";
  engine_seed?: number | null;
  engine_gpu_memory_utilization?: number | null;
  engine_mtp?: "auto" | "on" | "off";
  engine_parallel_requests?: number | null;
  engine?: InferenceEngineId;
  is_mlx?: boolean;
  evicted?: string[];
  is_npu?: boolean;
  status: string;
  model: string;
  display_name: string;
  is_vision: boolean;
  is_lora: boolean;
  is_gguf?: boolean;
  gguf_variant?: string | null;
  is_local_model?: boolean;
  /** Unknown-typed so an older backend cannot render "undefined GB"; see parseCarveoutAdvice. */
  carveout_advice?: unknown;
  memory_warning?: string | null;
  is_diffusion?: boolean;
  /** Requested ngl when it differs from applied (a shim without --ngl reports -1). */
  diffusion_requested_ngl?: number | null;
  is_audio?: boolean;
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  audio_device_fallback?: "cpu" | null;
  has_audio_input?: boolean;
  has_video_input?: boolean;
  speaks?: boolean;
  chat_audio?: boolean;
  inference?: {
    temperature?: number;
    top_p?: number;
    top_k?: number;
    min_p?: number;
    presence_penalty?: number;
    trust_remote_code?: boolean;
  };
  requires_trust_remote_code?: boolean;
  context_length?: number | null;
  npu_context_fit?: number | null;
  max_context_length?: number | null;
  native_context_length?: number | null;
  context_length_enforced?: boolean | null;
  context_unbounded_when_batched?: boolean;
  supports_reasoning?: boolean;
  reasoning_style?:
    | "enable_thinking"
    | "reasoning_effort"
    | "enable_thinking_effort";
  reasoning_effort_levels?: string[];
  reasoning_always_on?: boolean;
  supports_preserve_thinking?: boolean;
  preserve_thinking_default?: boolean;
  reasoning_effort_default?: string | null;
  supports_tools?: boolean;
  cache_type_kv?: string | null;
  effective_cache_type_kv?: string | null;
  mlx_kv_quant?: string | null;
  mlx_kv_quant_requested?: string | null;
  mlx_kv_quant_eligibility?: string | null;
  mlx_kv_quant_reason?: string | null;
  chat_template_override_reason?: string | null;
  mlx_kv_quant_note?: string | null;
  mlx_int8_prefill?: boolean | null;
  mlx_int8_prefill_requested?: boolean | null;
  mlx_int8_prefill_reason?: string | null;
  mlx_ane_prefill?: boolean | null;
  mlx_ane_prefill_requested?: boolean | null;
  mlx_ane_prefill_reason?: string | null;
  mlx_fast_verify?: boolean | null;
  mlx_fast_verify_requested?: boolean | null;
  mlx_preserve_dtype?: boolean | null;
  mlx_fast_verify_reason?: string | null;
  mlx_offload?: MlxOffloadReport | null;
  chat_template?: string | null;
  speculative_type?: string | null;
  spec_draft_n_max?: number | null;
  spec_draft_model?: string | null;
  /** Whether tensor-parallel split (--split-mode tensor) is active. */
  tensor_parallel?: boolean;
  /** Echoes the request, unlike vision_disabled_by_user below. */
  disable_vision?: boolean;
  /** Standalone Engram table the model runs with; null when it runs with the quant's own. */
  engram_precision?: string | null;
  vision_disabled_by_user?: boolean;
  gpu_memory_mode?: "auto" | "manual";
  gpu_layers?: number;
  offloaded_layers?: number | null;
  offload_total_layers?: number | null;
  overflow_layers?: number | null;
  gpu_weights_mib?: number | null;
  host_weights_mib?: number | null;
  disk_table_mib?: number | null;
  expert_cache_mib?: number | null;
  offload_overridden?: boolean | null;
  gpu_backend_unavailable?: boolean | null;
  gpu_backend_error?: string | null;
  cpu_fallback_reason?: CpuFallbackReason | null;
  mmproj_fallback_reason?: MmprojFallbackReason | null;
  n_cpu_moe?: number;
  tensor_split?: number[] | null;
  n_layers?: number | null;
  n_moe_layers?: number;
  gpu_ids?: number[] | null;
  requested_gpu_ids?: number[] | null;
  requested_gpu_index_kind?: GpuIndexKind | null;
  requested_parallel_slots?: number | null;
  reasoning_budget?: number;
  reasoning_budget_message?: string;
  /** Requested value before LLAMA_ARG_THINK_BUDGET*, which a client can resend. */
  // biome-ignore lint/style/useNamingConvention: API schema
  requested_reasoning_budget?: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  requested_reasoning_budget_message?: string;
  parallel_slots?: number | null;
  requested_n_batch?: number | null;
  requested_n_ubatch?: number | null;
  effective_n_batch?: number | null;
  effective_n_ubatch?: number | null;
  requested_load_mode?: string | null;
  requested_spec_draft_cache_type?: string | null;
  requested_ctx_checkpoints?: number | null;
  requested_cache_ram?: number | null;
  requested_llama_extra_args?: string[] | null;
}

export interface UnloadModelRequest {
  model_path: string;
  cancel_load_request_id?: string | null;
  /** Stop chats still generating instead of a 409; unloading takes down the shared llama-server. */
  force_cancel_active?: boolean;
}

export interface InferenceStatusResponse {
  llama_runtime_id?: string | null;
  llama_runtime_revision?: string | null;
  llama_runtime_stale?: boolean | null;
  /** The 4-bit setting the resident non-GGUF load was requested with; null for GGUF. */
  load_in_4bit?: boolean | null;
  engine_parallelism?: "tensor" | "pipeline" | "data";
  engine_precision?: "auto" | "bf16" | "fp16" | "int4" | "int8" | "fp8";
  engine_kv_cache_dtype?: "auto" | "fp8";
  engine_seed?: number | null;
  engine_gpu_memory_utilization?: number | null;
  engine_mtp?: "auto" | "on" | "off";
  engine_parallel_requests?: number | null;
  engine?: InferenceEngineId;
  is_mlx?: boolean;
  is_npu?: boolean;
  /** What the resident NPU load asked FastFlowLM for; null is its default. */
  npu_power_mode?: string | null;
  npu_prefill_chunk_len?: number | null;
  npu_img_pre_resize?: number | null;
  active_model: string | null;
  model_identifier?: string | null;
  is_vision: boolean;
  is_gguf?: boolean;
  is_local_model?: boolean;
  is_diffusion?: boolean;
  /** Requested ngl when it differs from applied (a shim without --ngl reports -1). */
  diffusion_requested_ngl?: number | null;
  gguf_variant?: string | null;
  memory_warning?: string | null;
  is_audio?: boolean;
  audio_type?: string | null;
  audio_family?: string | null;
  /** Unknown-typed on purpose: the Audio page validates it with parseAudioOptions. */
  audio_options?: unknown;
  audio_workflows?: string[] | null;
  audio_reference_text?: "required" | "optional" | "unused" | null;
  audio_options_by_workflow?: Record<string, unknown> | null;
  /** e.g. {"clone": "clon"}; a task other than audio_server_task reloads. */
  audio_workflow_tasks?: Record<string, string> | null;
  audio_server_task?: string | null;
  /** Separate: what the model is for, and the id of its one output when it filters a recording. */
  audio_separation?: {
    goal: "stems" | "speakers" | "voice" | "restore";
    output: string | null;
  } | null;
  audio_convert_route?: string | null;
  audio_convert?: AudioConvertCaps | null;
  audio_required_inputs?: string[] | null;
  /** Request inputs a strict model reads (e.g. "instruct"); null when the model takes any. */
  audio_request_inputs?: string[] | null;
  /** "cpu" after a GPU start failed and the model loaded into CPU RAM instead. */
  audio_device_fallback?: "cpu" | null;
  /** Unknown-shaped on purpose: validated by parseMusicCapabilities. */
  audio_music?: unknown;
  /** Unknown-shaped on purpose: audioModelContextFor reads only what it needs. */
  audio_clone?: unknown;
  has_audio_input?: boolean;
  has_video_input?: boolean;
  /** Answers a spoken question in its own voice when asked for modalities ["text", "audio"]. */
  speaks?: boolean;
  chat_audio?: boolean;
  loading: string[];
  loaded: string[];
  serving?: string[];
  serving_checkpoints?: string[];
  serving_quants?: (string | null)[];
  resident_mib?: number | null;
  resident_on_gpu?: boolean | null;
  /** A Vulkan llama.cpp's buffers, MiB by Vulkan ordinal. */
  resident_vulkan_mib?: Record<string, number> | null;
  /** Keep multiple models loaded, as saved on the server. Absent from older servers. */
  multi_model_mode?: "off" | "fit" | "always";
  inference?: {
    temperature?: number;
    top_p?: number;
    top_k?: number;
    min_p?: number;
    presence_penalty?: number;
    trust_remote_code?: boolean;
  } | null;
  requires_trust_remote_code?: boolean;
  supports_reasoning?: boolean;
  reasoning_style?:
    | "enable_thinking"
    | "reasoning_effort"
    | "enable_thinking_effort";
  reasoning_effort_levels?: string[];
  reasoning_always_on?: boolean;
  supports_preserve_thinking?: boolean;
  preserve_thinking_default?: boolean;
  reasoning_effort_default?: string | null;
  supports_tools?: boolean;
  chat_template?: string | null;
  context_length?: number | null;
  npu_context_fit?: number | null;
  max_context_length?: number | null;
  native_context_length?: number | null;
  context_length_enforced?: boolean | null;
  context_unbounded_when_batched?: boolean;
  cache_type_kv?: string | null;
  effective_cache_type_kv?: string | null;
  mlx_kv_quant?: string | null;
  mlx_kv_quant_requested?: string | null;
  mlx_kv_quant_eligibility?: string | null;
  mlx_kv_quant_reason?: string | null;
  chat_template_override_reason?: string | null;
  mlx_kv_quant_note?: string | null;
  mlx_int8_prefill?: boolean | null;
  mlx_int8_prefill_requested?: boolean | null;
  mlx_int8_prefill_reason?: string | null;
  mlx_ane_prefill?: boolean | null;
  mlx_ane_prefill_requested?: boolean | null;
  mlx_ane_prefill_reason?: string | null;
  mlx_fast_verify?: boolean | null;
  mlx_fast_verify_requested?: boolean | null;
  mlx_preserve_dtype?: boolean | null;
  mlx_fast_verify_reason?: string | null;
  mlx_offload?: MlxOffloadReport | null;
  chat_template_override?: string | null;
  speculative_type?: string | null;
  spec_draft_n_max?: number | null;
  spec_draft_model?: string | null;
  /** Whether tensor-parallel split (--split-mode tensor) is active. */
  tensor_parallel?: boolean;
  disable_vision?: boolean;
  /** Standalone Engram table the model runs with; null when it runs with the quant's own. */
  engram_precision?: string | null;
  vision_disabled_by_user?: boolean;
  gpu_memory_mode?: "auto" | "manual";
  gpu_layers?: number;
  offloaded_layers?: number | null;
  offload_total_layers?: number | null;
  /** Layers --fit left partly in system memory (MoE experts first); null without --fit. */
  overflow_layers?: number | null;
  gpu_weights_mib?: number | null;
  host_weights_mib?: number | null;
  disk_table_mib?: number | null;
  /** --moe-cache-mib auto: every routed expert in RAM, this many MiB cached on the GPU. */
  expert_cache_mib?: number | null;
  offload_overridden?: boolean | null;
  gpu_backend_unavailable?: boolean | null;
  gpu_backend_error?: string | null;
  cpu_fallback_reason?: CpuFallbackReason | null;
  mmproj_fallback_reason?: MmprojFallbackReason | null;
  n_cpu_moe?: number;
  tensor_split?: number[] | null;
  /** 0 = backend chooses; re-seeds the pin on hydration. */
  requested_context_length?: number | null;
  gpu_ids?: number[] | null;
  requested_gpu_ids?: number[] | null;
  requested_gpu_index_kind?: GpuIndexKind | null;
  requested_parallel_slots?: number | null;
  reasoning_budget?: number;
  reasoning_budget_message?: string;
  /** Requested value before LLAMA_ARG_THINK_BUDGET*, which a client can resend. */
  // biome-ignore lint/style/useNamingConvention: API schema
  requested_reasoning_budget?: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  requested_reasoning_budget_message?: string;
  parallel_slots?: number | null;
  requested_n_batch?: number | null;
  requested_n_ubatch?: number | null;
  effective_n_batch?: number | null;
  effective_n_ubatch?: number | null;
  requested_load_mode?: string | null;
  requested_spec_draft_cache_type?: string | null;
  requested_ctx_checkpoints?: number | null;
  requested_cache_ram?: number | null;
  requested_llama_extra_args?: string[] | null;
  n_layers?: number | null;
  n_moe_layers?: number;
  /** Why a requested drafter was disabled; binary_* reasons mean updating llama.cpp re-enables it. */
  /** "mtp", "dspark" or "dflash"; needed because speculative_type may still read "auto". */
  spec_drafter_kind?: string | null;
  spec_fallback_reason?: string | null;
  spec_fallback_binary_changed?: boolean | null;
  spec_probe_retry_pending?: boolean | null;
  spec_dflash_retry_pending?: boolean | null;
  spec_dspark_sidecar_absent?: boolean | null;
  tensor_parallel_dropped_by_arch_gate?: boolean | null;
  /** Virtualised Metal device: every GGUF request is rewritten to the CPU pin. */
  gpu_placement_paravirtual?: boolean | null;
  audio_probe_pending?: boolean | null;
  diffusion_split_supported?: boolean | null;
}

export interface ApiMonitorEntry {
  id: string;
  endpoint: string;
  method: string;
  model: string;
  prompt?: string;
  reply?: string;
  // True for API-key callers, not UI sessions: the panel auto-opens off this.
  via_api_key: boolean;
  prompt_preview: string;
  reply_preview: string;
  prompt_truncated: boolean;
  reply_truncated: boolean;
  status: "running" | "completed" | "cancelled" | "error";
  started_at: number;
  updated_at: number;
  finished_at?: number | null;
  duration_ms?: number | null;
  // duration_ms includes queue and prefill; decode_ms is only generation and may be absent.
  decode_ms?: number | null;
  context_length?: number | null;
  context_usage?: number | null;
  prompt_tokens?: number | null;
  cached_prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  error?: string | null;
  kind?: "request" | "lifecycle";
  event?: "load" | "unload" | "download" | null;
  reason?: "manual" | "idle" | "api" | null;
  progress?: number | null;
  running_phase?: "prompt_processing" | "token_generation" | null;
  prompt_progress?: {
    total: number | null;
    processed: number | null;
    cached: number | null;
    time_ms: number | null;
    percent: number | null;
  } | null;
  ttft_ms?: number | null;
  tok_per_sec?: number | null;
  prompt_tok_per_sec?: number | null;
  /** Running rows only: streamed deltas per second. */
  live_tok_per_sec?: number | null;
  /** Running rows only: streamed deltas so far. */
  live_completion_tokens?: number | null;
  stop_reason?: string | null;
}

export interface ApiMonitorQueue {
  capacity: number;
  active: number;
  queued: number;
  free: number;
}

export interface ApiMonitorResponse {
  status: "idle" | "ready" | "generating";
  // Server wall clock, so started_at can be dated without trusting the browser clock.
  server_time?: number;
  active_model?: string | null;
  context_length?: number | null;
  active_requests: number;
  queue?: ApiMonitorQueue | null;
  /** Absent on older backends: treat only an explicit `false` as disabled. */
  logging_enabled?: boolean;
  entries: ApiMonitorEntry[];
}

export interface AudioGenerationResponse {
  id: string;
  object: string;
  model: string;
  audio: {
    data: string;
    format: string;
    sample_rate: number;
  };
  choices: Array<{
    index: number;
    message: { role: string; content: string };
    finish_reason: string;
  }>;
}

export type OpenAIReasoningSummaryPart = {
  type: "summary_text";
  text: string;
};

export type OpenAIReasoningContentPart = {
  type: "reasoning";
  id: string;
  summary: OpenAIReasoningSummaryPart[];
  status?: "in_progress" | "completed" | "incomplete";
};

export type OpenAIImageGenerationCallContentPart = {
  type: "image_generation_call";
  id: string;
  response_id?: string;
};

export type ProviderCompactionContentPart = {
  type: "compaction";
  content?: string;
  encrypted_content?: string;
};

export type OpenAIMessageContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "input_audio"; input_audio: { data: string }; studio_replay: true }
  | { type: "video_url"; video_url: { url: string } }
  | OpenAIReasoningContentPart
  | OpenAIImageGenerationCallContentPart
  | ProviderCompactionContentPart;

export type OpenAIMessageContent = string | OpenAIMessageContentPart[];

/** OpenAI tool_calls pair by tool_call_id; Gemini uses extra_content.google.thought_signature */
export interface OpenAIToolCallPart {
  id?: string;
  type?: "function";
  function?: {
    name?: string;
    arguments?: string;
  };
  extra_content?: unknown;
}

export interface OpenAIChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: OpenAIMessageContent | null;
  tool_calls?: OpenAIToolCallPart[];
  tool_call_id?: string;
  name?: string;
}

export interface OpenAIChatCompletionsRequest {
  model: string;
  unsloth_background?: boolean;
  messages: OpenAIChatMessage[];
  stream: boolean;
  /** Reasoning-class OpenAI models reject these; caller may omit. */
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  top_k?: number;
  min_p?: number;
  repetition_penalty?: number;
  presence_penalty?: number;
  seed?: number;
  /** Stop sequences; character chats stop a reply at another speaker's line. */
  stop?: string[];
  image_base64?: string;
  audio_base64?: string;
  extra_audio_base64?: string[];
  modalities?: ("text" | "audio")[];
  video_base64?: string;
  use_adapter?: boolean | string | null;
  enable_thinking?: boolean | null;
  reasoning_effort?:
    | "none"
    | "minimal"
    | "low"
    | "medium"
    | "high"
    | "max"
    | "xhigh"
    | null;
  preserve_thinking?: boolean | null;
  /** Local models only: the external-provider proxy forwards an explicit field list. */
  continue_final_message?: boolean;
  thinking?: { type: "disabled" | "enabled" } | null;
  enable_tools?: boolean | null;
  enabled_tools?: string[];
  tool_choice?:
    | "auto"
    | "none"
    | { type: "function"; function: { name: string } };
  mcp_enabled?: boolean;
  mcp_image?: string;
  image_generator?: string;
  /** Create image is on: the Studio MCP generate_image gets the Create image hint. */
  create_image_server?: string;
  /** What its tools make is not listed in Images, Video, Audio or the Library until the chat is saved. */
  temporary_chat?: boolean;
  studio_tool_history?: boolean;
  confirm_tool_calls?: boolean;
  /** "ask" every call, "auto" unsafe only, "off" never, "full" never and no sandbox. Unset = ask. */
  permission_mode?: "ask" | "auto" | "off" | "full";
  /** high (default): OS sandbox if it works; low: software safeguards; full access overrides. */
  sandbox_level?: "high" | "low";
  /** Local models + enable_tools only. Full-access escape hatch. */
  bypass_permissions?: boolean;
  /** `kb_id` replaces `thread_id`; `project_id` combines with either. */
  rag_scope?: {
    kb_id?: string;
    project_id?: string;
    thread_id?: string;
    default_top_k: number;
    mode: "hybrid" | "lexical" | "dense";
    autoinject?: boolean;
    autoinject_min_score?: number;

    whole_doc?: boolean;
    context_length?: number;
  };
  auto_heal_tool_calls?: boolean;
  run_tools_locally?: boolean;
  nudge_tool_calls?: boolean;
  deduplicate_tool_calls?: boolean;
  /** Local GGUF overflow policy. Rolling mode preserves the transcript but omits oldest turns. */
  context_overflow?: "error" | "truncate_middle" | "truncate_oldest";
  context_policy?: "checkpoint" | "rolling";
  /** Extra share of the prompt budget a rolling compaction drops, or a checkpoint reset keeping the turn in progress leaves free. */
  compaction_headroom_ratio?: number;
  max_tool_calls_per_message?: number;
  tool_call_timeout?: number;
  background_tool_calls?: boolean;
  session_id?: string;
  /** The user message that started this turn; keys the turn's file checkpoints for /rewind. */
  user_message_id?: string;
  cancel_id?: string;
  provider_id?: string;
  provider_type?: string;
  external_model?: string;
  encrypted_api_key?: string;
  provider_base_url?: string | null;
  provider_api_type?: "chat_completions" | "responses";
  provider_reasoning_config?: CustomReasoningConfig;
  provider_request_usage?: boolean;
  /** Boolean toggle for OpenAI/Anthropic ephemeral cache_control. For Gemini the backend also accepts
   *  a cached-content resource name, forwarded as `generationConfig.cachedContent`. */
  enable_prompt_caching?: boolean | string | null;
  /** OpenAI cloud and gpt-5.5 family only; unset means a fresh container. */
  openai_code_exec_container_id?: string | null;
  /** Anthropic code_execution container id from the prior response in this thread. When set and the
   *  Tools pill is on, the backend forwards a top-level `container` on /v1/messages so filesystem
   *  state persists; unset is auto-created. */
  anthropic_code_exec_container_id?: string | null;
  fast_mode?: boolean | null;
  /** The backend only emits the usage chunk when include_usage is set. */
  stream_options?: { include_usage?: boolean } | null;
}

export interface OpenAIChatDelta {
  role?: string;
  /** Magistral streams structured content parts: read through extractDeltaText. */
  content?: string | unknown[] | null;
  refusal?: string | null;
  tool_calls?: OpenAIToolCallPart[];
  extra_content?: Record<string, unknown>;
}

export interface OpenAIChatChunkChoice {
  delta?: OpenAIChatDelta;
  finish_reason?: string | null;
}

export interface OpenAIChatChunk {
  choices?: OpenAIChatChunkChoice[];
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    /** Studio tool-loop addition: the context after the turn, for usage bars. */
    context_tokens?: number;
  };
  timings?: Record<string, number>;
  quote_cut?: boolean;
  reasoning_checkpoint?: boolean;
  context_truncated?: {
    dropped_messages: number;
    prompt_tokens_before?: number;
    prompt_tokens_after?: number;
    context_length?: number;
    fits: boolean;
    // Counts only, never message text: this rides an SSE chunk to the client.
    archived_messages?: number;
    recalled_chunks?: number;
    // Only when `fits` is false: the irreducible floor, to tell history from the new message.
    irreducible_tokens?: number;
    latest_turn_tokens?: number;
    // true when latest_turn_tokens is counted rather than estimated at four characters per token
    latest_turn_exact?: boolean;
    // subtract message-free prompt cost so tools are not charged to the turn
    shared_prompt_tokens?: number;
    // absolute request boundary prevents repeated refits from advancing past evicted turns
    boundary_messages?: number;
    // true when this fit started a checkpoint, including inside the current tool loop
    checkpoint_started?: boolean;
    // true while the checkpoint in force was started by /compact
    manual?: boolean;
    // true when earlier turns were summarized rather than dropped
    summarized?: boolean;
    // "unsloth" when Unsloth asked the model for the summary; absent when the provider wrote it
    summary_source?: "unsloth";
    // cloud fits only: turns were dropped, after a summary call failed (true) or could not help (false)
    summary_failed?: boolean;
    // cloud fits only: non-system turns already replaced by the summary ahead of a post-summary trim
    summary_covered?: number;
    // boundary text lets the count be re-derived after deleting an already evicted prompt
    boundary_anchor?: string;
    // discard a replayed boundary when its trim used more headroom than the current request
    boundary_headroom_ratio?: number;
    // the latest tool-loop message may be a tool result rather than a user message
    latest_turn_role?: string;
    // prompt share of context_length after the reply reserve, calculated by the fit
    prompt_target?: number;
  };
}

export interface AudioConvertCaps {
  modes: ("speech" | "singing")[];
  target: "audio" | "builtin";
  builtin_voices: { id: string; label: string }[];
  pitch: Partial<
    Record<"speech" | "singing", { auto: boolean; shift_with_auto?: boolean }>
  >;
  style: boolean;
  route_reloads: boolean;
  source_max_seconds: number;
}
