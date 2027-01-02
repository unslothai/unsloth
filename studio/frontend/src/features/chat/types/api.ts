// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TransformersUpgradeInfo } from "@/features/transformers-upgrade";
import type { ManagedEngineOffer } from "@/features/model-picker";
import type { GgufReviewResponse } from "@/features/security";
import type { InferenceEngineId } from "@/lib/managed-engine";
import type { CustomReasoningConfig } from "../custom-reasoning";
import type { CpuFallbackReason } from "../lib/gpu-placement";

export type { CpuFallbackReason };

export type MmprojFallbackReason =
  | "cpu_offload"
  | "projector_incompatible"
  | "projector_startup_failure";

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
  is_embedding?: boolean;
  gguf_base?: string | null;
  gguf_adapter?: string | null;
}

export interface ListLorasResponse {
  loras: BackendLoraInfo[];
  outputs_dir: string;
}

export interface LoadModelRequest {
  strata_local_only?: boolean;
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
  force_cancel_active?: boolean;
  nativePathLease?: string | null;
  hf_token: string | null;
  max_seq_length: number;
  load_in_4bit: boolean;
  is_lora: boolean;
  gguf_variant?: string | null;
  trust_remote_code?: boolean;
  approved_remote_code_fingerprint?: string | null;
  chat_template_override?: string | null;
  cache_type_kv?: string | null;
  mlx_kv_quant?: string | null;
  mlx_int8_prefill?: boolean;
  mlx_ane_prefill?: boolean;
  mlx_fast_verify?: boolean;
  mlx_preserve_dtype?: boolean;
  mlx_ple_offload?: "off" | number | null;
  mlx_expert_offload?: "off" | number | null;
  npu_power_mode?: "powersaver" | "balanced" | "performance" | "turbo";
  npu_prefill_chunk_len?: number;
  npu_img_pre_resize?: number;
  speculative_type?: string | null;
  spec_draft_n_max?: number | null;
  spec_draft_model?: string | null;
  /** llama-server slots, 1..64; null = default; VRAM fitter may use fewer. */
  n_parallel?: number | null;
  /** -1 unrestricted, 0 end immediately, >0 token cap. */
  reasoning_budget?: number;
  reasoning_budget_message?: string;
  n_batch?: number | null;
  n_ubatch?: number | null;
  load_mode?: string | null;
  spec_draft_cache_type?: string | null;
  ctx_checkpoints?: number | null;
  /** Tokens the open chat holds, so an automatic context stays large enough for it. */
  open_chat_tokens?: number | null;
  /** MiB; null = 8192, 0 off, -1 unlimited */
  cache_ram?: number | null;
  /** Managed flags get a 4xx; null inherits, [] none. */
  // biome-ignore lint/style/useNamingConvention: API schema
  llama_extra_args?: string[] | null;
  tensor_parallel?: boolean | null;
  disable_vision?: boolean | null;
  engram_precision?: string | null;
  /** "manual": gpu_layers -1 lets --fit size; >= 0 pins layers/n_cpu_moe. */
  gpu_memory_mode?: "auto" | "manual";
  gpu_layers?: number;
  cpu_fallback?: boolean;
  n_cpu_moe?: number;
  tensor_split?: number[] | null;
  gpu_ids?: number[];
  audio_device?: "auto" | "cpu" | "gpu";
}

export interface ValidateModelResponse {
  valid: boolean;
  message: string;
  identifier?: string | null;
  resident?: boolean;
  display_name?: string | null;
  is_gguf?: boolean;
  is_diffusion?: boolean;
  /** True means is_diffusion false is unknown. */
  diffusion_unknown?: boolean;
  is_lora?: boolean;
  is_vision?: boolean;
  requires_trust_remote_code?: boolean;
  custom_code_fallback?: boolean | null;
  requires_security_review?: boolean;
  gguf_review?: GgufReviewResponse | null;
  context_length?: number | null;
  /** Max gpu-layers is this + 1 (output layer). */
  layer_count?: number | null;
  moe_layer_count?: number | null;
  chat_template?: string | null;
  requires_transformers_upgrade?: boolean;
  transformers_upgrade?: TransformersUpgradeInfo | null;
  mlx_loads_base_model?: string | null;
  managed_engine_offer?: ManagedEngineOffer | null;
}

export interface GgufVariantDetail {
  is_strata_ple?: boolean;
  context_length?: number | null;
  cache_path?: string | null;
  cache_ref?: string | null;
  filename: string;
  quant: string;
  display_label?: string | null;
  size_bytes: number;
  download_size_bytes?: number;
  estimated_resident_gb?: number | null;
  lookup_table_bytes?: number;
  task_default?: boolean;
  pending_drafter_filename?: string | null;
  pending_drafter_size_bytes?: number;
  downloaded?: boolean;
  update_available?: boolean;
  partial?: boolean;
  dependency_key?: string | null;
  audio_tools?: string[] | null;
  engram_precision?: string | null;
  engram_ready?: string[];
}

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
  variant_format?: string | null;
  engram_tables?: EngramTableDetail[];
  engram_supported?: boolean | null;
  /** Separate-file drafters; null if the Hub list was unavailable. */
  drafter_kinds?: string[] | null;
  extras_pending?: boolean;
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
  native_load_id?: string | null;
  model: string;
  display_name: string;
  is_vision: boolean;
  is_lora: boolean;
  is_gguf?: boolean;
  gguf_variant?: string | null;
  is_local_model?: boolean;
  /** Decision-only GGUF: llama-server serves it on /v1/systemone, so Studio shows the Decision console. */
  is_decision?: boolean;
  /** The GGUF's `<arch>.decision.type`, e.g. "lfm3-d1". */
  decision_type?: string | null;
  /** Unknown-typed so an older backend cannot render "undefined GB"; see parseCarveoutAdvice. */
  carveout_advice?: unknown;
  memory_warning?: string | null;
  is_diffusion?: boolean;
  diffusion_requested_ngl?: number | null;
  is_audio?: boolean;
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  audio_tools?: string[] | null;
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
  tensor_parallel?: boolean;
  disable_vision?: boolean;
  engram_precision?: string | null;
  vision_disabled_by_user?: boolean;
  vision_needs_gpu?: boolean;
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
  requested_parallel_slots?: number | null;
  reasoning_budget?: number;
  reasoning_budget_message?: string;
  /** Pre-LLAMA_ARG_THINK_BUDGET* value; clients can resend it. */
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
  force_cancel_active?: boolean;
}

export interface InferenceStatusResponse {
  model_ref?: string | null;
  yours?: boolean;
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
  npu_power_mode?: string | null;
  npu_prefill_chunk_len?: number | null;
  npu_img_pre_resize?: number | null;
  active_model: string | null;
  native_load_id?: string | null;
  model_identifier?: string | null;
  is_vision: boolean;
  is_gguf?: boolean;
  is_local_model?: boolean;
  is_diffusion?: boolean;
  /** Decision-only GGUF: llama-server serves it on /v1/systemone, so Studio shows the Decision console. */
  is_decision?: boolean;
  /** The GGUF's `<arch>.decision.type`, e.g. "lfm3-d1". */
  decision_type?: string | null;
  /** Requested ngl when it differs from applied (a shim without --ngl reports -1). */
  diffusion_requested_ngl?: number | null;
  gguf_variant?: string | null;
  audio_gguf_file?: string | null;
  memory_warning?: string | null;
  gpu_memory_squeezed?: boolean | null;
  gpu_memory_squeeze_cause?: "other" | "own" | "left_over" | null;
  picture_memory?: {
    missing_mib: number;
    cause?: "other" | "own" | "no_room" | null;
    server?: number | null;
  } | null;
  is_audio?: boolean;
  audio_type?: string | null;
  audio_family?: string | null;
  audio_options?: unknown;
  audio_workflows?: string[] | null;
  audio_tools?: string[] | null;
  audio_reference_text?: "required" | "optional" | "unused" | null;
  audio_options_by_workflow?: Record<string, unknown> | null;
  audio_workflow_tasks?: Record<string, string> | null;
  audio_server_task?: string | null;
  audio_separation?: {
    goal: "stems" | "speakers" | "voice" | "restore";
    output: string | null;
  } | null;
  audio_convert_route?: string | null;
  audio_convert?: AudioConvertCaps | null;
  audio_required_inputs?: string[] | null;
  audio_request_inputs?: string[] | null;
  audio_device_fallback?: "cpu" | null;
  audio_music?: unknown;
  audio_clone?: unknown;
  has_audio_input?: boolean;
  has_video_input?: boolean;
  speaks?: boolean;
  chat_audio?: boolean;
  loading: string[];
  loaded: string[];
  serving?: string[];
  serving_checkpoints?: string[];
  serving_quants?: (string | null)[];
  resident_mib?: number | null;
  resident_on_gpu?: boolean | null;
  resident_vulkan_mib?: Record<string, number> | null;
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
  tensor_parallel?: boolean;
  disable_vision?: boolean;
  engram_precision?: string | null;
  vision_disabled_by_user?: boolean;
  vision_needs_gpu?: boolean;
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
  /** 0 = backend chooses. */
  requested_context_length?: number | null;
  gpu_ids?: number[] | null;
  requested_gpu_ids?: number[] | null;
  requested_parallel_slots?: number | null;
  reasoning_budget?: number;
  reasoning_budget_message?: string;
  // biome-ignore lint/style/useNamingConvention: API schema
  requested_reasoning_budget?: number;
  // biome-ignore lint/style/useNamingConvention: API schema
  requested_reasoning_budget_message?: string;
  reasoning_budget_without_reload?: boolean;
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
  spec_drafter_kind?: string | null;
  spec_fallback_reason?: string | null;
  spec_fallback_binary_changed?: boolean | null;
  spec_probe_retry_pending?: boolean | null;
  spec_dflash_retry_pending?: boolean | null;
  spec_dspark_sidecar_absent?: boolean | null;
  spec_dflash_sidecar_absent?: boolean | null;
  tensor_parallel_dropped_by_arch_gate?: boolean | null;
  gpu_placement_paravirtual?: boolean | null;
  audio_probe_pending?: boolean | null;
  diffusion_split_supported?: boolean | null;
}

export interface ApiMonitorEntry {
  id: string;
  endpoint: string;
  method: string;
  model: string;
  server_model?: string | null;
  generates_text?: boolean;
  prompt?: string;
  reply?: string;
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
  live_tok_per_sec?: number | null;
  live_completion_tokens?: number | null;
  stop_reason?: string | null;
}

export interface ApiMonitorQueue {
  capacity: number;
  active: number;
  queued: number;
  free: number;
}

export interface ApiMonitorModel {
  model: string;
  context_length?: number | null;
  queue?: ApiMonitorQueue | null;
}

export interface MonitorActivity {
  sampled_at: number;
  since: number | null;
  window_seconds: number;
  truncated: boolean;
  models: Array<{
    model: string;
    completed: number;
    output_tokens: number;
    missing: number;
    live: number;
    settled: number;
    unmeasured: boolean;
  }>;
}

export interface ApiMonitorResponse {
  activity?: MonitorActivity;
  status: "idle" | "ready" | "generating";
  server_time?: number;
  active_model?: string | null;
  context_length?: number | null;
  active_requests: number;
  queue?: ApiMonitorQueue | null;
  /** Can serve while `active_model` is null; older backends omit it. */
  additional_models?: ApiMonitorModel[];
  /** Only false means disabled; older backends omit it. */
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
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  top_k?: number;
  min_p?: number;
  repetition_penalty?: number;
  presence_penalty?: number;
  seed?: number;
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
  image_generator_build?: "full" | "diffusers" | "sd_cpp";
  confirm_paid_images?: boolean;
  create_image_server?: string;
  temporary_chat?: boolean;
  temporary_chat_draft?: string;
  studio_tool_history?: boolean;
  confirm_tool_calls?: boolean;
  /** "ask" every call, "auto" unsafe only, "off" never, "full" never and no sandbox. Unset = ask. */
  permission_mode?: "ask" | "auto" | "off" | "full";
  sandbox_level?: "high" | "low";
  bypass_permissions?: boolean;
  rag_scope?: {
    kb_id?: string;
    kb_ids?: string[];
    project_id?: string;
    thread_id?: string;
    main_thread_id?: string;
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
  context_overflow?: "error" | "truncate_middle" | "truncate_oldest";
  context_policy?: "checkpoint" | "rolling";
  compaction_headroom_ratio?: number;
  max_tool_calls_per_message?: number;
  tool_call_timeout?: number;
  background_tool_calls?: boolean;
  no_questions?: "skipped" | "queued";
  session_id?: string;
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
  enable_prompt_caching?: boolean | string | null;
  openai_code_exec_container_id?: string | null;
  anthropic_code_exec_container_id?: string | null;
  fast_mode?: boolean | null;
  stream_options?: { include_usage?: boolean } | null;
}

export interface OpenAIChatDelta {
  role?: string;
  /** Magistral streams parts: use extractDeltaText. */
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
    context_tokens?: number;
    prior_tool_prompts?: { input: number; cached: number };
  };
  timings?: Record<string, number>;
  quote_cut?: boolean;
  repeating?: boolean;
  token_limit?: boolean;
  reasoning_checkpoint?: boolean;
  context_truncated?: {
    dropped_messages: number;
    prompt_tokens_before?: number;
    prompt_tokens_after?: number;
    context_length?: number;
    fits: boolean;
    archived_messages?: number;
    recalled_chunks?: number;
    irreducible_tokens?: number;
    latest_turn_tokens?: number;
    latest_turn_exact?: boolean;
    shared_prompt_tokens?: number;
    // Stops repeated refits advancing past evicted turns.
    boundary_messages?: number;
    // absent for a rolling cut
    checkpoint?: boolean;
    checkpoint_started?: boolean;
    manual?: boolean;
    summarized?: boolean;
    summary_source?: "unsloth" | "provider";
    summary_failed?: boolean;
    summary_covered?: number;
    boundary_anchor?: string;
    boundary_headroom_ratio?: number;
    latest_turn_role?: string;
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
