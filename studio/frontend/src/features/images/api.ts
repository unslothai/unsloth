// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { statusAfterUnload, unloadRequest, withBackgroundLoadNotice } from "@/lib/model-lifecycle-events";
// eslint-disable-next-line no-restricted-imports -- leaf import; the UI barrels would cycle.
import { dropVramBudgetRetry, loadVramBudgetSettings, settleVramBudgetSave, setVramBudgetLocked } from "@/features/settings/api/vram-budget";
import { authFetch } from "@/features/auth";
import { requestPlan } from "@/lib/download-folder";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { parseLoadJson } from "@/lib/multi-model-refusal";
import { PADDED_REPLY_HEADER, readPaddedReply } from "@/lib/padded-reply";
import { withAllowOversizedLoad } from "@/lib/unified-memory-load-refusal";
import {
  isMemoryEstimateRefusal,
  MEMORY_REFUSAL_HEADER,
  MemoryEstimateRefusalError,
} from "./lib/memory-refusal";
import { isLoraReloadRefusal, LoraReloadRefusalError } from "./lib/lora-reload";
import type { ExtendCanvas } from "./lib/inpaint-options";
import type { DetailerRecord, DetailerRequest } from "./lib/detailer";
import type { PromptEnhancement } from "./lib/prompt-enhance";
import type { HiresCapability, HiresRequest } from "./lib/hires-choice";
import type { SdControlsCapability } from "./lib/sd-controls";
import type { ShiftControl } from "./lib/shift-choice";

export interface DiffusionResolvedControl {
  value: string | boolean | null;
  requested?: string | boolean | null;
  source: "auto" | "explicit";
  status?: "applied" | "fell_back" | "unsupported";
  reason: string;
  artifact?: string | null;
  replaced?: string | null;
  engaged?: boolean;
  impl?: string | null;
  modules?: number;
}

import type { MultiGpuStatus } from "@/lib/multi-gpu-placement";

export interface DiffusionStatus {
  load_id?: string | null;
  resident_load_id?: string | null;
  model_ref?: string | null;
  chat_swap_available?: boolean;
  chat_swap_model?: string | null;
  loaded: boolean;
  precision_options?: Record<string, string | null> | null;
  text_encoder_options?: Record<string, string | null> | null;
  native_unused_settings?: Record<string, Record<string, string>> | null;
  precision_options_card?: number | null;
  // False: another account's model; nothing else is sent.
  yours?: boolean;
  repo_id: string | null;
  display_repo_id?: string | null;
  resident_mib?: number | null;
  family: string | null;
  supported_families?: string[];
  modular_families?: string[];
  base_repo: string | null;
  device: string | null;
  dtype: string | null;
  model_kind?: string | null;
  // This load's text-to-image start size if unusual (512x512 on CPU).
  default_size?: { width: number; height: number } | null;
  gguf_filename?: string | null;
  component_files?: Record<string, string> | null;
  gguf_variant?: string | null;
  cpu_offload: boolean;
  // Engaged runtime build, not the request; null = GGUF ran as-is.
  transformer_quant?: string | null;
  transformer_stored_precision?: string | null;
  text_encoder_stored_precision?: string | null;
  transformer_quant_backend?: string | null;
  transformer_quant_backend_reason?: string | null;
  text_encoder_quant?: string | null;
  memory_mode?: string | null;
  offload_policy?: string | null;
  denoiser_offload?: string | null;
  speed_mode?: string | null;
  speed_optims?: string[];
  attention_backend?: string | null;
  transformer_cache?: string | null;
  baked_loras?: string[] | null;
  baked_lora_specs?: LoraSpecInput[] | null;
  lora_slots?: number;
  tp_lora?: boolean;
  lora_fuse?: string | null;
  multi_gpu?: MultiGpuStatus | null;
  vae_tiling?: boolean;
  workflows?: string[];
  // Older backends omit it: assume 4 images, RGB, 16 px, 2048.
  conditioning?: DiffusionConditioning | null;
  engine?: string | null;
  fallback_reason?: string | null;
  // UNSLOTH_DIFFUSION_ENGINE pin; a load's engine pick is ignored while set.
  engine_forced?: string | null;
  native_engine_eligible?: boolean;
  gguf_diffusers_allowed?: boolean;
  lora_via_native?: boolean;
  workflows_via_native?: string[];
  supports_lora?: boolean;
  parses_prompt_attention?: boolean | null;
  lora_unavailable_reason?: string | null;
  supports_controlnet?: boolean;
  supports_negative_prompt?: boolean;
  supports_inpaint_only_masked?: boolean;
  // Negative prompt applies above this guidance; null when not gated.
  negative_prompt_min_guidance?: number | null;
  default_negative_prompt?: string | null;
  default_negative_prompt_workflows?: string[];
  supports_guidance?: boolean;
  supports_cfg_interval?: boolean;
  supports_live_preview?: boolean;
  prompt_hint?: string | null;
  samplers?: DiffusionSamplerOption[];
  sd_controls?: SdControlsCapability | null;
  shift_control?: ShiftControl | null;
  textual_inversion?: string | null;
  resolved?: Record<string, DiffusionResolvedControl> | null;
  load_notice?: string | null;
  weights_notice?: string | null;
  slower_notice?: string | null;
  slower_command?: string | null;
  processor_notice?: string | null;
  engine_build?: { name: string; reason: string } | null;
  generation_defaults?: { steps?: number; guidance?: number } | null;
  /** The file says which model it is, so its name does not decide the recipe. */
  generation_defaults_from_header?: boolean;
  supports_prompt_upsampler?: boolean;
  prompt_upsampler_default?: boolean;
  hires?: HiresCapability | null;
  hires_unavailable_reason?: string | null;
  upscale_models?: Array<{ id: string; label: string; scale: number }>;
}

export interface DiffusionSamplerOption {
  id: string;
  label: string;
  schedule_types: string[];
}

export interface DiffusionConditioning {
  // Counts the source image.
  max_condition_images: number;
  alpha: boolean;
  dimension_multiple: number;
  max_output_side: number;
  max_output_pixels: number;
  min_output_pixels?: number;
  reference_resolutions: number[];
  edit_output_resolution?: number | null;
  unified_edit: boolean;
  multi_image_edit?: boolean;
  localized_edit_modes: LocalizedEditMode[];
  restores_unchanged_areas?: boolean;
  notes?: string[];
}

export type LocalizedEditMode = "annotate" | "paint" | "mask";

export interface DiffusionGenerateProgress {
  active: boolean;
  step: number;
  total_steps: number;
  fraction: number;
  eta_seconds: number | null;
  phase?: "waiting" | "enhance" | "encode" | "denoise" | "decode" | null;
  message?: string | null;
  preview?: string | null;
  preview_seq?: number;
  target?: "connection" | null;
  run?: string | null;
  arriving?: number;
  finished?: string[];
}

export interface DiffusionLoadProgress {
  phase:
    | "downloading"
    | "finalizing"
    | "saving_chat_context"
    | "ready"
    | "error"
    | null;
  bytes_downloaded: number;
  bytes_total: number;
  fraction: number;
  error: string | null;
  error_code?: string | null;
}

export interface DiffusionLoadRequest {
  model_path: string;
  display_repo_id?: string;
  pinned_path?: string;
  gguf_filename?: string;
  // Pipelines: only unsloth org repos, official bases or local paths.
  model_kind?: "gguf" | "single_file" | "pipeline";
  base_repo?: string;
  family_override?: string;
  hf_token?: string;
  engine?: "auto" | "diffusers" | "sd_cpp";
  cpu_offload?: boolean;
  text_encoder_file?: string | string[];
  vae_file?: string;
  local_files_only?: boolean;
  download_dir?: string;
  same_folder?: boolean;
  require_cached_text_encoder?: "fp8" | "int8" | null;
  planned_te_bf16_auto?: boolean;
  speed_mode?: "off" | "eager" | "default" | "max";
  transformer_quant?: "auto" | "none" | "off" | "int8" | "fp8" | "nvfp4" | "mxfp8";
  // "none"/"off" pin bf16; omitted: family chooses; 409 if the host can't run it.
  text_encoder_quant?:
    | "auto"
    | "none"
    | "off"
    | "fp8"
    | "fp8_dynamic"
    | "int8"
    | "nvfp4";
  attention_backend?:
    | "auto"
    | "native"
    | "cudnn"
    | "flash"
    | "flash2"
    | "flash3"
    | "flash4"
    | "sage"
    | "xformers"
    | "aiter"
    | "flash_sdpa";
  int8_attention?: "auto" | "on" | "off";
  lora_fuse?: "on" | "off";
  memory_mode?: "auto" | "fast" | "balanced" | "low_vram";
  gpu_ids?: number[];
  transformer_cache?: "off" | "fbcache" | "static";
  // torchao int8/fp8 only take LoRAs baked at load, before quantisation.
  loras?: LoraSpecInput[];
  allow_oversized_load?: boolean;
}

export interface DraftSpec {
  width: number;
  height: number;
  steps: number;
}

export interface DiffusionGenerateRequest {
  prompt: string;
  saved_prompt?: string;
  source_image?: string;
  init_has_marks?: boolean;
  temporary_chat?: string;
  unfinished?: string;
  live_preview?: boolean;
  negative_prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  guidance?: number;
  seed?: number;
  // Seed was drawn here, so server may batch this request with others.
  seed_is_random?: boolean;
  batch_size?: number;
  init_image?: string;
  mask_image?: string;
  strength?: number;
  // only_masked is refused (400) unless supports_inpaint_only_masked.
  mask_blur?: number;
  inpaint_only_masked?: boolean;
  inpaint_padding?: number;
  detailer?: DetailerRequest;
  upscale?: number;
  allow_oversized?: boolean;
  reference_images?: string[];
  workflow?: "edit" | "reference" | "outpaint";
  extend_canvas?: ExtendCanvas;
  reference_resolution?: number;
  localized_edit?: { mode: LocalizedEditMode; image: string };
  loras?: LoraSpecInput[];
  controlnet?: ControlNetSpecInput;
  sampler?: string;
  schedule_type?: string;
  // Send only off their defaults; refused (400) for a model without them.
  prompt_weighting?: boolean;
  clip_skip?: number;
  cfg_rescale?: number;
  variation_seed?: number;
  variation_strength?: number;
  shift?: number;
  base_shift?: number;
  max_shift?: number;
  cfg_interval_end?: number;
  enhance_prompt?: boolean | null;
  hires?: HiresRequest;
  upscale_model?: string | null;
  draft?: DraftSpec;
  snapback?: boolean;
  source_image_id?: string;
  provider_id?: string;
  model?: string;
  connection_options?: Record<string, string>;
  xy?: { x: XYAxisSpec; y?: XYAxisSpec };
}

export interface XYAxisSpec {
  field:
    | "seed" | "steps" | "guidance" | "sampler" | "schedule_type" | "shift" | "base_shift" | "max_shift"
    | "strength" | "clip_skip" | "cfg_rescale" | "variation_seed" | "variation_strength" | "lora_weight"
    | "prompt_sr";
  values: Array<number | string>;
  index?: number;
}

export interface LoraSpecInput {
  id: string;
  weight: number;
}

export interface ControlNetSpecInput {
  id: string;
  image: string;
  control_type: string;
  strength: number;
  guidance_start?: number;
  guidance_end?: number;
}

export interface DiffusionControlNetInfo {
  id: string;
  display_name: string;
  source: "local" | "hub";
  families: string[];
  control_types: string[];
  is_union: boolean;
  size_bytes?: number | null;
  downloaded?: boolean;
}

export interface DiffusionLoraInfo {
  id: string;
  display_name: string;
  source: "local" | "hub";
  format: "safetensors" | "gguf";
  families: string[];
  size_bytes: number;
  weight_default: number;
  fine_tuned?: boolean;
  recommended_steps?: number | null;
  recommended_guidance?: number | null;
  expert_pair?: boolean;
}

export interface ImageSourceRef {
  id?: string;
  key?: string;
}

export interface GalleryImage {
  id: string;
  url: string;
  unfinished?: string | null;
  prompt: string;
  negative_prompt: string | null;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  seed: number;
  batch_seed?: number | null;
  batch_index: number;
  batch_size: number;
  generation_seconds?: number | null;
  generation_count?: number | null;
  warmup_render?: boolean | null;
  model: string | null;
  engine?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
  transformer_quant?: string | null;
  text_encoder_quant?: string | null;
  memory_mode?: string | null;
  offload_policy?: string | null;
  denoiser_offload?: string | null;
  speed_mode?: string | null;
  attention_backend?: string | null;
  transformer_cache?: string | null;
  cpu_offload?: boolean | null;
  schema_version?: number | null;
  baked_loras?: string[];
  loras?: string[];
  controlnet?: string | null;
  workflow?: string | null;
  extend_canvas?: ExtendCanvas | null;
  strength?: number | null;
  upscale?: number | null;
  controlnet_guidance?: string | null;
  reference_image_count?: number | null;
  reference_resolution?: number | null;
  localized_edit?: LocalizedEditMode | null;
  sampler?: string | null;
  schedule_type?: string | null;
  prompt_weighting?: boolean | null;
  clip_skip?: number | null;
  cfg_rescale?: number | null;
  variation_seed?: number | null;
  variation_strength?: number | null;
  shift?: number | null;
  base_shift?: number | null;
  max_shift?: number | null;
  cfg_interval_end?: number | null;
  embeddings?: string[] | null;
  enhanced_prompt?: string | null;
  prompt_enhancement?: PromptEnhancement | null;
  mask_blur?: number | null;
  inpaint_only_masked?: boolean | null;
  inpaint_padding?: number | null;
  detailer?: DetailerRecord | null;
  upscale_model?: string | null;
  draft?: DraftSpec | null;
  hires_scale?: number | null;
  hires_denoise?: number | null;
  hires_steps?: number | null;
  hires_upscaler?: string | null;
  hires_guidance?: number | null;
  hires_base_width?: number | null;
  hires_base_height?: number | null;
  edit_match_source?: boolean | null;
  snapback?: boolean | null;
  sources?: {
    init?: ImageSourceRef;
    mask?: ImageSourceRef;
    marks?: ImageSourceRef;
    viewer_marked?: boolean;
    references?: ImageSourceRef[];
  } | null;
  parent_id?: string | null;
  connection_options?: Record<string, string> | null;
  provider_name?: string | null;
  provider_type?: string | null;
  provider_id?: string | null;
  created_at: number;
  xy_grid?: {
    x: { field: string; index: number | null; values: Array<number | string>; labels: string[] };
    y?: { field: string; index: number | null; values: Array<number | string>; labels: string[] };
    cells: string[];
    cell_width?: number;
    cell_height?: number;
  } | null;
  archived?: boolean;
  order_at?: number | null;
}

export interface DiffusionGenerateResponse {
  images: GalleryImage[];
  grid?: GalleryImage | null;
}

export async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  return (await response.json()) as T;
}

export type ChatImageSwapSetting = { enabled: boolean; managed_by_env: boolean };

export async function chatImageSwapSetting(
  enabled?: boolean,
  signal?: AbortSignal,
): Promise<ChatImageSwapSetting> {
  const options = enabled === undefined ? { signal } : {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
    signal,
  };
  return parseJson(await authFetch("/api/settings/chat-image-swap", options));
}

export async function getDiffusionStatus(
  signal?: AbortSignal,
  options?: { explicitImage?: boolean },
): Promise<DiffusionStatus> {
  const query = options?.explicitImage ? "?explicit_image=true" : "";
  return parseJson(await authFetch(`/api/inference/images/status${query}`, { signal }));
}

export interface ImageModelTools {
  models: Record<string, string[]>;
  nativeOnly: Record<string, string[]>;
}

export async function getImageModelTools(repoIds: string[]): Promise<ImageModelTools> {
  const response = await authFetch("/api/inference/images/model-tools", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_ids: repoIds }),
  });
  const data = await parseJson<{ models?: Record<string, string[]>; native_only?: Record<string, string[]> }>(response);
  return { models: data.models ?? {}, nativeOnly: data.native_only ?? {} };
}

export interface ChatImageModel {
  name: string;
  repo_id: string | null;
  model_path: string;
  model_kind: "gguf" | "single_file" | "pipeline";
  gguf_filename: string | null;
  quant: string | null;
  loaded: boolean;
}

export async function listChatImageModels(edits = false): Promise<ChatImageModel[]> {
  const response = await authFetch(`/api/inference/images/chat-models${edits ? "?edits=true" : ""}`);
  return (await parseJson<{ models: ChatImageModel[] }>(response)).models;
}

export async function getDiffusionLoadProgress(
  signal?: AbortSignal,
): Promise<DiffusionLoadProgress> {
  return parseJson(
    await authFetch("/api/inference/images/load-progress", { signal }),
  );
}

function withPreviewWatch(url: string): string {
  if (globalThis.document?.visibilityState !== "visible") return url;
  try {
    if (globalThis.localStorage?.getItem("unsloth_images_live_preview_off") === "true") return url;
  } catch {
    // storage blocked: keep asking while visible
  }
  return `${url}${url.includes("?") ? "&" : "?"}preview=1`;
}

export async function getGenerateProgress(run?: string): Promise<DiffusionGenerateProgress> {
  const query = run ? `?run=${encodeURIComponent(run)}` : "";
  return parseJson(await authFetch(withPreviewWatch(`/api/inference/images/generate-progress${query}`)));
}

export class VramBudgetSaveError extends Error {
  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : "Failed to save VRAM budget");
    this.name = "VramBudgetSaveError";
  }
}

/** Settle VRAM budget edits first: a load and its download plan snapshot it. */
export async function withSettledVramBudget<T>(run: () => Promise<T>): Promise<T> {
  const budgetSave = settleVramBudgetSave();
  if (!budgetSave) return run();
  setVramBudgetLocked(true);
  try {
    await budgetSave.catch((error: unknown) => {
      dropVramBudgetRetry();
      void loadVramBudgetSettings({ force: true });
      throw new VramBudgetSaveError(error);
    });
    return await run();
  } finally {
    setVramBudgetLocked(false);
  }
}

export async function loadDiffusionModel(body: DiffusionLoadRequest): Promise<DiffusionStatus> {
  return withSettledVramBudget(() =>
    withBackgroundLoadNotice(
      "image",
      body.model_path,
      async () =>
        parseLoadJson<DiffusionStatus>(
          await authFetch("/api/inference/images/load", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(withAllowOversizedLoad(body)),
          }),
        ),
      async (signal) => (await getDiffusionLoadProgress(signal)).phase,
    ),
  );
}

export interface DiffusionDownloadPlan {
  reused_text_encoder?: "fp8" | null;
  planned_te_bf16_auto?: boolean;
  plan_failed?: boolean;
  entries: {
    repo_id: string;
    files: string[];
    bytes: number;
    /** Files that another model on this PC has; not in `bytes`. */
    shared_bytes?: number;
    gguf_filename: string | null;
    checkpoint?: boolean;
    hosted_denoiser?: boolean;
    download_dir?: string | null;
  }[];
  download_dir?: string | null;
  folder_notice?: string | null;
  total_bytes: number;
  required_bytes?: number;
  checkpoint_bytes?: number;
  engine?: "diffusers" | "sd_cpp" | "mlx" | null;
  incompatible_reason?: string | null;
  memory_notice?: string | null;
  incompatible_code?: string | null;
  precision_options?: Record<string, string | null> | null;
  text_encoder_options?: Record<string, string | null> | null;
}

export async function getDiffusionDownloadPlan(
  body: DiffusionLoadRequest,
): Promise<DiffusionDownloadPlan> {
  return parseLoadJson(
    await requestPlan(authFetch, "/api/inference/images/download-plan", withAllowOversizedLoad(body)),
  );
}

export class GenerateResponseLostError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "GenerateResponseLostError";
  }
}

// 524 is Cloudflare's ~100s cap.
const RESPONSE_LOST_STATUSES = new Set([408, 502, 503, 504, 522, 524]);

export function endSequenceWithPage(id: string): (complete: boolean) => void {
  const end = () => {
    void authFetch(
      "/api/inference/images/generate/end-sequence",
      { method: "POST", headers: { "X-Unsloth-Run-Sequence": id }, keepalive: true },
      { retryNetworkErrors: false },
    ).catch(() => undefined);
  };
  const onPageHide = (event: PageTransitionEvent) => {
    if (!event.persisted) end();
  };
  window.addEventListener("pagehide", onPageHide);
  return (complete) => {
    window.removeEventListener("pagehide", onPageHide);
    if (!complete) end();
  };
}

/** The server then refuses the request when another window or device has loaded another model. */
const expectModelQuery = (model?: string | null): string =>
  model ? `?expect_model=${encodeURIComponent(model)}` : "";

/** On GenerateResponseLostError settle the run, don't retry. `more`: server holds next job for next run. */
export async function generateDiffusionImage(
  body: DiffusionGenerateRequest,
  sequence?: { id: string; more: boolean },
  expectModel?: string | null,
): Promise<DiffusionGenerateResponse> {
  let response: Response;
  try {
    // No retry: a re-sent POST re-runs the generation.
    const reply = await authFetch(
      `/api/inference/images/generate${expectModelQuery(expectModel)}`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...PADDED_REPLY_HEADER,
          ...(sequence && { "X-Unsloth-Run-Sequence": sequence.id }),
          ...(sequence?.more && { "X-Unsloth-More-Runs": "1" }),
        },
        body: JSON.stringify(body),
      },
      { retryNetworkErrors: false },
    );
    response = await readPaddedReply(reply);
  } catch (err) {
    throw new GenerateResponseLostError(
      err instanceof Error ? err.message : "Lost connection during image generation",
    );
  }
  if (!response.ok && RESPONSE_LOST_STATUSES.has(response.status)) {
    const detail = await readFastApiError(response);
    // Non-JSON proxy reply: the run may continue.
    if ((response.headers.get("content-type") || "").toLowerCase().includes("application/json")) {
      throw new Error(detail);
    }
    throw new GenerateResponseLostError(detail);
  }
  if (
    !response.ok &&
    isMemoryEstimateRefusal(response.status, response.headers.get(MEMORY_REFUSAL_HEADER))
  ) {
    throw new MemoryEstimateRefusalError(await readFastApiError(response));
  }
  if (!response.ok && isLoraReloadRefusal(response.status, response.headers.get(MEMORY_REFUSAL_HEADER))) {
    throw new LoraReloadRefusalError(await readFastApiError(response));
  }
  return parseJson(response);
}

/** With `sequence` only the run sent with that id stops; without it whatever is drawing does. */
export async function cancelDiffusionGeneration(
  signal?: AbortSignal,
  sequence?: string | null,
): Promise<{ cancelled: boolean }> {
  return parseJson(
    // No retry: a newer run could be cancelled.
    await authFetch(
      "/api/inference/images/generate/cancel",
      { method: "POST", signal, ...(sequence && { headers: { "X-Unsloth-Run-Sequence": sequence } }) },
      { retryNetworkErrors: false },
    ),
  );
}

export type ImageQueueStatus = "queued" | "running" | "done" | "failed" | "cancelled";

export interface ImageQueueJob {
  id: string;
  status: ImageQueueStatus;
  /** 0-based place among queued jobs; null once started. */
  position: number | null;
  place?: number | null;
  prompt: string;
  width: number;
  height: number;
  steps: number | null;
  seed: number | null;
  batch_size: number;
  workflow: string | null;
  loras: string[];
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  image_ids: string[];
  seed_used: number | null;
}

function queueJobs(body: unknown): ImageQueueJob[] {
  const jobs = (body as { jobs?: unknown } | null)?.jobs;
  return Array.isArray(jobs) ? (jobs as ImageQueueJob[]) : [];
}

export async function enqueueDiffusionImage(
  body: DiffusionGenerateRequest,
  expectModel?: string | null,
): Promise<ImageQueueJob> {
  // No retry: a re-sent POST queues the run twice.
  return parseJson(
    await authFetch(
      `/api/inference/images/queue${expectModelQuery(expectModel)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      { retryNetworkErrors: false },
    ),
  );
}

export async function listDiffusionQueue(): Promise<ImageQueueJob[]> {
  return queueJobs(await parseJson(await authFetch("/api/inference/images/queue")));
}

export async function cancelDiffusionQueueJob(id: string): Promise<ImageQueueJob> {
  return parseJson(
    await authFetch(`/api/inference/images/queue/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  );
}

export async function moveDiffusionQueueJob(id: string, index: number): Promise<ImageQueueJob[]> {
  const res = await authFetch(`/api/inference/images/queue/${encodeURIComponent(id)}/move`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ index }),
  });
  return queueJobs(await parseJson(res));
}

export async function clearDiffusionQueue(): Promise<ImageQueueJob[]> {
  const res = await authFetch("/api/inference/images/queue", { method: "DELETE" });
  return queueJobs(await parseJson(res));
}

export async function unloadDiffusionModel(expectedLoadId?: string | null): Promise<DiffusionStatus> {
  return statusAfterUnload<DiffusionStatus>(
    await parseJson(await authFetch("/api/inference/images/unload", unloadRequest(expectedLoadId))),
  );
}

export async function listDiffusionLoras(family?: string, h3Task?: string | null): Promise<DiffusionLoraInfo[]> {
  const task = family && h3Task ? `&h3_task=${encodeURIComponent(h3Task)}` : "";
  const qs = family ? `?family=${encodeURIComponent(family)}${task}` : "";
  const data = await parseJson<{ loras: DiffusionLoraInfo[] }>(
    await authFetch(`/api/models/diffusion-loras${qs}`),
  );
  return data.loras ?? [];
}

export interface GalleryPage {
  images: GalleryImage[];
  has_more: boolean;
}

export async function getGallery(offset = 0, limit = 50, archived = false): Promise<GalleryPage> {
  return parseJson(
    await authFetch(
      `/api/inference/images/gallery?offset=${offset}&limit=${limit}&archived=${archived}`,
    ),
  );
}

export async function getUnfinishedImages(key: string): Promise<GalleryImage[]> {
  return (
    await parseJson<GalleryPage>(await authFetch(`/api/inference/images/gallery?unfinished=${encodeURIComponent(key)}`))
  ).images;
}

export async function setGalleryImageFlags(
  id: string,
  flags: { archived?: boolean },
): Promise<GalleryImage> {
  return parseJson(
    await authFetch(`/api/inference/images/gallery/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(flags),
    }),
  );
}

export async function deleteGalleryImage(
  id: string,
  keepalive = false,
  scope?: "archive",
): Promise<void> {
  const query = scope === "archive" ? "?archived_only=true" : "";
  const res = await authFetch(
    `/api/inference/images/gallery/${id}${query}`,
    { method: "DELETE", keepalive },
  );
  if (!res.ok && res.status !== 404) throw new Error(await readFastApiError(res));
}

export async function clearGallery(): Promise<void> {
  const res = await authFetch("/api/inference/images/gallery", { method: "DELETE" });
  if (!res.ok) throw new Error(await readFastApiError(res));
}

export async function fetchGalleryResponse(url: string): Promise<Response> {
  const res = await authFetch(url);
  if (!res.ok) throw new Error(await readFastApiError(res));
  return res;
}

export async function fetchGalleryBlob(url: string): Promise<Blob> {
  return (await fetchGalleryResponse(url)).blob();
}

/** Callers must revoke the URL. */
export async function fetchGalleryObjectUrl(
  url: string,
): Promise<{ url: string; bytes: number }> {
  const blob = await fetchGalleryBlob(url);
  return { url: URL.createObjectURL(blob), bytes: blob.size };
}

export function galleryThumbnailUrl(url: string, thumb = 256): string {
  return `${url}?thumb=${thumb}`;
}

export interface DiffusionTrainingStartRequest {
  base_model: string;
  model_family?: string | null;
  data_dir: string;
  output_dir: string;
  instance_prompt?: string | null;
  resolution?: number;
  train_steps?: number;
  // > 0 overrides train_steps.
  num_epochs?: number;
  learning_rate?: number;
  train_batch_size?: number;
  gradient_accumulation_steps?: number;
  lora_rank?: number;
  lora_alpha?: number | null;
  lora_target_modules?: string[];
  max_grad_norm?: number;
  seed?: number;
  mixed_precision?: "bf16" | "fp16" | "no";
  gradient_checkpointing?: boolean;
  random_flip?: boolean;
  cfg_dropout?: number;
  lora_dropout?: number;
  flow_shift?: number | "auto";
  lr_scheduler?: string;
  lr_warmup_steps?: number;
  base_precision?: "nf4" | "bf16" | "int8" | "fp8" | "mxfp8" | "auto";
  compile_transformer?: "off" | "on" | "auto";
  block_swap?: "off" | "auto" | number;
  cache_latents?: boolean;
  cache_variants?: number;
  enable_tf32?: boolean;
  bucketing?: boolean;
  save_steps?: number;
  save_total_limit?: number;
  sample_every?: number;
  sample_prompts?: string[];
  // Resumes from output_dir or a checkpoint-<N> dir; train_steps becomes total.
  resume_from_checkpoint?: string | null;
  resumed_from_job_id?: string | null;
  hf_token?: string | null;
}

export interface DiffusionMetricHistory {
  steps: number[];
  loss: number[];
  lr: Array<number | null>;
  grad_norm?: Array<number | null>;
}

export interface DiffusionSampleImage {
  step: number;
  path: string;
  prompt?: string;
  seed?: number | null;
}

export function diffusionSampleUrl(jobId: string, path: string): string {
  return `/api/train/diffusion/runs/${encodeURIComponent(jobId)}/sample?path=${encodeURIComponent(path)}`;
}

export interface DiffusionTrainingStatus {
  active: boolean;
  job_id: string | null;
  status: string;
  message: string;
  step: number;
  total_steps: number;
  loss: number | null;
  avg_loss: number | null;
  learning_rate: number | null;
  grad_norm?: number | null;
  num_images: number | null;
  in_model_load: boolean;
  model_load_stage?: "conditioning" | "transformer" | "quantizing" | null;
  model_load_progress?: {
    done: number;
    total: number;
    unit: "tensors" | "components" | "shards";
    label: string;
  } | null;
  preparation?: { stage?: string | null; done?: number | null; total?: number | null } | null;
  download_progress?: { bytes_done: number; bytes_total: number; label?: string; scope?: "active_files" } | null;
  output_dir: string | null;
  lora_path: string | null;
  ema_path?: string | null;
  started_at: number | null;
  updated_at: number | null;
  catalog_path?: string | null;
  family?: string | null;
  base_model?: string | null;
  instance_prompt?: string | null;
  samples_per_second?: number | null;
  peak_memory_gb?: number | null;
  block_swap?: {
    swapped_blocks?: number;
    total_blocks?: number;
    host_gib?: number;
    pinned_gib?: number;
  } | null;
  checkpoint_path?: string | null;
  checkpoint_step?: number | null;
  resume_blocked_reason?: string | null;
  resumed_from_step?: number | null;
  metric_history?: DiffusionMetricHistory | null;
  samples?: DiffusionSampleImage[];
}

export async function startDiffusionTraining(
  body: DiffusionTrainingStartRequest,
): Promise<{ job_id: string; status: string }> {
  return parseJson(
    await authFetch("/api/train/diffusion/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  );
}

export async function stopDiffusionTraining(save = true): Promise<{ status: string }> {
  return parseJson(
    await authFetch("/api/train/diffusion/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ save }),
    }),
  );
}

export interface DiffusionTrainingRunSummary {
  job_id: string;
  status: string;
  message?: string;
  adapter?: string | null;
  family?: string | null;
  base_model?: string | null;
  step: number;
  total_steps: number;
  avg_loss?: number | null;
  saved: boolean;
  catalog_path?: string | null;
  instance_prompt?: string | null;
  started_at?: number | null;
  ended_at?: number | null;
  output_dir?: string | null;
  can_resume?: boolean;
  checkpoint_step?: number | null;
  checkpoint_path?: string | null;
  resume_blocked_reason?: string | null;
  resumed_from_job_id?: string | null;
  resumed_from_step?: number | null;
}

export interface DiffusionTrainingRunDetail extends DiffusionTrainingRunSummary {
  loss?: number | null;
  samples_per_second?: number | null;
  peak_memory_gb?: number | null;
  num_images?: number | null;
  lora_path?: string | null;
  ema_path?: string | null;
  config?: Record<string, unknown> | null;
  metric_history?: DiffusionMetricHistory | null;
  samples?: DiffusionSampleImage[];
}

export async function listDiffusionTrainingRuns(
  limit = 20,
): Promise<{ runs: DiffusionTrainingRunSummary[] }> {
  return parseJson(await authFetch(`/api/train/diffusion/runs?limit=${limit}`));
}

export async function getDiffusionTrainingRun(
  jobId: string,
): Promise<DiffusionTrainingRunDetail> {
  return parseJson(await authFetch(`/api/train/diffusion/runs/${encodeURIComponent(jobId)}`));
}

export async function getDiffusionTrainingStatusText(): Promise<string> {
  const response = await authFetch("/api/train/diffusion/status");
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  return response.text();
}

export interface DiffusionDatasetSummary {
  name: string;
  path: string;
  image_count: number;
  clip_count?: number;
  caption_count: number;
}

export function datasetItemCount(d: {
  image_count: number;
  clip_count?: number;
}): number {
  return d.image_count + (d.clip_count ?? 0);
}

export interface DiffusionTrainableFamily {
  name: string;
  label: string;
  default_base: string;
  base_repos: string[];
  defaults?: {
    lora_rank?: number;
    learning_rate?: number;
    resolution?: number;
    train_steps?: number;
    train_batch_size?: number;
    mixed_precision?: "bf16" | "fp16" | "no";
    lr_scheduler?: string;
    lr_warmup_steps?: number;
  } | null;
  step_guidance?: { steps: number; items: number; batch_size?: number } | null;
  vram_note?: string | null;
  gated?: boolean | null;
  params?: string | null;
  qlora_vram_gb?: number | null;
  note?: string | null;
  precision_modes?: string[];
  recommended_precision?: string;
  supports_compile?: boolean;
  supports_block_swap?: boolean;
  // Undefined (older backend): true.
  supports_checkpoints?: boolean;
  supports_samples?: boolean;
  is_video?: boolean;
  supports_bucketing?: boolean;
  max_train_batch_size?: number | null;
  deploy_base?: string | null;
  deploy_bases?: Record<string, string>;
  lora_families?: string[];
  base_specs?: Record<
    string,
    {
      params?: string | null;
      qlora_vram_gb?: number | null;
      gated?: boolean | null;
      note?: string | null;
    }
  >;
}

export interface DiffusionTrainingInfo {
  datasets_root: string;
  outputs_root: string;
  datasets: DiffusionDatasetSummary[];
  dataset_names?: string[];
  continuation_dataset_names?: string[];
  families?: DiffusionTrainableFamily[];
}

export async function getDiffusionTrainingInfo(): Promise<DiffusionTrainingInfo> {
  return parseJson(await authFetch("/api/train/diffusion/info"));
}

export interface DiffusionDatasetUploadResult extends DiffusionDatasetSummary {
  uploaded: number;
}

export async function uploadDiffusionDataset(
  name: string,
  files: File[],
  createOnly = false,
  replaceCaptions = false,
): Promise<DiffusionDatasetUploadResult> {
  const form = new FormData();
  form.append("name", name);
  form.append("create_only", createOnly ? "true" : "false");
  form.append("replace_captions", replaceCaptions ? "true" : "false");
  for (const f of files) form.append("files", f);
  return parseJson(
    await authFetch("/api/train/diffusion/dataset", { method: "POST", body: form }),
  );
}

// Missing `kind` (older backends) means "image".
export interface DiffusionDatasetImageRecord {
  filename: string;
  caption: string | null;
  caption_source: "sidecar" | "metadata" | "none";
  kind?: "image" | "clip";
  width: number;
  height: number;
  size_bytes: number;
}

export function imageRecordsOnly(
  records: DiffusionDatasetImageRecord[],
): DiffusionDatasetImageRecord[] {
  return records.filter((r) => (r.kind ?? "image") === "image");
}

export interface DiffusionDatasetImages {
  name: string;
  path: string;
  images: DiffusionDatasetImageRecord[];
  caption_files?: string[];
  metadata_names?: string[];
}

export async function listDiffusionDatasetImages(
  name: string,
): Promise<DiffusionDatasetImages> {
  return parseJson(
    await authFetch(`/api/train/diffusion/dataset/${encodeURIComponent(name)}/images`),
  );
}

export function diffusionDatasetImageUrl(
  name: string,
  filename: string,
  thumb = 256,
): string {
  const q = thumb > 0 ? `?thumb=${thumb}` : "";
  return `/api/train/diffusion/dataset/${encodeURIComponent(name)}/image/${encodeURIComponent(filename)}${q}`;
}

export async function setDiffusionDatasetCaption(
  name: string,
  filename: string,
  caption: string,
): Promise<DiffusionDatasetImageRecord> {
  return parseJson(
    await authFetch(
      `/api/train/diffusion/dataset/${encodeURIComponent(name)}/caption/${encodeURIComponent(filename)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ caption }),
      },
    ),
  );
}

export async function deleteDiffusionDatasetImage(
  name: string,
  filename: string,
): Promise<void> {
  const res = await authFetch(
    `/api/train/diffusion/dataset/${encodeURIComponent(name)}/image/${encodeURIComponent(filename)}`,
    { method: "DELETE" },
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
}

export interface DiffusionDatasetExample {
  id: string;
  label: string;
  repo: string;
  description: string;
  license: string;
  image_cap: number;
  suggested_trigger?: string | null;
}

export async function listDiffusionDatasetExamples(): Promise<DiffusionDatasetExample[]> {
  const data = await parseJson<{ examples: DiffusionDatasetExample[] }>(
    await authFetch("/api/train/diffusion/dataset-examples"),
  );
  return data.examples;
}

export interface DiffusionDatasetImportResult {
  name: string;
  path: string;
  image_count: number;
  clip_count?: number;
  caption_count: number;
  imported: number;
  license: string;
  source_repo: string;
}

export async function importDiffusionDatasetExample(
  id: string,
  name?: string,
): Promise<DiffusionDatasetImportResult> {
  return parseJson(
    await authFetch("/api/train/diffusion/dataset/import-example", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, name }),
    }),
  );
}
