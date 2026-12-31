// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { statusAfterUnload, unloadRequest, withBackgroundLoadNotice } from "@/lib/model-lifecycle-events";
import { authFetch } from "@/features/auth";
import type { DiffusionDownloadPlan, LoraSpecInput } from "@/features/images/api";
import type { CosmosGuardrailStatus } from "./cosmos-guardrail";
import { apiUrl } from "@/lib/api-base";
import { withDownloadFolder } from "@/lib/download-folder";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { parseLoadJson } from "@/lib/multi-model-refusal";
import { withAllowOversizedLoad } from "@/lib/unified-memory-load-refusal";
import type { RestyleStatusLike } from "./restyle-setup";

export interface VideoResolvedControl {
  value: string | boolean | null;
  requested?: string | boolean | null;
  source: "auto" | "explicit";
  status?: "applied" | "fell_back" | "unsupported";
  reason: string;
  artifact?: string | null;
  engaged?: boolean;
  impl?: string | null;
  modules?: number;
}

export interface VideoGenerationDefaults {
  steps: number;
  guidance: number;
  /** What a guided clip gets when its request names no negative prompt. */
  negative_prompt?: string | null;
  /** Every clip runs at steps and guidance above, whatever is asked. */
  fixed_recipe?: boolean;
  from_lora?: boolean;
  num_frames: number;
  fps: number;
  fps_range?: [number, number] | null;
  fps_choices?: number[];
  min_num_frames?: number | null;
  max_num_frames?: number | null;
  // Frame counts: k*frame_step+frame_offset.
  frame_step: number;
  frame_offset: number;
  duration_presets: number[];
  resolution_multiple: number;
  resolution_presets: Array<[number, number]>;
  custom_size_min_pixels?: number | null;
  custom_size_max_pixels?: number | null;
  custom_size_max_aspect?: number | null;
  canvas_short_edge?: number | null;
  canvas_max_pixels?: number | null;
  canvas_from_presets?: boolean;
  keyframe_keeps_canvas?: boolean;
  keyframe_match_source?: boolean;
  default_resolution?: [number, number] | null;
  flow_shift?: number | null;
  audio_flow_shift?: number | null;
  supports_audio_flow_shift?: boolean;
}

import type { MultiGpuStatus } from "@/lib/multi-gpu-placement";

export interface VideoStatus {
  resident_load_id?: string | null;
  model_ref?: string | null;
  loaded: boolean;
  precision_options?: Record<string, string | null> | null;
  text_encoder_options?: Record<string, string | null> | null;
  native_unused_settings?: Record<string, Record<string, string>> | null;
  precision_options_card?: number | null;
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
  engine?: "diffusers" | "sd_cpp" | null;
  gguf_variant?: string | null;
  gguf_filename?: string | null;
  offload_policy?: string | null;
  vae_tiling: boolean;
  memory_mode?: string | null;
  speed_mode?: string | null;
  speed_optims: string[];
  attention_backend?: string | null;
  transformer_cache?: string | null;
  transformer_cache_stats?: {
    mode?: string;
    every?: number;
    planned_skips?: number;
    stats?: { calls?: number; computed?: number; skipped?: number };
  } | null;
  transformer_quant?: string | null;
  transformer_stored_precision?: string | null;
  text_encoder_stored_precision?: string | null;
  transformer_quant_backend?: string | null;
  transformer_quant_backend_reason?: string | null;
  text_encoder_quant?: string | null;
  has_audio: boolean;
  supports_cfg: boolean;
  supports_keyframes?: boolean;
  // First frame: all i2v families; last: MiniMax-H3 only; old backends send supports_keyframes.
  supports_first_frame?: boolean;
  supports_last_frame?: boolean;
  supports_references?: boolean;
  supports_video_continuation?: boolean;
  h3_task?: string | null;
  defaults?: VideoGenerationDefaults | null;
  prompt_hint?: string | null;
  resolved?: Record<string, VideoResolvedControl> | null;
  load_notice?: string | null;
  slower_notice?: string | null;
  slower_command?: string | null;
  processor_notice?: string | null;
  engine_build?: { name: string; reason: string } | null;
  baked_loras?: string[];
  baked_lora_specs?: LoraSpecInput[];
  baked_lora_files?: Record<string, string>;
  lora_refusal?: string | null;
  lora_fuse?: string | null;
  lora_strength_in_place?: boolean;
  lora_change_in_place?: boolean;
  switchable_loras?: string[];
  suggested_lora?: string | null;
  multi_gpu?: MultiGpuStatus | null;
}

export interface VideoGenerateProgress {
  active: boolean;
  phase?: string | null;
  step: number;
  total: number;
  eta_seconds?: number | null;
  phase_seconds?: number | null;
  phase_fraction?: number | null;
  eta_without_decode?: boolean;
  preview?: string | null;
  preview_seq?: number;
  video?: GalleryVideo | null;
  error?: string | null;
  video_id?: string | null;
  provider?: string | null;
  // The provider could not stop it in time: still charged, so it is saved when it comes.
  stopped_late?: boolean;
  can_fetch_again?: boolean;
}

export interface VideoLoadProgress {
  phase:
    | "downloading"
    | "waiting_for_previous_load"
    | "finalizing"
    | "saving_chat_context"
    | "ready"
    | "error"
    | null;
  downloaded_bytes: number;
  expected_bytes?: number | null;
  error?: string | null;
  error_code?: string | null;
}

export interface VideoLoadRequest {
  model_path: string;
  display_repo_id?: string;
  pinned_path?: string;
  gguf_filename?: string;
  model_kind?: "gguf" | "single_file" | "pipeline";
  base_repo?: string;
  family_override?: string;
  hf_token?: string;
  memory_mode?: "auto" | "fast" | "balanced" | "low_vram";
  speed_mode?: "off" | "eager" | "default" | "max";
  attention_backend?:
    | "auto"
    | "native"
    | "sdpa"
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
  transformer_cache?: "off" | "fbcache" | "static";
  transformer_cache_threshold?: number;
  // Omit for hardware ladder; "none" pins bf16. GGUF / single-file have their own.
  transformer_quant?: "none" | "fp8" | "int8" | "nvfp4" | "mxfp8";
  h3_task?: "fl2va" | "ref2va";
  gpu_ids?: number[];
  // Omit for family default; "none" is bf16; unrunnable schemes 409.
  text_encoder_quant?: "none" | "fp8" | "fp8_dynamic" | "int8" | "nvfp4";
  local_files_only?: boolean;
  /** The plan's download_dir; "" is the Models folder. */
  download_dir?: string;
  allow_oversized_load?: boolean;
  loras?: LoraSpecInput[];
}

export interface VideoReferenceVideo {
  // Base64/data-URL video file, 2 to 15s.
  video: string;
  audio?: string;
  // Send both or neither; duration 2 to 15s.
  trim_start_seconds?: number;
  trim_end_seconds?: number;
}

export interface VideoGenerateRequest {
  prompt: string;
  request_id?: string;
  generator?: string;
  connection_options?: Record<string, string>;
  duration_s?: number;
  aspect_ratio?: string;
  live_preview?: boolean;
  negative_prompt?: string;
  // If sent, num_frames is k*frame_step+1; size is preset or fits custom_size and resolution_multiple, else 422.
  width?: number;
  height?: number;
  num_frames?: number;
  fps?: number;
  steps?: number;
  guidance?: number;
  seed?: number;
  // Omit both sizes to keep source aspect.
  first_frame?: string;
  last_frame?: string;
  reference_images?: string[];
  reference_videos?: VideoReferenceVideo[];
  reference_audios?: string[];
  reference_image_size?: "match" | "max";
  flow_shift?: number;
  audio_flow_shift?: number;
  continuation_video?: string;
  continuation_keep?: VideoContinuationKeep;
  continued_from?: string;
}

export type VideoContinuationKeep = "last" | "first";

export interface GalleryVideo {
  id: string;
  url: string;
  prompt: string;
  negative_prompt?: string | null;
  width: number;
  height: number;
  num_frames: number;
  fps: number;
  duration_s: number;
  steps: number | null;
  guidance: number | null;
  seed: number | null;
  has_audio: boolean;
  conditioning?: string | null;
  flow_shift?: number | null;
  audio_flow_shift?: number | null;
  model?: string | null;
  provider?: string | null;
  generator?: string | null;
  connection_options?: Record<string, string> | null;
  aspect_ratio?: string | null;
  // Values that engaged at load, not the requested ones; absent on older sidecars.
  model_kind?: string | null;
  gguf_filename?: string | null;
  transformer_quant?: string | null;
  text_encoder_quant?: string | null;
  memory_mode?: string | null;
  offload_policy?: string | null;
  baked_loras?: string[];
  joined_from?: string[] | null;
  created_at: string;
  archived?: boolean;
  order_at?: number | null;
}

export interface VideoGenerateResponse {
  status: "started" | "queued";
  video?: GalleryVideo | null;
  video_id?: string;
  queue_position?: number | null;
  // Seconds until it STARTS.
  eta_seconds?: number | null;
}

export interface VideoQueueJob {
  video_id: string;
  status: "queued" | "starting" | "failed" | "cancelled";
  queue_position: number | null;
  eta_seconds: number | null;
  prompt: string | null;
  created_at: number;
  source: "page" | "api" | "chat";
  error: string | null;
  provider?: string | null;
}

export interface VideoCloudRunning {
  video_id: string;
  prompt: string;
  created_at: number;
  provider: string;
  generator: string;
  stopped_late?: boolean;
}

export interface ConnectedVideoChoice {
  field: string;
  label: string;
  options: string[];
  default: string;
  hint: string;
}

export interface ConnectedVideoModel {
  provider_id: string;
  provider_name: string;
  provider_type: string;
  id: string;
  label: string;
  note: string;
  durations: number[];
  default_duration: number;
  ratios: string[];
  default_ratio: string;
  choices: ConnectedVideoChoice[];
  supports_first_frame: boolean;
  supports_last_frame: boolean;
  supports_negative_prompt: boolean;
  supports_seed: boolean;
  has_audio: boolean;
  second_prices?: Record<string, number>;
}

export type VideoFileSettings = Partial<
  Omit<GalleryVideo, "id" | "url" | "archived" | "order_at" | "provider" | "generator">
>;

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  return (await response.json()) as T;
}

export async function getVideoStatus(
  signal?: AbortSignal,
): Promise<VideoStatus> {
  return parseJson(await authFetch("/api/inference/video/status", { signal }));
}

export async function getVideoLoadProgress(
  signal?: AbortSignal,
): Promise<VideoLoadProgress> {
  return parseJson(
    await authFetch("/api/inference/video/load-progress", { signal }),
  );
}

function withPreviewWatch(url: string): string {
  if (globalThis.document?.visibilityState !== "visible") return url;
  return `${url}${url.includes("?") ? "&" : "?"}preview=1`;
}

/** With videoId, ended clips report outcomes even after a successor starts. */
export async function getVideoGenerateProgress(
  videoId?: string,
  signal?: AbortSignal,
): Promise<VideoGenerateProgress> {
  const query = videoId ? `?video_id=${encodeURIComponent(videoId)}` : "";
  return parseJson(
    await authFetch(withPreviewWatch(`/api/inference/video/generate-progress${query}`), { signal }),
  );
}

export async function loadVideoModel(body: VideoLoadRequest): Promise<VideoStatus> {
  return withBackgroundLoadNotice(
    "video",
    body.model_path,
    async () =>
      parseLoadJson<VideoStatus>(
        await authFetch("/api/inference/video/load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(withAllowOversizedLoad(body)),
        }),
      ),
    async (signal) => (await getVideoLoadProgress(signal)).phase,
  );
}

export async function getVideoDownloadPlan(
  body: VideoLoadRequest,
): Promise<DiffusionDownloadPlan> {
  return parseLoadJson(
    await authFetch("/api/inference/video/download-plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(withDownloadFolder(withAllowOversizedLoad(body))),
    }),
  );
}

export async function generateVideo(
  body: VideoGenerateRequest,
  expectModel?: string | null,
): Promise<VideoGenerateResponse> {
  const query = expectModel ? `?expect_model=${encodeURIComponent(expectModel)}` : "";
  const response = await authFetch(`/api/inference/video/generate${query}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const unanswered = () =>
    Object.assign(new Error("Studio did not answer in time."), { unslothTransportFailure: true });
  // A proxy's error, or a connection dropped before the body, may still mean the clip was taken.
  if ([502, 504, 520, 522, 524].includes(response.status)) throw unanswered();
  if (!response.ok) return parseJson(response);
  return response.json().catch(() => {
    throw unanswered();
  });
}

export async function getVideoQueueState(
  signal?: AbortSignal,
): Promise<{ jobs: VideoQueueJob[]; running: VideoCloudRunning[]; failedUnseen: VideoCloudRunning[] }> {
  const body = await parseJson<{
    jobs?: VideoQueueJob[];
    running?: VideoCloudRunning[];
    failed_unseen?: VideoCloudRunning[];
  }>(
    await authFetch("/api/inference/video/queue", { signal }),
  );
  return { jobs: body.jobs ?? [], running: body.running ?? [], failedUnseen: body.failed_unseen ?? [] };
}

export async function getVideoQueue(signal?: AbortSignal): Promise<VideoQueueJob[]> {
  return (await getVideoQueueState(signal)).jobs;
}

export async function listConnectedVideoModels(
  signal?: AbortSignal,
): Promise<ConnectedVideoModel[]> {
  const body = await parseJson<{ models: ConnectedVideoModel[] }>(
    await authFetch("/api/inference/video/connected-models", { signal }),
  );
  return body.models ?? [];
}

export async function readVideoSettings(
  file: File,
): Promise<{ settings: VideoFileSettings | null; source: "unsloth" | "comfyui" | null }> {
  const form = new FormData();
  form.append("file", file, file.name);
  return parseJson(
    await authFetch("/api/inference/video/read-settings", { method: "POST", body: form }),
  );
}

export async function cancelVideoGeneration(videoId?: string): Promise<{ cancelled: boolean }> {
  return parseJson(
    await authFetch(
      "/api/inference/video/generate/cancel",
      videoId
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ video_id: videoId }),
          }
        : { method: "POST" },
    ),
  );
}

export async function fetchVideoAgain(videoId: string): Promise<void> {
  await parseJson(
    await authFetch("/api/inference/video/generate/fetch-again", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: videoId }),
    }),
  );
}

export async function unloadVideoModel(expectedLoadId?: string | null): Promise<VideoStatus> {
  return statusAfterUnload<VideoStatus>(
    await parseJson(await authFetch("/api/inference/video/unload", unloadRequest(expectedLoadId))),
  );
}

export interface VideoGalleryPage {
  videos: GalleryVideo[];
  has_more: boolean;
}

export async function getVideoGallery(
  offset = 0,
  limit = 50,
  archived = false,
): Promise<VideoGalleryPage> {
  return parseJson(
    await authFetch(
      `/api/inference/video/gallery?offset=${offset}&limit=${limit}&archived=${archived}`,
    ),
  );
}

export async function setGalleryVideoFlags(
  id: string,
  flags: { archived?: boolean },
): Promise<GalleryVideo> {
  return parseJson(
    await authFetch(`/api/inference/video/gallery/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(flags),
    }),
  );
}

export async function deleteGalleryVideo(
  id: string,
  keepalive = false,
  scope?: "archive",
): Promise<void> {
  const query = scope === "archive" ? "?archived_only=true" : "";
  const res = await authFetch(
    `/api/inference/video/gallery/${id}${query}`,
    { method: "DELETE", keepalive },
  );
  if (!res.ok && res.status !== 404) throw new Error(await readFastApiError(res));
}

export async function fetchGalleryVideoSignedUrl(id: string): Promise<string> {
  const res = await authFetch(
    `/api/inference/video/gallery/${encodeURIComponent(id)}/signed-url`,
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  const body = (await res.json()) as { url?: string };
  if (!body.url) throw new Error("The server returned no video link.");
  // Absolute: Tauri resolves relative URLs to the webview.
  return apiUrl(body.url);
}

export async function fetchGalleryVideoThumbnail(
  id: string,
): Promise<{ url: string; bytes: number }> {
  const res = await authFetch(
    `/v1/videos/${encodeURIComponent(id)}/content?variant=thumbnail`,
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  const blob = await res.blob();
  // An empty 200 would be cached, never retried.
  if (blob.size === 0) throw new Error("The thumbnail response was empty.");
  return { url: URL.createObjectURL(blob), bytes: blob.size };
}

/** Server-side transcode for Download; 501 if the codec is unavailable. */
export async function fetchGalleryVideoExport(
  id: string,
  format: "webm" | "gif",
): Promise<Blob> {
  const res = await authFetch(
    // The browser keeps an export for a year: raise v when exports of the same clip change.
    `/api/inference/video/gallery/${id}/export?format=${format}&v=2`,
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  return res.blob();
}

export interface VideoRestyleProgress {
  active: boolean;
  pending?: boolean;
  id?: string;
  phase: string | null;
  // step, total count latent frames.
  step?: number;
  total?: number;
  num_frames?: number;
  eta_seconds?: number | null;
  error?: string | null;
  video?: GalleryVideo | null;
  seed?: number | null;
}

export type VideoRestyleStatus = RestyleStatusLike;

export interface VideoRestylePreview {
  frames: number;
  seconds: number;
  source_seconds: number | null;
  width: number;
  height: number;
  frame_jpeg: string;
  edges_jpeg: string;
}

export async function fetchCosmosGuardrailStatus(): Promise<CosmosGuardrailStatus> {
  return parseJson(await authFetch("/api/inference/video/cosmos-guardrail"));
}

export async function startCosmosGuardrailInstall(): Promise<CosmosGuardrailStatus> {
  return parseJson(await authFetch("/api/inference/video/cosmos-guardrail/install", { method: "POST" }));
}

export async function fetchVideoRestyleStatus(): Promise<VideoRestyleStatus> {
  return parseJson(await authFetch("/api/inference/video/restyle/status"));
}

export async function startVideoRestyleSetup(hfToken?: string): Promise<VideoRestyleStatus> {
  return parseJson(
    await authFetch("/api/inference/video/restyle/setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(hfToken ? { hf_token: hfToken } : {}),
    }),
  );
}

export async function cancelVideoRestyleSetup(): Promise<{ cancelled: boolean }> {
  return parseJson(
    await authFetch("/api/inference/video/restyle/setup/cancel", { method: "POST" }),
  );
}

function restyleForm(video?: File | null, frames?: File[]): FormData {
  const form = new FormData();
  if (video) form.append("video", video);
  for (const frame of frames ?? []) form.append("frames", frame, frame.name);
  return form;
}

export async function previewVideoRestyle(input: {
  video?: File | null;
  frames?: File[];
}): Promise<VideoRestylePreview> {
  return parseJson(
    await authFetch("/api/inference/video/restyle/preview", {
      method: "POST",
      body: restyleForm(input.video, input.frames),
    }),
  );
}

export async function startVideoRestyle(input: {
  prompt: string;
  seed?: number | null;
  video?: File | null;
  frames?: File[];
}): Promise<VideoRestyleProgress> {
  const form = restyleForm(input.video, input.frames);
  form.append("prompt", input.prompt);
  if (input.seed != null) form.append("seed", String(input.seed));
  return parseJson(
    await authFetch("/api/inference/video/restyle", { method: "POST", body: form }),
  );
}

export async function fetchVideoRestyleProgress(): Promise<VideoRestyleProgress> {
  return parseJson(await authFetch("/api/inference/video/restyle/progress"));
}

export async function cancelVideoRestyle(): Promise<{ cancelled: boolean }> {
  return parseJson(
    await authFetch("/api/inference/video/restyle/cancel", { method: "POST" }),
  );
}

export async function fetchVideoRestyleClip(
  id: string,
  kind: "input" | "control" | "output",
): Promise<Blob> {
  const response = await authFetch(
    `/api/inference/video/restyle/${encodeURIComponent(id)}/${kind}.mp4`,
  );
  if (!response.ok) throw new Error(await readFastApiError(response));
  return response.blob();
}
