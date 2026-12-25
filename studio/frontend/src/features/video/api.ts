// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { withBackgroundLoadNotice } from "@/lib/model-lifecycle-events";
import { authFetch } from "@/features/auth";
// Both /download-plan routes share a response model.
import type { DiffusionDownloadPlan, LoraSpecInput } from "@/features/images/api";
import type { CosmosGuardrailStatus } from "./cosmos-guardrail";
import { apiUrl } from "@/lib/api-base";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { parseLoadJson } from "@/lib/multi-model-refusal";
import { withAllowOversizedLoad } from "@/lib/unified-memory-load-refusal";
import type { RestyleStatusLike } from "./restyle-setup";

// `requested` null = left to the backend; `source` is "auto" or "explicit"; `reason` is the tooltip.
export interface VideoResolvedControl {
  value: string | boolean | null;
  // Absent on backends predating the requested/actual split.
  requested?: string | boolean | null;
  source: "auto" | "explicit";
  // "applied" also covers nothing asked. Absent on older backends.
  status?: "applied" | "fell_back" | "unsupported";
  reason: string;
  // "prequant:<repo>/<file>" when a hosted checkpoint was seeded; absent on a runtime quantise.
  artifact?: string | null;
  // int8_attention only (absent on older backends, sd.cpp, MLX): "on" when the kernel engaged.
  engaged?: boolean;
  impl?: string | null;
  modules?: number;
}

export interface VideoGenerationDefaults {
  steps: number;
  guidance: number;
  num_frames: number;
  fps: number;
  fps_range?: [number, number] | null;
  fps_choices?: number[];
  // Absent on older backends.
  min_num_frames?: number | null;
  max_num_frames?: number | null;
  // Valid frame counts are k * frame_step + frame_offset.
  frame_step: number;
  frame_offset: number;
  duration_presets: number[];
  resolution_multiple: number;
  // (width, height) presets the UI offers; the default comes first.
  resolution_presets: Array<[number, number]>;
  // Bounds a size off the presets must fit; absent on backends that accept only the presets.
  custom_size_min_pixels?: number | null;
  custom_size_max_pixels?: number | null;
  custom_size_max_aspect?: number | null;
  // Backend-owned keyframe canvas rule, or null when unsupported.
  canvas_short_edge?: number | null;
  canvas_max_pixels?: number | null;
  // Image-to-video families without that rule take the preset nearest the first frame's aspect.
  canvas_from_presets?: boolean;
  // True when a keyframe keeps the chosen canvas (MiniMax-H3, as the reference workflow does); "Match source" is
  // then only an explicit choice, sent as a size. Absent on older backends.
  keyframe_keeps_canvas?: boolean;
  // The page's Default preset size when it is one of resolution_presets; absent means the first preset.
  default_resolution?: [number, number] | null;
  // Released schedule shifts, or null when unsupported.
  flow_shift?: number | null;
  audio_flow_shift?: number | null;
  supports_audio_flow_shift?: boolean;
}

import type { MultiGpuStatus } from "@/lib/multi-gpu-placement";

export interface VideoStatus {
  resident_load_id?: string | null;
  loaded: boolean;
  /** Per transformer scheme, why the loaded family or card refuses it (null = nothing known); absent on older backends. */
  precision_options?: Record<string, string | null> | null;
  /** The GPU index precision_options was judged on (probe verdicts are per card); null when unknown. */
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
  // Selected GGUF quant; newer backends report it separately from the compute dtype.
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
  // null for bf16.
  transformer_quant?: string | null;
  transformer_quant_backend?: string | null;
  transformer_quant_backend_reason?: string | null;
  // null for dense bf16.
  text_encoder_quant?: string | null;
  has_audio: boolean;
  supports_cfg: boolean;
  supports_keyframes?: boolean;
  // First frame: all i2v families; last: MiniMax-H3 only; older backends: supports_keyframes.
  supports_first_frame?: boolean;
  supports_last_frame?: boolean;
  supports_references?: boolean;
  supports_video_continuation?: boolean;
  h3_task?: string | null;
  defaults?: VideoGenerationDefaults | null;
  // One or two sentences on how the loaded model reads prompts; null when it has no tip.
  prompt_hint?: string | null;
  // Per-control provenance keyed by control name, read by the "Auto: X" badges. Null when
  // nothing is loaded or the backend does not record it.
  // The names are memory_mode, speed_mode, attention_backend, int8_attention and transformer_cache.
  resolved?: Record<string, VideoResolvedControl> | null;
  // A damaged model file the load refused, for a warning toast; absent on older backends.
  load_notice?: string | null;
  // Adapters merged into the denoiser at load (VideoLoadRequest.loras); absent on an older backend.
  baked_loras?: string[];
  baked_lora_specs?: LoraSpecInput[];
  lora_refusal?: string | null;
  lora_fuse?: string | null;
  lora_strength_in_place?: boolean;
  // Multi-card placement and why; null for a one-card load.
  multi_gpu?: MultiGpuStatus | null;
}

export interface VideoGenerateProgress {
  active: boolean;
  // Terminal phases carry the background job's outcome.
  phase?: string | null;
  step: number;
  total: number;
  eta_seconds?: number | null;
  // Small JPEG data URL of the first frame, plus a counter that moves with each one.
  preview?: string | null;
  preview_seq?: number;
  video?: GalleryVideo | null;
  error?: string | null;
  // The job this progress belongs to; absent on older backends.
  video_id?: string | null;
  provider?: string | null;
  // False: the provider goes on making, and charging for, a clip it has taken.
  can_cancel?: boolean | null;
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
  /** Absent on an older backend. */
  error_code?: string | null;
}

export interface VideoLoadRequest {
  model_path: string;
  display_repo_id?: string;
  // Required for gguf / single_file; omitted for a from_pretrained pipeline.
  gguf_filename?: string;
  // Omit to auto-detect from gguf_filename: gguf, single_file (safetensors transformer, any repo)
  // or pipeline (restricted to unsloth/ repos or family bases).
  model_kind?: "gguf" | "single_file" | "pipeline";
  base_repo?: string;
  family_override?: string;
  hf_token?: string;
  // Advanced load-time tuning; omit for the backend's auto defaults.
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
  // Omit for the hardware ladder; "none" pins bf16. GGUF / single-file carry their own.
  transformer_quant?: "none" | "fp8" | "int8" | "nvfp4" | "mxfp8";
  h3_task?: "fl2va" | "ref2va";
  // Omit for automatic. Neither engine shards, so several cards resolve to the one with most free VRAM.
  gpu_ids?: number[];
  // Text-encoder precision. Omit for the family default (the hosted quantized encoder ComfyUI's template matches);
  // "none" keeps the dense bf16 encoder. An explicit scheme is refused with a 409 when the host cannot run it.
  text_encoder_quant?: "none" | "fp8" | "fp8_dynamic" | "int8" | "nvfp4";
  local_files_only?: boolean;
  // Omitted = refuse as usual; withAllowOversizedLoad fills it from the persisted setting.
  allow_oversized_load?: boolean;
  // Catalog ids merged into the bf16 denoiser at load, so a new set or weight needs a reload. Pipeline loads only.
  loras?: LoraSpecInput[];
}

export interface VideoReferenceVideo {
  // Base64/data-URL video file, 2 to 15 seconds.
  video: string;
  // Omitted takes the soundtrack embedded in the file.
  audio?: string;
  // Both endpoints are required together; duration must be 2 to 15s.
  trim_start_seconds?: number;
  trim_end_seconds?: number;
}

export interface VideoGenerateRequest {
  prompt: string;
  /** Sent again with the same id, a request returns the clip it already started. */
  request_id?: string;
  generator?: string;
  connection_options?: Record<string, string>;
  duration_s?: number;
  aspect_ratio?: string;
  // Omitted = the server default (on).
  live_preview?: boolean;
  negative_prompt?: string;
  // Width, height, num_frames and fps default per family; if sent, num_frames is k times frame_step
  // plus 1, width/height a preset or resolution_multiple in custom_size bounds, else 422.
  width?: number;
  height?: number;
  num_frames?: number;
  fps?: number;
  steps?: number;
  guidance?: number;
  seed?: number;
  // Omit both dimensions to match the source aspect.
  first_frame?: string;
  last_frame?: string;
  reference_images?: string[];
  reference_videos?: VideoReferenceVideo[];
  reference_audios?: string[];
  // "max" uses Diffusers' 2048px short-edge policy; "match" uses the clip area.
  reference_image_size?: "match" | "max";
  // Video schedule shift, and the audio one (Diffusers engine only).
  flow_shift?: number;
  audio_flow_shift?: number;
  continuation_video?: string;
  continuation_keep?: VideoContinuationKeep;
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
  // Absent on older clips.
  conditioning?: string | null;
  flow_shift?: number | null;
  audio_flow_shift?: number | null;
  model?: string | null;
  provider?: string | null;
  generator?: string | null;
  connection_options?: Record<string, string> | null;
  aspect_ratio?: string | null;
  // ENGAGED load-time values, so the recipe names its precision after unload. Absent on older sidecars.
  model_kind?: string | null;
  gguf_filename?: string | null;
  transformer_quant?: string | null;
  text_encoder_quant?: string | null;
  memory_mode?: string | null;
  offload_policy?: string | null;
  // Adapters the load baked in; absent on older sidecars.
  baked_loras?: string[];
  created_at: string;
  // Library state, not recipe; absent on older sidecars.
  pinned?: boolean;
  archived?: boolean;
  /** The server's unpinned sort key: the drag key, else the file mtime. */
  order_at?: number | null;
}

// The saved record arrives via getVideoGenerateProgress at phase "completed".
// "queued": a busy engine holds it in the server FIFO; poll getVideoQueue until it starts.
export interface VideoGenerateResponse {
  status: "started" | "queued";
  // Always null (kept for response-shape compatibility).
  video?: GalleryVideo | null;
  // Absent on older backends, which answered a busy engine with a 409.
  video_id?: string;
  // 1-based, 1 = next to start.
  queue_position?: number | null;
  // Seconds until it STARTS; null when unknown.
  eta_seconds?: number | null;
}

// The caller's own waiting jobs; one leaves the list (or reads "starting") once it renders.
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
  can_cancel?: boolean;
  /** USD per second by "<resolution>|<on or off>", where the provider publishes it. */
  second_prices?: Record<string, number>;
}

export type VideoFileSettings = Partial<
  Omit<GalleryVideo, "id" | "url" | "pinned" | "archived" | "order_at" | "provider" | "generator">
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

/** Adds `preview=1` only from a visible page: the server skips all live-preview work for a render
 *  no visible page polls, and resumes at the next poll that asks. */
function withPreviewWatch(url: string): string {
  if (globalThis.document?.visibilityState !== "visible") return url;
  return `${url}${url.includes("?") ? "&" : "?"}preview=1`;
}

/** With `videoId`, a clip that already ended answers with its own outcome even after a
 *  successor took the progress record. */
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
  // This POST only starts the load; load-progress settles the notice. See images.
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
  return parseJson(
    await authFetch("/api/inference/video/download-plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(withAllowOversizedLoad(body)),
    }),
  );
}

/** Returns once accepted: a clip takes minutes and the secure tunnel caps responses near 100s. */
export async function generateVideo(
  body: VideoGenerateRequest,
): Promise<VideoGenerateResponse> {
  const response = await authFetch("/api/inference/video/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  // Answers of a proxy or tunnel in front of Studio, which may have taken the clip all the same.
  if ([502, 504, 520, 522, 524].includes(response.status)) {
    throw Object.assign(new Error("Studio did not answer in time."), { unslothTransportFailure: true });
  }
  return parseJson(response);
}

/** `running`: the clips connections are making, beside whatever renders here. */
export async function getVideoQueueState(
  signal?: AbortSignal,
): Promise<{ jobs: VideoQueueJob[]; running: VideoCloudRunning[] }> {
  const body = await parseJson<{ jobs?: VideoQueueJob[]; running?: VideoCloudRunning[] }>(
    await authFetch("/api/inference/video/queue", { signal }),
  );
  return { jobs: body.jobs ?? [], running: body.running ?? [] };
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

/** Best-effort: stops at the next step boundary; the caller maps the sentinel to a 409.
 *  With `videoId`, drops that queued job instead. */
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

export async function unloadVideoModel(): Promise<VideoStatus> {
  return parseJson(await authFetch("/api/inference/video/unload", { method: "POST" }));
}

export interface VideoGalleryPage {
  videos: GalleryVideo[];
  has_more: boolean;
}

/** `archived`: false is the strip, true is the archive. */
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

/** Pin/unpin or archive/restore one clip; omitted flags are left alone. Returns the new record. */
/** `afterId` null = front. The server also decides the pin. */
export async function moveGalleryVideo(id: string, afterId: string | null): Promise<GalleryVideo> {
  return parseJson(
    await authFetch(`/api/inference/video/gallery/${id}/move`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ after_id: afterId }),
    }),
  );
}

export async function addGalleryVideoToProject(
  id: string,
  projectId: string,
): Promise<{ path: string; already: boolean }> {
  return parseJson(
    await authFetch(`/api/inference/video/gallery/${id}/project`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_id: projectId }),
    }),
  );
}

export async function setGalleryVideoFlags(
  id: string,
  flags: { pinned?: boolean; archived?: boolean },
): Promise<GalleryVideo> {
  return parseJson(
    await authFetch(`/api/inference/video/gallery/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(flags),
    }),
  );
}

export async function deleteGalleryVideo(id: string): Promise<void> {
  const res = await authFetch(`/api/inference/video/gallery/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await readFastApiError(res));
}

export async function clearVideoGallery(): Promise<void> {
  const res = await authFetch("/api/inference/video/gallery", { method: "DELETE" });
  if (!res.ok) throw new Error(await readFastApiError(res));
}

/** res.blob() would download a whole MP4 before playback and pin it; the file route streams
 * ranges but is bearer-gated, so mint a short-lived signed link. */
export async function fetchGalleryVideoSignedUrl(id: string): Promise<string> {
  const res = await authFetch(
    `/api/inference/video/gallery/${encodeURIComponent(id)}/signed-url`,
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  const body = (await res.json()) as { url?: string };
  if (!body.url) throw new Error("The server returned no video link.");
  // Absolute because consumers bypass authFetch and Tauri resolves relative paths to the webview.
  return apiUrl(body.url);
}

/** Bearer-gated, so hold the bytes in a revocable object URL. */
export async function fetchGalleryVideoThumbnail(
  id: string,
): Promise<{ url: string; bytes: number }> {
  const res = await authFetch(
    `/v1/videos/${encodeURIComponent(id)}/content?variant=thumbnail`,
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  const blob = await res.blob();
  // An empty 200 would cache a card that never renders and end every retry.
  if (blob.size === 0) throw new Error("The thumbnail response was empty.");
  return { url: URL.createObjectURL(blob), bytes: blob.size };
}

/** Server-side transcode for the Download menu (WebM / GIF). The backend 501s with a readable
 *  message when the codec is unavailable. */
export async function fetchGalleryVideoExport(
  id: string,
  format: "webm" | "gif",
): Promise<Blob> {
  const res = await authFetch(
    `/api/inference/video/gallery/${id}/export?format=${format}`,
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  return res.blob();
}

export interface VideoRestyleProgress {
  active: boolean;
  pending?: boolean;
  id?: string;
  phase: string | null;
  // Latent frames done out of total; Cosmos3 makes one per 4 output frames.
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

/** Install whatever Restyle is missing (server, weights); progress arrives through the status. */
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

/** The frames a restyle would use and one of them with its edge control. Runs no model. */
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
