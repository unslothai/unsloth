// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthToken } from "@/features/auth";
import { accountTransitionPending } from "@/lib/account-transition";
import { apiUrl } from "@/lib/api-base";
import type { MediaSort } from "@/features/create/wall-sort";
import {
  formatApiErrorBody,
  readFastApiError,
} from "@/lib/format-fastapi-error";
import { readLimitedBlob } from "@/lib/read-limited-blob";
import { PADDED_REPLY_HEADER, readPaddedReply } from "@/lib/padded-reply";
import type { AudioCatalogResponse, AudioSearchResponse } from "./audio-catalog-rows";
import type { ConnectionSpeechModel } from "./speak-connection-models";
import {
  type AudioRunRequest,
  type AudioSourceRef,
  type AudioVoiceCreateRequest,
  buildAudioRunBody,
  buildVoiceCreateBody,
  sourceFileUrl,
  transcribeUrl,
} from "./audio-run-request";

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw await audioApiError(response);
  }
  return (await response.json()) as T;
}

export interface GeneratedAudio {
  data: string;
  format: string;
  sample_rate: number;
  seed?: number | null;
}

export interface GenerateAudioResponse {
  model: string;
  audio: GeneratedAudio;
  clip_id?: string | null;
  choices: { finish_reason: string }[];
  /** Null when the model takes no seed. */
  seed?: number | null;
  /** Not sent, because the model doesn't take them. */
  ignored_options?: string[];
}

export interface GenerateAudioOptions {
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  audio_instructions?: string;
  audio_language?: string;
  seed?: number;
  /** A GGUF audio model's own options; keys come from its status `audio_options` schema. */
  audio_options?: Record<string, boolean | number | string>;
  take?: number;
  group_id?: string;
  part?: boolean;
  signal?: AbortSignal;
}

export interface AudioDownloadPlan {
  entries: {
    repo_id: string;
    files: string[];
    bytes: number;
    gguf_filename: string | null;
    checkpoint?: boolean;
  }[];
  total_bytes: number;
  required_bytes?: number;
  checkpoint_bytes?: number;
}

export async function getAudioDownloadPlan(
  modelPath: string,
  hfToken?: string,
): Promise<AudioDownloadPlan> {
  const response = await authFetch("/api/inference/audio/download-plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_path: modelPath, hf_token: hfToken }),
  });
  return parseJson<AudioDownloadPlan>(response);
}

export async function fetchAudioCatalog(): Promise<AudioCatalogResponse> {
  const response = await authFetch("/api/inference/audio/catalog");
  return parseJson<AudioCatalogResponse>(response);
}

export async function searchAudioModels(query: string): Promise<AudioSearchResponse> {
  const response = await authFetch(
    `/api/inference/audio/search?${new URLSearchParams({ q: query })}`,
  );
  return parseJson<AudioSearchResponse>(response);
}

// The speech model kept beside the chat model; null when it is the active one.
let audioSlotModel: string | null = null;
let audioSlotLabel: string | null = null;
// The model the page shows. The server refuses a run when another window has loaded a different one.
let audioModelShown: string | null = null;

export function setAudioSlotModel(
  model: string | null,
  label: string | null = model,
  shown: string | null = null,
): void {
  audioModelShown = shown;
  audioSlotModel = model;
  audioSlotLabel = model ? label : null;
}

export function audioSlotRoutingId(
  model: string | null | undefined,
): string | null {
  return model && audioSlotModel && model === audioSlotLabel
    ? audioSlotModel
    : null;
}

function withAudioSlotModel<T extends object>(body: T): T {
  return audioSlotModel ? { ...body, model: audioSlotModel } : body;
}

function forShownModel(path: string): string {
  return audioModelShown ? `${path}?expect_model=${encodeURIComponent(audioModelShown)}` : path;
}

let modelRefused: (() => void) | null = null;
export function onAudioModelRefused(listener: () => void): () => void {
  modelRefused = listener;
  return () => {
    if (modelRefused === listener) modelRefused = null;
  };
}

function noteRefusal(reply: Response): Response {
  if (reply.status === 409) modelRefused?.();
  return reply;
}

export async function generateAudio(
  text: string,
  options: GenerateAudioOptions = {},
): Promise<GenerateAudioResponse> {
  const { signal, ...sampling } = options;
  const response = await authFetch(forShownModel("/api/inference/audio/generate"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...PADDED_REPLY_HEADER },
    body: JSON.stringify(
      withAudioSlotModel({
        messages: [{ role: "user", content: text }],
        stream: false,
        ...sampling,
      }),
    ),
    signal,
  });
  return parseJson<GenerateAudioResponse>(noteRefusal(await readPaddedReply(response)));
}

export interface AudioGalleryClip {
  id: string;
  url: string;
  prompt: string;
  model: string;
  audio_type: string;
  sample_rate: number;
  duration_s: number;
  created_at: string;
  archived?: boolean;
  order_at?: number | null;
  /** Older servers omit it; read it through clipWorkflow. */
  workflow?: string | null;
  reference_name?: string | null;
  source_clip_id?: string | null;
  source_input_id?: string | null;
  voice_id?: string | null;
  source_saved?: boolean;
  source_name?: string | null;
  target_builtin?: string | null;
  target_clip_id?: string | null;
  target_input_id?: string | null;
  group_id?: string | null;
  role?: string | null;
  settings?: Record<string, unknown> | null;
}

export interface AudioGalleryListResponse {
  audio: AudioGalleryClip[];
  has_more: boolean;
  next_before_mtime: number | null;
  next_before_id: string | null;
}

export interface AudioGalleryCursor {
  mtime: number;
  id: string;
}

export function audioGalleryCursor(
  page: AudioGalleryListResponse,
): AudioGalleryCursor | null {
  return page.next_before_mtime !== null && page.next_before_id !== null
    ? {
        mtime: page.next_before_mtime,
        id: page.next_before_id,
      }
    : null;
}

export async function listAudioGallery(
  offset: number,
  limit: number,
  before?: AudioGalleryCursor | null,
  archived = false,
): Promise<AudioGalleryListResponse> {
  const cursor = before
    ? `&before_mtime=${encodeURIComponent(before.mtime)}&before_id=${encodeURIComponent(before.id)}`
    : "";
  const response = await authFetch(
    `/api/inference/audio/gallery?offset=${offset}&limit=${limit}&archived=${archived}${cursor}`,
  );
  return parseJson<AudioGalleryListResponse>(response);
}

export async function getAudioClip(
  id: string,
): Promise<AudioGalleryClip | null> {
  const response = await authFetch(
    `/api/inference/audio/gallery/${encodeURIComponent(id)}`,
  );
  return response.status === 404
    ? null
    : parseJson<AudioGalleryClip>(response);
}

export async function setAudioClipFlags(
  id: string,
  flags: { archived?: boolean },
): Promise<AudioGalleryClip> {
  const response = await authFetch(
    `/api/inference/audio/gallery/${encodeURIComponent(id)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(flags),
    },
  );
  return parseJson<AudioGalleryClip>(response);
}

export async function deleteAudioClip(id: string, scope?: "archive"): Promise<void> {
  const query = scope === "archive" ? "?archived_only=true" : "";
  const response = await authFetch(
    `/api/inference/audio/gallery/${encodeURIComponent(id)}${query}`,
    { method: "DELETE" },
  );
  if (!response.ok) throw new Error(await readFastApiError(response));
}

export async function fetchAudioPeaks(
  fileUrl: string,
  signal?: AbortSignal,
): Promise<number[]> {
  const response = await authFetch(`${fileUrl}?peaks=true`, { signal });
  return (await parseJson<{ peaks: number[] }>(response)).peaks;
}

export function fetchGalleryAudioSignedUrl(id: string): Promise<string> {
  return fetchAudioSignedUrl(
    `/api/inference/audio/gallery/${encodeURIComponent(id)}/file`,
  );
}

export async function fetchAudioSignedUrl(
  fileUrl: string,
  signal?: AbortSignal,
): Promise<string> {
  const response = await authFetch(
    fileUrl.replace(/\/file$/, "/signed-url"),
    { signal },
  );
  const body = await parseJson<{ url?: string }>(response);
  if (!body.url) throw new Error("The server returned no audio link.");
  // Media elements bypass authFetch; desktop URLs need the backend origin.
  return apiUrl(body.url);
}

export async function listTranscripts(
  archived = false,
  before?: string | null,
  search = "",
  sort?: MediaSort,
): Promise<{
  transcripts: import("./transcript-stream").TranscriptRecord[];
  next_cursor: string | null;
}> {
  const params = new URLSearchParams({
    archived: String(archived),
    limit: "50",
  });
  if (before) params.set("before", before);
  // The server refuses more.
  if (search) params.set("search", search.slice(0, 200));
  if (sort) {
    params.set("sort", sort.by);
    params.set("ascending", String(sort.ascending));
  }
  return parseJson(
    await authFetch(`/api/inference/audio/transcripts?${params}`),
  );
}

export async function archiveTranscript(
  id: string,
  archived: boolean,
): Promise<void> {
  await parseJson(
    await authFetch(
      `/api/inference/audio/transcripts/${encodeURIComponent(id)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ archived }),
      },
    ),
  );
}

export async function deleteTranscript(
  id: string,
  { keepalive = false }: { keepalive?: boolean } = {},
): Promise<void> {
  await parseJson(
    await authFetch(
      `/api/inference/audio/transcripts/${encodeURIComponent(id)}?archived_only=true`,
      {
        method: "DELETE",
        keepalive,
      },
    ),
  );
}

export async function deleteTranscripts(ids: readonly string[]): Promise<void> {
  await parseJson(
    await authFetch("/api/inference/audio/transcripts", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
    }),
  );
}

/** The status tells an expired upload (404) from a refusal. */
export class AudioApiError extends Error {
  readonly status: number;
  readonly code?: string;
  readonly detail?: unknown;
  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = "AudioApiError";
    this.status = status;
    this.detail = detail;
    const code = (detail as { code?: unknown } | null | undefined)?.code;
    if (typeof code === "string") this.code = code;
  }
}

async function audioApiError(response: Response): Promise<AudioApiError> {
  const copy = response.clone();
  const message = await readFastApiError(response);
  const detail = await copy.json().then(
    (body: { detail?: unknown } | null) => body?.detail,
    () => undefined,
  );
  return new AudioApiError(message, response.status, detail);
}

async function parseAudioJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw await audioApiError(response);
  }
  return (await response.json()) as T;
}

interface AudioInputRecord {
  id: string;
  name: string;
  duration_s: number;
  sample_rate: number;
  channels: number;
  url: string;
  expires_at: string;
}

/** XHR gives upload progress; the caller retries a 401 via authFetch. */
function uploadWithProgress(
  url: string,
  blob: Blob,
  onProgress: (fraction: number | null) => void,
  signal?: AbortSignal,
): Promise<{ status: number; body: unknown }> {
  return new Promise((resolve, reject) => {
    // Same fence as authFetch: mid-switch, the file would be stored under the next account.
    if (accountTransitionPending()) {
      reject(new Error("Another tab is switching accounts; this tab will reload."));
      return;
    }
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl(url));
    const token = getAuthToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.setRequestHeader(
      "Content-Type",
      blob.type || "application/octet-stream",
    );
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) =>
      onProgress(event.lengthComputable ? event.loaded / event.total : null);
    xhr.onload = () => resolve({ status: xhr.status, body: xhr.response });
    xhr.onerror = () =>
      reject(
        new Error("The upload failed. Check the connection and try again."),
      );
    xhr.onabort = () => reject(new DOMException("Aborted", "AbortError"));
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }
    xhr.send(blob);
  });
}

export async function uploadAudioInput(
  blob: Blob,
  name: string,
  options: {
    onProgress?: (fraction: number | null) => void;
    signal?: AbortSignal;
  } = {},
): Promise<AudioInputRecord> {
  const url = `/api/inference/audio/inputs?name=${encodeURIComponent(name.slice(0, 255))}`;
  if (options.onProgress && typeof XMLHttpRequest !== "undefined") {
    const { status, body } = await uploadWithProgress(
      url,
      blob,
      options.onProgress,
      options.signal,
    );
    if (status >= 200 && status < 300) return body as AudioInputRecord;
    if (status !== 401) {
      throw new AudioApiError(
        formatApiErrorBody(body) ?? `Upload failed (${status})`,
        status,
      );
    }
  }
  const response = await authFetch(url, {
    method: "POST",
    headers: { "Content-Type": blob.type || "application/octet-stream" },
    body: blob,
    signal: options.signal,
  });
  return parseAudioJson<AudioInputRecord>(response);
}

/** GET, not HEAD: FastAPI answers HEAD with 405. */
export async function audioFileAlive(
  url: string,
  signal?: AbortSignal,
): Promise<boolean> {
  try {
    const response = await authFetch(url, {
      headers: { Range: "bytes=0-0" },
      cache: "no-store",
      signal,
    });
    void response.body?.cancel().catch(() => undefined);
    return response.status !== 404;
  } catch {
    return true;
  }
}

export const audioInputAlive = (inputId: string): Promise<boolean> =>
  audioFileAlive(sourceFileUrl({ kind: "input", id: inputId }));

async function audioFileResponse(
  url: string,
  signal?: AbortSignal,
): Promise<Response> {
  const response = await authFetch(url, { signal });
  if (!response.ok) {
    throw new AudioApiError(await readFastApiError(response), response.status);
  }
  return response;
}

export async function fetchAudioBlob(
  url: string,
  signal?: AbortSignal,
): Promise<Blob> {
  return (await audioFileResponse(url, signal)).blob();
}

export async function fetchAudioBlobWithin(
  url: string,
  maxBytes: number,
  signal?: AbortSignal,
): Promise<Blob | null> {
  const response = await audioFileResponse(url, signal);
  const length = Number(response.headers.get("content-length"));
  return length > 0 && length <= maxBytes
    ? response.blob()
    : readLimitedBlob(response, maxBytes);
}

interface TranscribeInputResponse {
  text: string;
  language: string | null;
  model: string;
}

export type AudioTranscriptionPurpose = "reference" | "convert" | "edit";

export async function transcribeAudioInput(
  ref: AudioSourceRef,
  body: {
    model: string;
    engine?: string;
    device?: string;
    context_length?: number;
    language?: string;
    purpose?: AudioTranscriptionPurpose;
  },
  signal?: AbortSignal,
): Promise<TranscribeInputResponse> {
  const response = await authFetch(transcribeUrl(ref), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  return parseAudioJson<TranscribeInputResponse>(response);
}

export interface AudioRunResponse {
  clips: {
    id: string;
    role: string;
    url: string;
    sample_rate: number;
    duration_s: number;
    workflow: string;
    seed?: number | null;
  }[];
  group_id: string | null;
  model: string;
  audio: GeneratedAudio | null;
  ignored_options?: string[];
}

export async function runAudio(
  request: AudioRunRequest,
  signal?: AbortSignal,
): Promise<AudioRunResponse> {
  const response = await authFetch(forShownModel("/api/inference/audio/run"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...PADDED_REPLY_HEADER },
    body: JSON.stringify(withAudioSlotModel(buildAudioRunBody(request))),
    signal,
  });
  return parseAudioJson<AudioRunResponse>(noteRefusal(await readPaddedReply(response)));
}

export async function runSpeechOnConnection(
  request: {
    text: string;
    providerId: string;
    model: string;
    voice: string;
    instructions: string | null;
    speed: number;
    take?: number;
    group_id?: string;
  },
  signal?: AbortSignal,
): Promise<AudioRunResponse> {
  const response = await authFetch("/api/inference/audio/run", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...PADDED_REPLY_HEADER },
    body: JSON.stringify({
      workflow: "speak",
      text: request.text,
      provider_id: request.providerId,
      model: request.model,
      voice: request.voice,
      speed: request.speed,
      ...(request.instructions ? { instructions: request.instructions } : {}),
      ...(request.take ? { take: request.take, group_id: request.group_id } : {}),
    }),
    signal,
  });
  return parseAudioJson<AudioRunResponse>(await readPaddedReply(response));
}

export async function fetchOpenAISpeechModels(
  providerId: string,
): Promise<ConnectionSpeechModel[]> {
  const response = await authFetch(
    `/api/providers/${encodeURIComponent(providerId)}/speech-models`,
  );
  return parseJson<ConnectionSpeechModel[]>(response);
}

export interface ConnectionVoice {
  id: string;
  name: string;
}

export async function fetchConnectionVoices(
  providerId: string,
  model = "",
): Promise<ConnectionVoice[]> {
  const query = model ? `?model=${encodeURIComponent(model)}` : "";
  const response = await authFetch(
    `/api/providers/${encodeURIComponent(providerId)}/voices${query}`,
  );
  return parseJson<ConnectionVoice[]>(response);
}

export interface AudioVoice {
  id: string;
  name: string;
  transcript: string | null;
  language: string | null;
  duration_s: number;
  sample_rate: number;
  created_at: string;
  url: string;
  description?: string | null;
  tags?: string[];
}

export async function listVoices(): Promise<AudioVoice[]> {
  const body = await parseAudioJson<{ voices: AudioVoice[] }>(
    await authFetch("/api/inference/audio/voices"),
  );
  return body.voices;
}

export async function createVoice(
  request: AudioVoiceCreateRequest,
): Promise<AudioVoice> {
  return parseAudioJson<AudioVoice>(
    await authFetch("/api/inference/audio/voices", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildVoiceCreateBody(request)),
    }),
  );
}

export async function updateVoice(
  id: string,
  patch: {
    name?: string;
    transcript?: string | null;
    language?: string | null;
    description?: string | null;
    tags?: string[];
  },
): Promise<AudioVoice> {
  return parseAudioJson<AudioVoice>(
    await authFetch(`/api/inference/audio/voices/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  );
}

export async function deleteVoice(id: string): Promise<void> {
  await parseAudioJson(
    await authFetch(`/api/inference/audio/voices/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  );
}
