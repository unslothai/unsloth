// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import {
  notifyModelLifecycle,
  withModelLoadNotice,
} from "@/lib/model-lifecycle-events";
import {
  type AudioCppRuntimeStatus,
  isAudioCppFolderId,
} from "../../audio/audio-cpp-catalog";
import { authFetch } from "@/features/auth";
import { listGgufVariants } from "@/features/hub/inventory/api";
import { hubTokenHeader } from "@/features/hub/lib/hub-token-header";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { requestSttDownload } from "@/features/settings/stores/stt-download-prompt-store";
import {
  AUDIO_CPP_STT_MODELS,
  MTMD_STT_MODELS,
  type SttDevice,
  applyDictationDictionary,
  isCuratedSttModel,
  isModelDictationLanguage,
  recordRecentDictation,
  resolveModelDictationLanguage,
  sttContextBody,
  sttListedQuantDownloaded,
  sttModelVariant,
  sttVocabularyHeader,
  useVoiceSettingsStore,
  withSttVariant,
} from "@/features/settings/stores/voice-settings-store";
import { translate } from "@/i18n";
import type { DictationAdapter } from "@assistant-ui/react";
import { toast } from "sonner";
import { withAbort } from "../../hub/lib/abort-signals";
import { encryptProviderApiKey } from "../api/providers-api";
import { getExternalProviderApiKey } from "../external-providers";
import { useExternalProvidersStore } from "../stores/external-providers-store";
import { startDictationLevelMeter } from "./dictation-level";
import { createDictationEvents, createDictationProgress } from "./dictation-progress";
import { type SegmentRecorder, createAudioRecorder } from "./pcm-recorder";
import { SttModelNotDownloadedError, sttRequestError } from "./stt-errors";
// re-export preserves the public dictation entry point
export { SttModelNotDownloadedError } from "./stt-errors";
import {
  beginDictationSession,
  focusDictationOutcome,
} from "./dictation-outcome";
import {
  type StudioDictationSession,
  describeMediaError,
  onMicrophoneLost,
  openDictationMicrophone,
  resolveDictationChatId,
  stopStream,
} from "./studio-web-speech-dictation-adapter";

// Fine timeslice so the buffer is ready the moment a segment is cut or stopped.
const SEGMENT_TIMESLICE_MS = 250;
// Whisper pads to 30s; long dictation cuts at the first pause after 20s or before 30s.
const MIN_SEGMENT_MS = 20_000;
const MAX_SEGMENT_MS = 28_000;
const SILENCE_CUT_MS = 280;
// Raw RMS (0..1) above which a frame counts as speech (well above the room floor after noise suppression).
const VOICE_RMS = 0.015;

// Prefer Opus; the backend decodes any of these with PyAV.
const PREFERRED_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/mp4",
];

function pickMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  for (const type of PREFERRED_MIME_TYPES) {
    if (MediaRecorder.isTypeSupported(type)) return type;
  }
  return undefined;
}

/** Decided by the model: Whisper ids on whisper.cpp, mtmd on llama.cpp, GGUF audio runtime ids
 *  on audiocpp, a custom HF repo on Transformers. */
export type SttEngine = "transformers" | "gguf" | "mtmd" | "audiocpp";

export function sttEngineFor(model: string): SttEngine {
  const id = model.trim();
  if (
    AUDIO_CPP_STT_MODELS.has(id) ||
    isAudioCppFolderId(id) ||
    (!isCuratedSttModel(id) && /-GGUF\/?$/i.test(id))
  )
    return "audiocpp";
  // whisper.cpp is Whisper-only, so the newer ASR models go to llama.cpp.
  if (MTMD_STT_MODELS.has(model.trim())) return "mtmd";
  return isCuratedSttModel(model) ? "gguf" : "transformers";
}

function externalSttLanguage(language: string): string | undefined {
  const normalized = language.trim().replaceAll("_", "-").toLowerCase();
  if (!normalized || normalized === "auto") {
    return undefined;
  }
  return normalized.split("-", 1)[0] || undefined;
}

function dictationFilename(contentType: string): string {
  if (contentType.includes("ogg")) {
    return "dictation.ogg";
  }
  if (contentType.includes("mp4")) {
    return "dictation.m4a";
  }
  if (contentType.includes("wav")) {
    return "dictation.wav";
  }
  return "dictation.webm";
}

async function sttErrorDetail(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  if (body?.detail?.error === "download_busy") {
    const seconds = Number(body.detail.retry_after) || 1;
    return `Another speech-to-text download is running. Try again in ${seconds} ${seconds === 1 ? "second" : "seconds"}.`;
  }
  return formatApiErrorBody(body) ?? `HTTP ${response.status}`;
}

export type TranscriptSegment = { start: number; end: number; text: string };

export async function transcribeAudioBlob(
  blob: Blob,
  options: {
    model?: string;
    language?: string;
    engine?: SttEngine;
    device?: SttDevice;
    contextLength?: number;
    /** package-folder quant; defaults to the saved quant when `model` is also omitted */
    ggufVariant?: string | null;
    providerId?: string;
    vocabulary?: readonly string[];
    signal?: AbortSignal;
    /** Asks for segment timings; called only when the engine reports them. */
    onSegments?: (segments: TranscriptSegment[]) => void;
  } = {},
): Promise<string> {
  const settings = useVoiceSettingsStore.getState();
  const usesExternalEndpoint = options.providerId !== undefined;
  const providerId = options.providerId?.trim() ?? "";
  const model = (
    options.model ??
    (usesExternalEndpoint ? settings.sttProviderModel : settings.sttModel)
  ).trim();
  const languageSetting = options.language ?? settings.dictationLanguage;

  if (usesExternalEndpoint) {
    const providersState = useExternalProvidersStore.getState();
    if (!providersState.connectionsEnabled) {
      throw new Error(
        "Model providers are turned off. Enable them before using custom transcription.",
      );
    }
    if (!providerId || !model) {
      throw new Error(
        "Custom transcription is not configured. Pick a provider and model in Settings → Voice.",
      );
    }
    const form = new FormData();
    form.set("file", blob, dictationFilename(blob.type));
    form.set("provider_id", providerId);
    form.set("model", model);
    form.set("response_format", "json");
    const provider = providersState.providers.find(
      (candidate) => candidate.id === providerId,
    );
    const legacyApiKey = provider?.hasApiKey
      ? ""
      : getExternalProviderApiKey(providerId).trim();
    if (legacyApiKey) {
      form.set(
        "encrypted_api_key",
        await encryptProviderApiKey(legacyApiKey),
      );
    }
    const language = externalSttLanguage(languageSetting);
    if (language) {
      form.set("language", language);
    }
    const response = await authFetch("/api/inference/audio/transcriptions", {
      method: "POST",
      body: form,
      signal: options.signal,
    });
    if (!response.ok) {
      throw sttRequestError(response.status, await sttErrorDetail(response));
    }
    const data = (await response.json()) as { text?: string };
    if (typeof data.text !== "string") {
      throw new Error("The transcription endpoint returned no text.");
    }
    return data.text.trim();
  }

  const language = resolveModelDictationLanguage(model, languageSetting);
  const engine = options.engine ?? sttEngineFor(model);
  // cold sidecars resolve bare rows to their default quant, so the pick travels as `row:variant`
  const variant =
    options.ggufVariant !== undefined
      ? options.ggufVariant
      : options.model === undefined
        ? sttModelVariant(model, settings.sttGgufVariant)
        : null;
  const params = new URLSearchParams({
    model:
      engine === "audiocpp" && variant ? withSttVariant(model, variant) : model,
    fast: "true",
    engine,
  });
  if (language) params.set("language", language);
  params.set("device", options.device ?? settings.sttDevice);
  const context = sttContextBody(
    model,
    engine,
    options.contextLength ?? settings.sttContextLength,
  );
  if (context.context_length !== undefined) {
    params.set("context_length", String(context.context_length));
  }
  if (options.onSegments) params.set("timestamps", "true");
  const response = await authFetch(
    `/api/inference/audio/transcribe/raw?${params.toString()}`,
    {
      method: "POST",
      headers: {
        "Content-Type": blob.type || "application/octet-stream",
        ...(engine === "mtmd" ? sttVocabularyHeader(options.vocabulary) : {}),
      },
      body: blob,
      signal: options.signal,
    },
  );
  if (!response.ok) {
    const detail = await sttErrorDetail(response);
    if (response.status === 501) {
      throw new Error(
        "Speech-to-text is not available on this server. Run `unsloth studio update` to install it.",
      );
    }
    throw sttRequestError(response.status, detail);
  }
  const data = (await response.json()) as {
    text?: string;
    segments?: unknown;
  };
  if (options.onSegments && Array.isArray(data.segments)) {
    const segments = (data.segments as Array<Record<string, unknown>>).flatMap(
      ({ start, end, text }) =>
        typeof start === "number" &&
        typeof end === "number" &&
        Number.isFinite(start) &&
        Number.isFinite(end) &&
        typeof text === "string" &&
        text.trim()
          ? [{ start, end, text: text.trim() }]
          : [],
    );
    if (segments.length > 0) options.onSegments(segments);
  }
  return (data.text ?? "").trim();
}

export interface SttDownloadStatus {
  downloading: boolean;
  model: string | null;
  /** opaque identity of this download attempt */
  download_id?: string | null;
  /** bounded history of attempts that completed successfully */
  completed_download_ids?: string[];
  /** active audiocpp quant; absent for other engines */
  variant?: string | null;
  error: string | null;
  /** whether the user stopped the last download */
  cancelled?: boolean;
  /** cancellation target retained after the worker clears `model` */
  cancelled_model?: string | null;
  bytes_total: number | null;
  bytes_done: number | null;
}

export type WhisperCppProblem =
  | "pending"
  | "not_installed"
  | "incomplete"
  | "failed";

export interface SttEngineStatus {
  available: boolean;
  unavailable_reason?: WhisperCppProblem | null;
  loaded_model: string | null;
  /** resident audiocpp quant; absent for other engines */
  loaded_variant?: string | null;
  loading: boolean;
  device: string | null;
  keep_alive_seconds: number;
  default_model: string | null;
  models: string[];
  downloaded_models: string[];
  download: SttDownloadStatus;
}

export interface SttStatus {
  available: boolean;
  loaded_model: string | null;
  loading: boolean;
  device: string | null;
  keep_alive_seconds: number;
  default_model: string;
  models: string[];
  /** Per-engine state; absent on servers predating the engine split. */
  transformers?: SttEngineStatus;
  gguf?: SttEngineStatus;
  mtmd?: SttEngineStatus;
  audiocpp?: SttEngineStatus;
  /** What the audio.cpp runtime can run; absent on servers predating it. */
  audio_cpp_runtime?: AudioCppRuntimeStatus;
}

// Keep load/unload requests ordered so a new recording cannot race an unload still finishing for the previous one.
let sttLifecycle: Promise<void> = Promise.resolve();

function queueSttLifecycle<T>(operation: () => Promise<T>): Promise<T> {
  const result = sttLifecycle.catch(() => {}).then(operation);
  sttLifecycle = result.then(() => {}, () => {});
  return result;
}

/** Passing a model extends the downloaded check to custom repos. */
export async function fetchSttStatus(
  refreshKey?: number,
  model?: string,
  signal?: AbortSignal,
): Promise<SttStatus> {
  const params = new URLSearchParams();
  if (refreshKey !== undefined) params.set("refresh", String(refreshKey));
  if (model) params.set("model", model);
  const query = params.toString();
  const request = authFetch(
    `/api/inference/audio/stt/status${query ? `?${query}` : ""}`,
    { signal },
  );
  const response = await withAbort(request, signal);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return (await response.json()) as SttStatus;
}

/** Without whisper-server a curated Whisper is served by Transformers, so fall back to it. */
export function resolveSttEngine(
  status: SttStatus,
  model: string,
  engineOverride?: SttEngine,
): SttEngine {
  const preferred = engineOverride ?? sttEngineFor(model);
  if (preferred !== "gguf") return preferred;
  const ggufHas =
    status.gguf?.downloaded_models?.includes(model) ||
    status.gguf?.loaded_model === model;
  const transformersHas =
    status.transformers?.downloaded_models?.includes(model) ||
    status.transformers?.loaded_model === model;
  if (status.transformers?.loaded_model === model) return "transformers";
  if (status.gguf?.available && (ggufHas || !transformersHas)) return "gguf";
  if (status.transformers?.available && transformersHas) return "transformers";
  return status.gguf?.available ? "gguf" : "transformers";
}

/** Voice typing heartbeats this to keep an already loaded model from unloading. */
export async function keepSttModelAlive(
  engine?: SttEngine,
  model?: string,
  keepAliveSeconds?: number,
): Promise<boolean> {
  const params = new URLSearchParams();
  if (engine) params.set("engine", engine);
  if (model) params.set("model", model);
  if (
    typeof keepAliveSeconds === "number" &&
    Number.isFinite(keepAliveSeconds)
  ) {
    params.set("keep_alive_seconds", String(keepAliveSeconds));
  }
  const query = params.size ? `?${params}` : "";
  const response = await authFetch(
    `/api/inference/audio/stt/keepalive${query}`,
    { method: "POST" },
  );
  if (!response.ok) return false;
  const body = (await response.json().catch(() => null)) as {
    held?: boolean;
  } | null;
  return body?.held === true;
}

export function sttEngineStatusFor(
  status: SttStatus,
  model: string,
  engineOverride?: SttEngine,
): SttEngineStatus | undefined {
  const engine = resolveSttEngine(status, model, engineOverride);
  if (engine === "mtmd") return status.mtmd;
  if (engine === "audiocpp") return status.audiocpp;
  if (engine === "gguf" && status.gguf?.available) return status.gguf;
  return status.transformers;
}

export function whisperCppFallbackReason(
  status: SttStatus,
  model: string,
): WhisperCppProblem | null {
  if (sttEngineFor(model) !== "gguf" || !status.transformers?.available) {
    return null;
  }
  return status.gguf?.unavailable_reason ?? null;
}

export async function validateSttModel(
  model: string,
  hfToken?: string,
): Promise<void> {
  const response = await authFetch("/api/inference/audio/stt/validate", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...hubTokenHeader(hfToken),
    },
    body: JSON.stringify({ model }),
  });
  if (!response.ok) {
    throw new Error(await sttErrorDetail(response));
  }
}

/** checks the quant because row status is true for any cached quant; unreadable listings defer to it */
export async function sttQuantDownloaded(
  model: string,
  ggufVariant: string | null | undefined,
  signal?: AbortSignal,
): Promise<boolean> {
  if (!ggufVariant) return true;
  const listing = await listGgufVariants(model, hfApiToken(getHfToken()), {
    signal,
  }).catch(() => null);
  return !listing || sttListedQuantDownloaded(listing, ggufVariant);
}

/** sends audiocpp quant picks; saved keys imply a package, and other engines take none */
function sttVariantBody(
  engine: SttEngine,
  ggufVariant: string | null | undefined,
): { gguf_variant?: string } {
  return engine === "audiocpp" && ggufVariant
    ? // biome-ignore lint/style/useNamingConvention: API schema
      { gguf_variant: ggufVariant }
    : {};
}

export function loadSttModel(
  model: string,
  engine?: SttEngine,
  signal?: AbortSignal,
  device?: SttDevice,
  ggufVariant?: string | null,
  contextLength?: number,
): Promise<void> {
  const resolvedEngine = engine ?? sttEngineFor(model);
  const settings = useVoiceSettingsStore.getState();
  const resolvedDevice = device ?? settings.sttDevice;
  const context = sttContextBody(
    model,
    resolvedEngine,
    contextLength ?? settings.sttContextLength,
  );
  // Announced so the indicator shows the load immediately, as the toast does.
  return queueSttLifecycle(() =>
    withModelLoadNotice("stt", model, async () => {
    const response = await authFetch("/api/inference/audio/stt/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        engine: resolvedEngine,
        device: resolvedDevice,
        ...context,
        ...sttVariantBody(resolvedEngine, ggufVariant),
      }),
      signal,
    });
    if (!response.ok) {
      throw sttRequestError(response.status, await sttErrorDetail(response));
    }
    }),
  );
}

export async function startSttDownload(
  model: string,
  hfToken?: string,
  engine?: SttEngine,
  ggufVariant?: string | null,
): Promise<SttDownloadStatus> {
  const resolvedEngine = engine ?? sttEngineFor(model);
  const response = await authFetch("/api/inference/audio/stt/download", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...hubTokenHeader(hfToken),
    },
    body: JSON.stringify({
      model,
      engine: resolvedEngine,
      ...sttVariantBody(resolvedEngine, ggufVariant),
    }),
  });
  if (!response.ok) {
    throw new Error(await sttErrorDetail(response));
  }
  return (await response.json()) as SttDownloadStatus;
}

/** Partial files stay cached, so restarting resumes. */
export async function cancelSttDownload(
  model: string,
  engine?: SttEngine,
  ggufVariant?: string | null,
  downloadId?: string | null,
): Promise<void> {
  const resolvedEngine = engine ?? sttEngineFor(model);
  const response = await authFetch("/api/inference/audio/stt/download/cancel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      engine: resolvedEngine,
      ...sttVariantBody(resolvedEngine, ggufVariant),
      ...(downloadId ? { download_id: downloadId } : {}),
    }),
  });
  const body = (await response.json().catch(() => null)) as
    | Partial<SttDownloadStatus>
    | null;
  if (!response.ok) {
    throw new Error(formatApiErrorBody(body) ?? `HTTP ${response.status}`);
  }
  if (body?.downloading && body.cancelled === false) {
    throw new Error("The download changed before cancellation completed.");
  }
}

/** `model` scopes the release: another surface can switch the engine meanwhile, so the backend
 *  compares under the sidecar's own lock. */
export function unloadSttModel(
  engine?: SttEngine,
  model?: string,
  options?: { wait?: boolean },
): Promise<{ released?: boolean }> {
  return queueSttLifecycle(async () => {
    const params = new URLSearchParams();
    if (engine) params.set("engine", engine);
    if (model) params.set("model", model);
    // Default drains in-flight transcription; opt out when memory is needed now.
    if (options?.wait === false) params.set("wait", "false");
    const query = params.size ? `?${params}` : "";
    const response = await authFetch(
      `/api/inference/audio/stt/unload${query}`,
      { method: "POST" },
    );
    if (!response.ok) {
      throw new Error(await sttErrorDetail(response));
    }
    notifyModelLifecycle({
      runtime: "stt",
      loading: false,
      model: model ?? null,
    });
    // `released` is false when the backend kept a model it was not asked to unload.
    const body = (await response.json().catch(() => null)) as {
      released?: boolean;
    } | null;
    return { released: body?.released };
  });
}

/** Long recordings split near whisper's 30s window; confirm or discard releases the mic. */
export class StudioModelDictationAdapter implements DictationAdapter {
  private readonly chatId: string | null | undefined;
  private readonly language: string | undefined;
  private readonly detectLanguage: boolean;
  private readonly microphone: MediaStream | null | undefined;

  constructor(
    options: {
      chatId?: string | null;
      language?: string;
      detectLanguage?: boolean;
      /** Pre-opened stream from system-wide voice typing's warm microphone. */
      microphone?: MediaStream | null;
    } = {},
  ) {
    this.chatId = options.chatId;
    this.language = options.language;
    this.detectLanguage = options.detectLanguage === true;
    this.microphone = options.microphone;
  }

  private sessionLanguage(
    model: string,
    external: boolean,
    setting: string,
  ): string {
    // "" omits the language so the model detects it; "auto" means the user's.
    if (this.detectLanguage) {
      return "";
    }
    if (external) {
      return this.language ?? setting;
    }
    return resolveModelDictationLanguage(
      model,
      this.language && isModelDictationLanguage(model, this.language)
        ? this.language
        : setting,
    );
  }

  static isSupported(): boolean {
    return (
      typeof window !== "undefined" &&
      window.isSecureContext &&
      typeof MediaRecorder !== "undefined" &&
      navigator.mediaDevices?.getUserMedia !== undefined
    );
  }

  listen(): StudioDictationSession {
    if (!StudioModelDictationAdapter.isSupported()) {
      throw new Error("Recording is not supported in this browser.");
    }

    // Pin model, language and chat at start so mid-session changes cannot affect later segments.
    const settings = useVoiceSettingsStore.getState();
    const usesExternalEndpoint = settings.dictationEngine === "custom";
    const sessionProviderId = usesExternalEndpoint
      ? settings.sttProviderId.trim()
      : undefined;
    const sessionModel = usesExternalEndpoint
      ? settings.sttProviderModel.trim()
      : settings.sttModel;
    if (usesExternalEndpoint && (!sessionProviderId || !sessionModel)) {
      throw new Error(
        "Custom transcription is not configured. Pick a provider and model in Settings → Voice.",
      );
    }
    const outcome = beginDictationSession();
    const sessionLanguage = this.sessionLanguage(
      sessionModel,
      usesExternalEndpoint,
      settings.dictationLanguage,
    );
    const sessionEngine = usesExternalEndpoint
      ? undefined
      : sttEngineFor(sessionModel);
    const sessionVariant = usesExternalEndpoint
      ? null
      : sttModelVariant(sessionModel, settings.sttGgufVariant);
    const sessionChatId = resolveDictationChatId(this.chatId);
    const hasRecordingBar = this.chatId !== null;
    const sessionVocabulary = settings.dictionary;
    const progress = createDictationProgress();
    const events = createDictationEvents();

    let stream: MediaStream | null = null;
    let ended = false;
    let cancelled = false;
    let finalizing = false;
    let opening = 0;
    const abortController = new AbortController();
    const mimeType = pickMimeType();
    let stopLevelMeter = () => {};
    let onAudioFrame: (rawRms: number, now: number) => void = () => {};

    type Segment = {
      index: number;
      chunks: Blob[];
      startedAt: number;
      voiced: boolean;
      recorder: SegmentRecorder;
    };
    const results: string[] = [];
    const queue: { index: number; blob: Blob }[] = [];
    let failedSegments: { index: number; blob: Blob }[] = [];
    let retryToast: string | number | undefined;
    let worker = false;
    let currentSeg: Segment | null = null;
    let segCounter = 0;
    let pendingRecorders = 0;
    let silenceMs = 0;
    let lastFrameAt = 0;
    let cutting = false;
    let finalCutDone = false;
    let reportedTranscriptionError = false;

    const reportTranscriptionError = (
      error: unknown,
      stage: "preload" | "segment" = "segment",
    ) => {
      if (reportedTranscriptionError || cancelled || ended) return;
      reportedTranscriptionError = true;
      console.error("STT transcription error:", error);
      // undownloaded models require confirmation; never download from dictation
      if (
        !usesExternalEndpoint &&
        error instanceof SttModelNotDownloadedError
      ) {
        requestSttDownload(sessionModel, { ggufVariant: sessionVariant });
        if (stage === "preload") finishSession("cancelled");
        else void session.stop();
        return;
      }
      const message =
        error instanceof Error && error.message
          ? error.message
          : "A recorded segment could not be transcribed.";
      toast.error(message, {
        action: {
          label: "Open Voice settings",
          onClick: () => useSettingsDialogStore.getState().openDialog("voice"),
        },
      });
      if (stage === "preload") void session.stop();
    };

    const buildTranscript = () =>
      results
        .filter((part) => part?.trim())
        .join(" ")
        .trim();

    const finishSession = (
      reason: "stopped" | "cancelled" | "error",
      transcript?: string,
    ) => {
      if (ended) return;
      ended = true;
      stopLevelMeter();
      if (currentSeg && currentSeg.recorder.state !== "inactive") {
        try {
          currentSeg.recorder.stop();
        } catch {
          // Already stopping.
        }
      }
      session.status = { type: "ended", reason };
      progress.setPhase("ended");
      failedSegments = [];
      if (retryToast !== undefined) toast.dismiss(retryToast);
      stopStream(stream);
      stream = null;
      const corrected = transcript ? applyDictationDictionary(transcript) : "";
      if (reason !== "cancelled" && corrected) {
        outcome.transcript = true;
        events.spoke(corrected);
        recordRecentDictation(corrected, sessionChatId);
      }
      events.finish(corrected);
    };

    const maybeComplete = () => {
      if (ended || cancelled || !finalizing || !finalCutDone) return;
      if (pendingRecorders > 0 || queue.length > 0 || worker) return;
      if (failedSegments.length > 0) {
        holdForRetry();
        return;
      }
      const transcript = buildTranscript();
      if (!transcript && progress.get().startedAt !== null) {
        toast.info(translate("settings.voice.dictation.noSpeech"));
      }
      finishSession("stopped", transcript);
    };

    const retryFailedSegments = () => {
      if (ended || failedSegments.length === 0 || worker) return;
      queue.push(...failedSegments.sort((a, b) => a.index - b.index));
      failedSegments = [];
      reportedTranscriptionError = false;
      outcome.failed = false;
      progress.setPhase("transcribing");
      processQueue();
    };

    const holdForRetry = () => {
      progress.setPhase("failed");
      if (hasRecordingBar) return;
      retryToast = toast.error(
        translate("settings.voice.dictation.audioUploadFailed"),
        {
          duration: Number.POSITIVE_INFINITY,
          action: {
            label: translate("settings.voice.dictation.audioUploadRetry"),
            onClick: retryFailedSegments,
          },
          onDismiss: () => {
            if (progress.get().phase === "failed") session.cancel();
          },
        },
      );
    };

    // One upload at a time, so the backend is not flooded.
    const processQueue = () => {
      if (worker || cancelled || ended) return;
      const item = queue.shift();
      if (!item) {
        maybeComplete();
        return;
      }
      worker = true;
      void (async () => {
        try {
          const text = await transcribeAudioBlob(item.blob, {
            model: sessionModel,
            language: sessionLanguage,
            engine: sessionEngine,
            ggufVariant: sessionVariant,
            providerId: sessionProviderId,
            vocabulary: sessionVocabulary,
            signal: abortController.signal,
          });
          if (!cancelled) results[item.index] = text;
        } catch (error) {
          if (!cancelled && !abortController.signal.aborted) {
            failedSegments.push(item);
            outcome.failed = true;
            reportTranscriptionError(error);
          }
        } finally {
          worker = false;
          processQueue();
        }
      })();
    };

    // Never discard audio on RMS: a quiet mic can stay below VOICE_RMS for real speech.
    const enqueueSegment = (index: number, blob: Blob) => {
      if (blob.size > 0) {
        queue.push({ index, blob });
        processQueue();
      } else {
        results[index] = "";
        maybeComplete();
      }
    };

    const startSegment = () => {
      if (ended || cancelled || !stream) return;
      const seg: Segment = {
        index: segCounter++,
        chunks: [],
        startedAt: performance.now(),
        voiced: false,
        recorder: createAudioRecorder(stream, mimeType),
      };
      currentSeg = seg;
      silenceMs = 0;
      seg.recorder.addEventListener("dataavailable", (event) => {
        if (event.data.size > 0) seg.chunks.push(event.data);
      });
      seg.recorder.addEventListener("stop", () => {
        pendingRecorders = Math.max(0, pendingRecorders - 1);
        if (cancelled || ended) {
          maybeComplete();
          return;
        }
        const blob = new Blob(seg.chunks, {
          type: seg.recorder.mimeType || "audio/webm",
        });
        enqueueSegment(seg.index, blob);
      });
      pendingRecorders += 1;
      try {
        seg.recorder.start(SEGMENT_TIMESLICE_MS);
      } catch (error) {
        pendingRecorders = Math.max(0, pendingRecorders - 1);
        if (currentSeg === seg) currentSeg = null;
        throw error;
      }
    };

    const cutSegment = () => {
      const seg = currentSeg;
      if (cutting || !seg || finalizing) return;
      cutting = true;
      const rec = seg.recorder;
      if (rec.state !== "inactive") {
        rec.addEventListener(
          "stop",
          () => {
            cutting = false;
          },
          { once: true },
        );
        try {
          rec.stop();
        } catch {
          cutting = false;
        }
      } else {
        cutting = false;
      }
      startSegment();
    };

    onAudioFrame = (rawRms, now) => {
      const seg = currentSeg;
      if (!seg || finalizing) {
        lastFrameAt = now;
        return;
      }
      if (rawRms > VOICE_RMS) {
        seg.voiced = true;
        silenceMs = 0;
      } else if (lastFrameAt) {
        silenceMs += now - lastFrameAt;
      }
      lastFrameAt = now;
      const duration = now - seg.startedAt;
      const pauseBreak =
        seg.voiced && duration > MIN_SEGMENT_MS && silenceMs > SILENCE_CUT_MS;
      if (!cutting && (pauseBreak || duration > MAX_SEGMENT_MS)) {
        cutSegment();
      }
    };

    const session: StudioDictationSession = {
      status: { type: "starting" },
      progress,
      ...events.subscriptions,
      retry: retryFailedSegments,
      pause: () => {
        if (ended || finalizing || progress.get().phase !== "recording") return;
        opening += 1;
        progress.setPhase("paused");
        stopLevelMeter();
        const seg = currentSeg;
        currentSeg = null;
        lastFrameAt = 0;
        if (seg && seg.recorder.state !== "inactive") seg.recorder.stop();
        stopStream(stream);
        stream = null;
      },
      resume: () => {
        if (ended || finalizing || progress.get().phase !== "paused") return;
        focusDictationOutcome(outcome);
        progress.resume();
        void begin();
      },
      stop: async () => {
        if (!ended && !finalizing) {
          finalizing = true;
          progress.setPhase("transcribing");
          stopLevelMeter();
          const seg = currentSeg;
          if (seg && seg.recorder.state !== "inactive") {
            seg.recorder.addEventListener(
              "stop",
              () => {
                finalCutDone = true;
                maybeComplete();
              },
              { once: true },
            );
            try {
              seg.recorder.stop();
            } catch {
              finalCutDone = true;
              maybeComplete();
            }
          } else {
            finalCutDone = true;
            maybeComplete();
          }
          stopStream(stream);
          stream = null;
        }
        await events.ended;
      },
      cancel: () => {
        if (ended) return;
        if (progress.get().phase === "failed") {
          finishSession("stopped", buildTranscript());
          return;
        }
        cancelled = true;
        finalizing = true;
        abortController.abort();
        finishSession("cancelled");
      },
    };

    const begin = async () => {
      opening += 1;
      const attempt = opening;
      try {
        const opened =
          this.microphone ??
          (await openDictationMicrophone(
            () => !ended && !finalizing && attempt === opening,
          ));
        if (!opened) return;
        stream = opened;
        onMicrophoneLost(stream, () => {
          if (ended || finalizing) return;
          toast.warning(translate("settings.voice.dictation.micDisconnected"));
          void session.stop();
        });
        if (!usesExternalEndpoint && sessionEngine) {
          // The backend never downloads here.
          void loadSttModel(
            sessionModel,
            sessionEngine,
            undefined,
            undefined,
            sessionVariant,
          ).catch((error: unknown) =>
            reportTranscriptionError(error, "preload"),
          );
        }
        stopLevelMeter = startDictationLevelMeter(stream, (rawRms, now) => {
          onAudioFrame(rawRms, now);
        });
        startSegment();
        session.status = { type: "running" };
        progress.start();
        events.speechStarted();
      } catch (error) {
        if (ended || attempt !== opening) return;
        console.error("STT microphone error:", error);
        toast.error(describeMediaError(error));
        if (segCounter > 0) void session.stop();
        else finishSession("error");
      }
    };
    void begin();

    return session;
  }
}
