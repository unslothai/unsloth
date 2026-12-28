// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat";
import type { LoadModelRequest } from "@/features/chat/types/api";
import type { ModelSelectorChangeMeta } from "@/features/model-picker/components/model-selector/types";
import { nativeAudioCheckpointIsLoadable } from "../model-picker/components/model-selector/audio-picker-policy.ts";
import {
  AUDIO_CPP_AUDIO_TYPES,
  AUDIO_CPP_MUSIC_AUDIO_TYPE,
  AUDIO_CPP_MUSIC_MAX_SECONDS,
  AUDIO_CPP_MUSIC_MIN_SECONDS,
  AUDIO_CPP_SEP_AUDIO_TYPE,
  AUDIO_CPP_TTS_AUDIO_TYPE,
  type AudioCppRuntimeStatus,
  audioCppDisplayName,
  AUDIO_CPP_REPO,
  audioCppModelFor,
  isAudioCppFolderId,
} from "./audio-cpp-catalog.ts";

/** Mirrors the backend's model_runtime_problem. */
export function audioCppRuntimeProblem(
  id: string | null | undefined,
  runtime: AudioCppRuntimeStatus | null | undefined,
): string | null {
  const model = audioCppModelFor(id);
  if (!model || model.task === "asr" || !runtime) return null;
  if (!runtime.available) {
    return "The audio runtime is not installed. Run `unsloth studio update` to install it.";
  }
  if (model.needsEspeak && !runtime.espeak) {
    return (
      `${audioCppDisplayName(model.id)} needs an audio runtime built with eSpeak-ng, and the ` +
      "installed one has none. Run `unsloth studio update` to install the Unsloth bundle."
    );
  }
  return null;
}

const DESCRIBED_MUSIC_FAMILIES = new Set(["minimax_music3", "yue2"]);

export function musicNeedsDescription(
  audioType?: string | null,
  audioFamily?: string | null,
): boolean {
  return (
    audioType === "minimax_music3" ||
    (audioType === AUDIO_CPP_MUSIC_AUDIO_TYPE &&
      DESCRIBED_MUSIC_FAMILIES.has(audioFamily ?? ""))
  );
}

export function musicLyricsOptional(
  audioType?: string | null,
  audioFamily?: string | null,
): boolean {
  return audioType === AUDIO_CPP_MUSIC_AUDIO_TYPE && audioFamily === "yue2";
}

export type AudioBusy =
  | "loading"
  | "unloading"
  | "generating"
  | "transcribing"
  | null;

export type AudioGenerationPhase =
  | "preparing"
  | "switching"
  | "generating"
  | "stopping"
  | "finishing"
  | null;

export type AudioGenerationPresentation = {
  status: string;
  actionLabel: string;
  canStop: boolean;
};

export function audioGenerationPresentation(
  phase: AudioGenerationPhase,
  detail?: string | null,
): AudioGenerationPresentation | null {
  switch (phase) {
    case "preparing":
      return {
        status: "Preparing audio…",
        actionLabel: "Preparing…",
        canStop: false,
      };
    case "switching":
      return {
        status: detail || "Switching model…",
        actionLabel: "Stop",
        canStop: true,
      };
    case "generating":
      return {
        status: "Generating audio…",
        actionLabel: "Stop",
        canStop: true,
      };
    case "stopping":
      return {
        status: "Stopping audio…",
        actionLabel: "Stopping…",
        canStop: false,
      };
    case "finishing":
      return {
        status: "Finishing audio…",
        actionLabel: "Finishing…",
        canStop: false,
      };
    case null:
      return null;
  }
}

export type AudioPickTask = "tts" | "stt" | null;
export type AudioCreateMode = "speak" | "transcribe";
export type SttEngine = "transformers" | "gguf" | "mtmd" | "audiocpp";

const TTS_AUDIO_TYPES = new Set([
  "snac",
  "csm",
  "bicodec",
  "dac",
  "higgs_tts2",
  "moss_tts_local",
  "moss_tts_nano",
  "higgs_tts3",
  "minimax_music3",
  AUDIO_CPP_TTS_AUDIO_TYPE,
  AUDIO_CPP_MUSIC_AUDIO_TYPE,
  AUDIO_CPP_SEP_AUDIO_TYPE,
]);
// Audio runtime speech and music are GGUF too, so a status may call them GGUF TTS.
const GGUF_TTS_AUDIO_TYPES = new Set([
  "snac",
  "bicodec",
  "dac",
  AUDIO_CPP_TTS_AUDIO_TYPE,
  AUDIO_CPP_MUSIC_AUDIO_TYPE,
  AUDIO_CPP_SEP_AUDIO_TYPE,
]);
const NATIVE_TTS_AUDIO_TYPES = new Set([
  "higgs_tts2",
  "moss_tts_local",
  "moss_tts_nano",
  "higgs_tts3",
  "minimax_music3",
  AUDIO_CPP_TTS_AUDIO_TYPE,
  AUDIO_CPP_MUSIC_AUDIO_TYPE,
  AUDIO_CPP_SEP_AUDIO_TYPE,
]);
export const MOSS_TTS_FRAMES_PER_SECOND = 12.5;
export const MOSS_TTS_DEFAULT_SECONDS = 15;
export const MOSS_TTS_MAX_FRAMES = 32768;
export const MINIMAX_MUSIC_FRAMES_PER_SECOND = 25;
export const MINIMAX_MUSIC_DEFAULT_SECONDS = 30;
export const MINIMAX_MUSIC_MAX_FRAMES = 9000;
export const MINIMAX_MUSIC_MAX_SECONDS =
  MINIMAX_MUSIC_MAX_FRAMES / MINIMAX_MUSIC_FRAMES_PER_SECOND;

export type NativeAudioInstructionsKind = "scene" | "style" | "voice" | "music";

export function nativeAudioInstructionsKind(
  audioType?: string | null,
): NativeAudioInstructionsKind | null {
  if (audioType === "higgs_tts2") {
    return "scene";
  }
  if (audioType === "moss_tts_local") {
    return "style";
  }
  if (audioType === AUDIO_CPP_TTS_AUDIO_TYPE) {
    return "voice";
  }
  if (
    audioType === "minimax_music3" ||
    audioType === AUDIO_CPP_MUSIC_AUDIO_TYPE
  ) {
    return "music";
  }
  return null;
}

export function musicDurationRange(requiresCuda: boolean): {
  min: number;
  max: number;
} {
  return requiresCuda
    ? { min: 1, max: MINIMAX_MUSIC_MAX_SECONDS }
    : { min: AUDIO_CPP_MUSIC_MIN_SECONDS, max: AUDIO_CPP_MUSIC_MAX_SECONDS };
}

export function audioSamplingControlsApply(audioType?: string | null): boolean {
  return audioType !== AUDIO_CPP_TTS_AUDIO_TYPE && audioType !== "audio_vlm";
}

export function minimaxMusicFramesForSeconds(seconds: number): number {
  const exactFrames = seconds * MINIMAX_MUSIC_FRAMES_PER_SECOND;
  return Math.min(
    MINIMAX_MUSIC_MAX_FRAMES,
    Math.max(
      1,
      Math.floor(
        exactFrames + Number.EPSILON * Math.max(1, Math.abs(exactFrames)),
      ),
    ),
  );
}

export function mossTtsFramesForSeconds(
  seconds: number,
  maxFrames = MOSS_TTS_MAX_FRAMES,
): number {
  return Math.min(
    Math.max(1, Math.floor(maxFrames)),
    Math.max(1, Math.floor(seconds * MOSS_TTS_FRAMES_PER_SECOND)),
  );
}

export function mossTtsMaxFrames(
  audioType?: string | null,
  contextLength?: number | null,
): number | null {
  if (audioType !== "moss_tts_local" && audioType !== "moss_tts_nano") {
    return null;
  }
  const detected = Math.floor(Number(contextLength));
  return Number.isFinite(detected) && detected > 0
    ? detected
    : MOSS_TTS_MAX_FRAMES;
}

export function chatModelReadsAloud(
  status?: Pick<InferenceStatusResponse, "audio_type" | "audio_workflows" | "speaks"> | null,
): boolean {
  return (
    status?.audio_type === "audio_vlm" &&
    status.speaks === true &&
    status.audio_workflows?.includes("speak") === true
  );
}

export function isTtsAudioType(
  audioType?: string | null,
  isGguf = false,
): boolean {
  return Boolean(
    audioType &&
      (isGguf
        ? GGUF_TTS_AUDIO_TYPES.has(audioType)
        : TTS_AUDIO_TYPES.has(audioType)),
  );
}

export function trainedTtsCheckpointIsLoadable(
  audioType?: string | null,
  exportType?: string | null,
): boolean {
  return nativeAudioCheckpointIsLoadable(audioType, exportType);
}

export function trainedTtsCheckpointIsRunnableOnMac(
  audioType?: string | null,
  exportType?: string | null,
): boolean {
  if (exportType === "gguf") return true;
  return Boolean(
    exportType === "merged" &&
      audioType &&
      NATIVE_TTS_AUDIO_TYPES.has(audioType) &&
      audioType !== "minimax_music3",
  );
}

type SttDownloadedStatus = {
  downloaded_models?: readonly string[];
  transformers?: { downloaded_models?: readonly string[] };
  gguf?: { downloaded_models?: readonly string[] };
  mtmd?: { downloaded_models?: readonly string[] };
  audiocpp?: { downloaded_models?: readonly string[] };
};

export interface SttDownloadedArtifact {
  repoId: string;
  sidecarKey: string;
  engine: SttEngine;
}

/** Whisper shares one short key across Transformers and whisper.cpp, so keep the engine. */
export function sttDownloadedArtifacts(
  status: SttDownloadedStatus,
  repoIdForSidecarKey: (sidecarKey: string, engine: SttEngine) => string,
): SttDownloadedArtifact[] {
  const seen = new Set<string>();
  const artifacts: SttDownloadedArtifact[] = [];
  const blocks: readonly [SttEngine, SttDownloadedStatus | undefined][] = [
    ["transformers", status],
    ["transformers", status.transformers],
    ["gguf", status.gguf],
    ["mtmd", status.mtmd],
    ["audiocpp", status.audiocpp],
  ];
  for (const [engine, block] of blocks) {
    for (const sidecarKey of block?.downloaded_models ?? []) {
      const repoId = repoIdForSidecarKey(sidecarKey, engine);
      const normalized = repoId.trim().toLowerCase();
      if (!normalized || seen.has(normalized)) continue;
      seen.add(normalized);
      artifacts.push({ repoId, sidecarKey, engine });
    }
  }
  return artifacts;
}

export function resolveAudioPickTask(
  catalogTask: AudioPickTask,
  pipelineTag?: string | null,
): AudioPickTask {
  return (
    catalogTask ??
    (pipelineTag === "automatic-speech-recognition" ? "stt" : null)
  );
}

export function canTransitionAudioMode(
  busy: AudioBusy,
  generationPhase: AudioGenerationPhase = busy === "generating"
    ? "generating"
    : null,
): boolean {
  return (
    busy === null || (busy === "generating" && generationPhase === "generating")
  );
}

/** Custom-folder GGUF rows use the path; Hub models keep the repo id, as model_identifier may be a cache path. */
export function audioLoadedSelection(
  status:
    | {
        active_model?: string | null;
        model_identifier?: string | null;
        gguf_variant?: string | null;
      }
    | null
    | undefined,
  quantLabel?: (filename: string) => string,
): { id: string | null; variant: string | null } {
  const active = status?.active_model ?? null;
  const id = active
    ? active.includes("/")
      ? active
      : (status?.model_identifier ?? active)
    : null;
  return { id, variant: id ? loadedQuantKey(status?.gguf_variant ?? null, quantLabel) : null };
}

/** Status may echo a quant's file name; picker rows key it by label, e.g. Q4_K_M. */
function loadedQuantKey(
  variant: string | null,
  quantLabel?: (filename: string) => string,
): string | null {
  if (!variant || !quantLabel || !/\.gguf$/i.test(variant.trim())) return variant;
  const path = variant.trim().replace(/\\/g, "/");
  const cut = path.lastIndexOf("/") + 1;
  return `${path.slice(0, cut)}${quantLabel(path.slice(cut)).toUpperCase()}`;
}

export function rememberedModelIsGone(
  id: string,
  inventory: { settled: boolean; error: boolean; available: ReadonlySet<string> },
): boolean {
  if (!inventory.settled || inventory.error) return false;
  if (inventory.available.has(id.toLowerCase())) return false;
  if (!isAudioCppFolderId(id)) return true;
  return (
    !inventory.available.has(AUDIO_CPP_REPO.toLowerCase()) ||
    [...inventory.available].some((listed) => isAudioCppFolderId(listed))
  );
}

export function deleteCoversRememberedModel(
  deletedRepoId: string,
  rememberedId: string,
): boolean {
  const deleted = deletedRepoId.toLowerCase();
  const remembered = rememberedId.toLowerCase();
  return remembered === deleted || remembered.startsWith(`${deleted}/`);
}

/** The local listing lands first, so wait for Hub fetches sent after the delete. */
export function settledDeleteMarkers(
  markers: ReadonlyMap<string, number>,
  inventory: { settled: boolean; error: boolean; refreshStartedAt: number | null },
): string[] {
  const { refreshStartedAt } = inventory;
  if (!inventory.settled || inventory.error || refreshStartedAt === null) return [];
  return [...markers]
    .filter(([, deletedAt]) => refreshStartedAt > deletedAt)
    .map(([repoId]) => repoId);
}

const HUB_REPO_ID_RE = /^[\w.-]+\/[\w.-]+$/;

export function rememberedModelUnavailable(
  id: string,
  inventory: { settled: boolean; error: boolean; available: ReadonlySet<string> },
): boolean {
  return HUB_REPO_ID_RE.test(id) && rememberedModelIsGone(id, inventory);
}

/** Downloads continue after ownership changes, but then their completion must not mutate the main slot. */
export function stagedTtsLoadIsOwned(
  pendingGeneration: number | null,
  currentGeneration: number,
  mode: AudioCreateMode,
): boolean {
  return (
    pendingGeneration !== null &&
    pendingGeneration === currentGeneration &&
    mode === "speak"
  );
}

export function exactGgufLoadSelector(
  meta: Pick<ModelSelectorChangeMeta, "ggufFilename" | "ggufVariant">,
): string | null {
  return meta.ggufFilename ?? meta.ggufVariant ?? null;
}

export function isGgufTtsTarget({
  repoId,
  ggufFilename,
  loadId,
  isGguf,
}: {
  repoId: string;
  ggufFilename?: string | null;
  loadId?: string | null;
  isGguf?: boolean | null;
}): boolean {
  const endsWithGguf = (value: string | null | undefined): boolean =>
    Boolean(value?.toLowerCase().endsWith(".gguf"));
  return Boolean(
    isGguf ||
      ggufFilename ||
      /(?:^|[-/])gguf(?:$|[-/])/i.test(repoId) ||
      endsWithGguf(repoId) ||
      endsWithGguf(loadId),
  );
}

export type MacTtsPickAction = "allow" | "use-gguf-sibling" | "reject";

export function macTtsPickAction({
  isMac,
  isGguf,
  ggufSibling,
  nativeRuntime = false,
  mlxSpeech = false,
}: {
  isMac: boolean;
  isGguf: boolean;
  ggufSibling: string | null;
  nativeRuntime?: boolean;
  mlxSpeech?: boolean;
}): MacTtsPickAction {
  if (!isMac || isGguf || nativeRuntime || mlxSpeech) return "allow";
  return ggufSibling ? "use-gguf-sibling" : "reject";
}

export interface AutoGgufVariant {
  filename: string;
  quant: string;
  size_bytes: number;
  download_size_bytes?: number;
  downloaded?: boolean;
  partial?: boolean;
}

export function selectAutoGgufVariant<T extends AutoGgufVariant>(
  variants: readonly T[],
  defaultVariant: string | null | undefined,
): T | null {
  const exact = variants.filter(
    (variant) => variant.filename.trim().length > 0,
  );
  if (exact.length === 0) return null;
  const downloaded = exact.find(
    (variant) => variant.downloaded === true && variant.partial !== true,
  );
  if (downloaded) return downloaded;
  const normalizedDefault = defaultVariant?.trim().toLowerCase();
  if (normalizedDefault) {
    const preferred = exact.find(
      (variant) =>
        variant.quant.trim().toLowerCase() === normalizedDefault ||
        variant.filename.trim().toLowerCase() === normalizedDefault,
    );
    if (preferred) return preferred;
  }
  return exact[0];
}

export function expectedGgufDownloadBytes(variant: AutoGgufVariant): number {
  const downloadBytes = variant.download_size_bytes;
  return typeof downloadBytes === "number" &&
    Number.isFinite(downloadBytes) &&
    downloadBytes > 0
    ? downloadBytes
    : variant.size_bytes;
}

export async function fetchGalleryWindow<
  C extends { id: string },
  P extends { audio: C[]; has_more: boolean },
  K,
>(
  fetchPage: (limit: number, cursor: K | null) => Promise<P>,
  cursorOf: (page: P) => K | null,
  wanted: number,
  maxPage: number,
  cancelled: () => boolean = () => false,
): Promise<P> {
  let page = await fetchPage(Math.min(wanted, maxPage), null);
  const audio = [...page.audio];
  const seen = new Set(audio.map((clip) => clip.id));
  while (audio.length < wanted && page.has_more && !cancelled()) {
    const cursor = cursorOf(page);
    if (cursor === null) break;
    page = await fetchPage(Math.min(maxPage, wanted - audio.length), cursor);
    if (page.audio.length === 0) break;
    for (const clip of page.audio) {
      if (seen.has(clip.id)) continue;
      seen.add(clip.id);
      audio.push(clip);
    }
  }
  return { ...page, audio };
}

/** Replacing the cache would collapse paginated History on delete. */
export function mergeGalleryPage<T extends { id: string }>(
  page: readonly T[],
  cached: readonly T[],
  removedId?: string,
  hasMore?: boolean,
): { clips: T[]; stitched: boolean } {
  const inPage = new Set(page.map((clip) => clip.id));
  if (page.length === 0) return { clips: [], stitched: false };
  if (hasMore === false) return { clips: [...page], stitched: false };
  const oldestInPage = cached.findIndex(
    (clip) => clip.id === page[page.length - 1].id,
  );
  // Without that boundary an external archive could shift an unseen row into the page.
  if (oldestInPage === -1 && cached.length > 0) {
    return { clips: [...page], stitched: false };
  }
  const scrollback =
    oldestInPage === -1 ? cached : cached.slice(oldestInPage + 1);
  const tail = scrollback.filter(
    (clip) => !inPage.has(clip.id) && clip.id !== removedId,
  );
  return { clips: [...page, ...tail], stitched: tail.length > 0 };
}

export function persistedClipForGeneration<T extends { id: string }>(
  clipId: string | null | undefined,
  refreshed: readonly T[],
): T | null {
  return clipId ? (refreshed.find((clip) => clip.id === clipId) ?? null) : null;
}

/** Legacy dictation keys name a Transcribe row's folder; id case differs. */
export function sttSameModel(
  selectedRepo: string,
  loadedModel: string,
  sidecarKeyFor: (repoId: string) => string,
  engine?: SttEngine | null,
  repoIdForSidecarKey?: (sidecarKey: string, engine?: SttEngine) => string,
): boolean {
  if (loadedModel === sidecarKeyFor(selectedRepo)) return true;
  if (!repoIdForSidecarKey) return false;
  const rowId = (id: string) =>
    repoIdForSidecarKey(id, engine ?? undefined).trim().toLowerCase();
  return rowId(loadedModel) === rowId(sidecarKeyFor(selectedRepo));
}

export function sttSelectionReady(
  selectedRepo: string | null,
  loadedModel: string | null,
  sidecarKeyFor: (repoId: string) => string,
  selectedEngine?: SttEngine | null,
  loadedEngine?: SttEngine | null,
  repoIdForSidecarKey?: (sidecarKey: string, engine?: SttEngine) => string,
): boolean {
  return Boolean(
    selectedRepo &&
      loadedModel &&
      sttSameModel(
        selectedRepo,
        loadedModel,
        sidecarKeyFor,
        loadedEngine ?? selectedEngine,
        repoIdForSidecarKey,
      ) &&
      (!selectedEngine || !loadedEngine || selectedEngine === loadedEngine),
  );
}

export function audioEjectAvailable({
  mode,
  busy,
  hasValue,
  showLastPageModel,
  sttReady,
}: {
  mode: string;
  busy: AudioBusy;
  hasValue: boolean;
  showLastPageModel: boolean;
  sttReady: boolean;
}): boolean {
  if (!hasValue || busy === "loading" || busy === "unloading" || showLastPageModel) return false;
  return mode !== "transcribe" || sttReady;
}

export function sttEjectSucceeded(released: boolean | undefined): boolean {
  return released !== false;
}

type SttEngineResidency = {
  loaded_model?: string | null;
  loading?: boolean;
  available?: boolean | null;
};

type SttResidencyStatus = SttEngineResidency & {
  transformers?: SttEngineResidency;
  gguf?: SttEngineResidency;
  mtmd?: SttEngineResidency;
  audiocpp?: SttEngineResidency;
};

export function resolveSttLoadedModel(
  status: SttResidencyStatus,
  selectedEngine: SttEngine | null,
  preserveSelected: boolean,
): string | null {
  return (
    resolveSttResidency(status, selectedEngine, preserveSelected)?.model ?? null
  );
}

export interface SttResidency {
  model: string;
  engine: SttEngine;
}

export function resolveSttResidency(
  status: SttResidencyStatus,
  selectedEngine: SttEngine | null,
  preserveSelected: boolean,
): SttResidency | null {
  // Without whisper-server, a whisper.cpp pick's residency is under Transformers.
  const selectedStatus =
    selectedEngine === "transformers" ||
    (selectedEngine === "gguf" && status.gguf?.available === false)
      ? (status.transformers ?? status)
      : selectedEngine
        ? status[selectedEngine]
        : undefined;
  if (selectedStatus?.loaded_model && selectedEngine) {
    return { model: selectedStatus.loaded_model, engine: selectedEngine };
  }
  if (selectedEngine && (preserveSelected || selectedStatus?.loading)) {
    return null;
  }
  const transformersModel =
    status.transformers?.loaded_model ?? status.loaded_model;
  if (transformersModel)
    return { model: transformersModel, engine: "transformers" };
  if (status.gguf?.loaded_model) {
    return { model: status.gguf.loaded_model, engine: "gguf" };
  }
  if (status.mtmd?.loaded_model) {
    return { model: status.mtmd.loaded_model, engine: "mtmd" };
  }
  if (status.audiocpp?.loaded_model) {
    return { model: status.audiocpp.loaded_model, engine: "audiocpp" };
  }
  return null;
}

export function reconcileSttSelection({
  selectedRepo,
  loadedModel,
  loadedEngine,
  preservePending,
  sidecarKeyFor,
  repoIdForSidecarKey,
  engineForRepo,
}: {
  selectedRepo: string | null;
  loadedModel: string | null;
  loadedEngine?: SttEngine | null;
  preservePending: boolean;
  sidecarKeyFor: (repoId: string) => string;
  repoIdForSidecarKey: (sidecarKey: string, engine?: SttEngine) => string;
  engineForRepo?: (repoId: string) => SttEngine;
}): string | null {
  if (loadedModel) {
    if (
      selectedRepo &&
      sttSameModel(
        selectedRepo,
        loadedModel,
        sidecarKeyFor,
        loadedEngine,
        repoIdForSidecarKey,
      ) &&
      (!loadedEngine ||
        !engineForRepo ||
        engineForRepo(selectedRepo) === loadedEngine)
    ) {
      return selectedRepo;
    }
    return repoIdForSidecarKey(loadedModel, loadedEngine ?? "transformers");
  }
  return preservePending ? selectedRepo : null;
}

interface AudioSlot {
  status: InferenceStatusResponse;
  slotModel: string | null;
  slotLabel: string | null;
}

export async function describeAudioSlot(
  primary: InferenceStatusResponse,
  probe: (model: string) => Promise<InferenceStatusResponse>,
  selectedSpeaker?: string | null,
): Promise<AudioSlot> {
  const serving = primary.serving ?? [];
  const checkpoints = primary.serving_checkpoints ?? [];
  const active = { status: primary, slotModel: null, slotLabel: null };
  let dedicated: AudioSlot | null = primary.is_audio ? active : null;
  let speakingChat: AudioSlot | null = chatModelReadsAloud(primary) ? active : null;
  const primaryId = primary.model_identifier || primary.active_model;
  if (speakingChat && selectedSpeaker === primaryId) return speakingChat;
  if (dedicated && !selectedSpeaker) return dedicated;
  for (let i = 0; i < serving.length; i++) {
    const checkpoint = checkpoints[i];
    const id = checkpoint || serving[i];
    const isPrimary =
      Boolean(primary.active_model) &&
      (checkpoint ? checkpoint === primaryId : serving[i] === primary.active_model);
    if (!id || isPrimary) {
      continue;
    }
    // An id not held in a slot answers with the primary (chat) model.
    const slot: InferenceStatusResponse | null = await probe(id).catch(
      () => null,
    );
    // Route by the probed id: a local model's status shows only a short name.
    if (!slot?.active_model) continue;
    const slotId = slot.model_identifier || slot.active_model;
    if (slotId === primaryId) continue;
    const view = { status: slot, slotModel: id, slotLabel: slot.active_model };
    if (slot.is_audio) {
      if (!selectedSpeaker) return view;
      dedicated ??= view;
    } else if (chatModelReadsAloud(slot)) {
      if (slotId === selectedSpeaker || id === selectedSpeaker) return view;
      speakingChat ??= view;
    }
  }
  if (dedicated) return dedicated;
  if (speakingChat) return speakingChat;
  // Never let Eject or the header act on the chat model.
  return {
    status: {
      ...primary,
      active_model: null,
      model_identifier: null,
      gguf_variant: null,
      is_audio: false,
    },
    slotModel: null,
    slotLabel: null,
  };
}

/** One audio.cpp file is F16 in a partly downloaded folder and sr-48k/F16 in the Hub's listing. */
function sameAudioCppVariant(a: string, b: string): boolean {
  const [x, y] = [`/${a}`.toLowerCase(), `/${b}`.toLowerCase()];
  return x.endsWith(y) || y.endsWith(x);
}

export function audioModelToReplace(
  status: InferenceStatusResponse | null | undefined,
  target: string,
  targetVariant?: string | null,
): string | null {
  if (!status?.is_audio || !status.active_model) return null;
  const current = status.model_identifier || status.active_model;
  if (current !== target && status.active_model !== target) return current;
  const loaded = AUDIO_CPP_AUDIO_TYPES.has(status.audio_type ?? "") ? status.gguf_variant : null;
  return loaded && targetVariant && !sameAudioCppVariant(loaded, targetVariant)
    ? current
    : null;
}

/** Status names an audio.cpp model folder:variant when another file of its folder is loaded too. */
export function audioEjectId(status: InferenceStatusResponse): string | null {
  return AUDIO_CPP_AUDIO_TYPES.has(status.audio_type ?? "") && status.model_identifier
    ? status.model_identifier
    : status.active_model;
}

export function audioRestoreRequest(
  status: InferenceStatusResponse,
  modelPath: string,
  lastLoad: LoadModelRequest | null,
  defaults: Pick<
    LoadModelRequest,
    "hf_token" | "max_seq_length" | "audio_device"
  >,
  lastLoadVariant?: string | null,
): LoadModelRequest {
  const variant = status.gguf_variant;
  const audioCpp = AUDIO_CPP_AUDIO_TYPES.has(status.audio_type ?? "");
  // Status may name an audio.cpp model folder:variant; /load takes the two as separate fields.
  const barePath =
    audioCpp && variant && modelPath.endsWith(`:${variant}`)
      ? modelPath.slice(0, -variant.length - 1)
      : modelPath;
  const ids = [barePath, status.model_identifier, status.active_model];
  const swapped =
    audioCpp &&
    Boolean(lastLoadVariant && variant && !sameAudioCppVariant(lastLoadVariant, variant));
  const base =
    lastLoad && ids.includes(lastLoad.model_path) && !swapped
      ? lastLoad
      : {
          ...defaults,
          max_seq_length:
            status.requested_context_length || defaults.max_seq_length,
          model_path: barePath,
          load_in_4bit: false,
          is_lora: false,
          gguf_variant: variant ?? null,
          trust_remote_code: status.inference?.trust_remote_code === true,
          alongside: true,
          // GGUF ignores audio_device: RAM placement is manual zero layers.
          ...(status.is_gguf &&
          (defaults.audio_device === "cpu" || status.resident_on_gpu === false)
            ? // biome-ignore lint/style/useNamingConvention: API schema
              {
                gpu_memory_mode: "manual" as const,
                gpu_layers: 0,
                speculative_type: "off" as const,
              }
            : {}),
        };
  return {
    ...base,
    load_request_id: crypto.randomUUID(),
    force_cancel_active: false,
  };
}
