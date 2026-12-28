// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUDIO_CPP_AUDIO_TYPES,
  AUDIO_CPP_REPO,
  AUDIO_CPP_SEP_AUDIO_TYPE,
} from "../../../audio/audio-cpp-catalog.ts";
import type { FormatFilter } from "./recommended-fit";
import type { ModelSelectorChangeMeta } from "./types";

const NATIVE_AUDIO_TYPES = new Set([
  "higgs_tts2",
  "moss_tts_local",
  "moss_tts_nano",
  "higgs_tts3",
  "minimax_music3",
  ...AUDIO_CPP_AUDIO_TYPES,
]);

const TTS_CODECS = new Set(["snac", "csm", "bicodec", "dac"]);

const AUDIO_RUNTIME_EVIDENCE = /audio[-_.]?cpp/;

const AUDIO_CPP_UMBRELLA_NAME = /^audio[-_.]?cpp[-_.]?gguf(?:$|[-_.])/i;

export function isAudioCppUmbrellaRepo(id: string): boolean {
  const parts = id.trim().split("/");
  if (parts.length !== 2) return false;
  return (
    id.trim().toLowerCase() === AUDIO_CPP_REPO.toLowerCase() ||
    AUDIO_CPP_UMBRELLA_NAME.test(parts[1])
  );
}

export type CommunityModelPolicy = "none" | "search-only" | "recommended";

export function shouldDiscoverCommunityModels(
  policy: CommunityModelPolicy,
): boolean {
  return policy !== "none";
}

export function shouldRecommendCommunityModels(
  policy: CommunityModelPolicy,
): boolean {
  return policy === "recommended";
}

export function audioPipelineTagFor(
  audioType?: string | null,
  isLocalCheckpoint = false,
  isLora = false,
): string | undefined {
  if (!audioType) return undefined;
  if (audioType === "whisper")
    return isLocalCheckpoint ? undefined : "automatic-speech-recognition";
  if (isLora && NATIVE_AUDIO_TYPES.has(audioType)) return undefined;
  return TTS_CODECS.has(audioType) || NATIVE_AUDIO_TYPES.has(audioType)
    ? "text-to-speech"
    : undefined;
}

export function nativeAudioCheckpointIsLoadable(
  audioType?: string | null,
  exportType?: string | null,
): boolean {
  return !audioType || !NATIVE_AUDIO_TYPES.has(audioType) || exportType === "merged";
}

export function communityAudioRowIsRunnable({
  isStt,
  isTts,
  isGguf,
  id,
  baseModel,
  tags,
  libraryName,
  audioType,
}: {
  isStt: boolean;
  isTts: boolean;
  isGguf: boolean;
  id: string;
  baseModel?: string | null;
  tags?: readonly string[] | null;
  libraryName?: string | null;
  audioType?: string | null;
}): boolean {
  if (!isStt && !isTts) {
    return true;
  }
  if (isAudioCppUmbrellaRepo(id)) return false;
  const evidence = [id, baseModel ?? "", ...(tags ?? [])].map((value) =>
    value.toLowerCase(),
  );
  if (
    isGguf &&
    isAudioRuntimeGgufEvidence({ id, baseModel, tags, libraryName, audioType })
  ) {
    return true;
  }
  if (isStt) {
    if (isGguf) return false;
    if (libraryName && libraryName.toLowerCase() !== "transformers")
      return false;
    return evidence.some((value) => value.includes("whisper"));
  }

  if (audioType && NATIVE_AUDIO_TYPES.has(audioType)) return true;

  const normalizedAudioType = (audioType ?? "").toLowerCase();
  if (["snac", "bicodec", "dac"].includes(normalizedAudioType)) return true;
  if (normalizedAudioType === "csm") return !isGguf;
  const family = evidence.find((value) =>
    /(?:^|[-_./])(orpheus|csm|spark-?tts|outetts|oute-?tts)(?:$|[-_./])/.test(value),
  );
  if (!family) return false;
  return !(isGguf && /(?:^|[-_./])csm(?:$|[-_./])/.test(family));
}

function isAudioRuntimeGgufEvidence({
  id,
  baseModel,
  tags,
  libraryName,
  audioType,
}: {
  id: string;
  baseModel?: string | null;
  tags?: readonly string[] | null;
  libraryName?: string | null;
  audioType?: string | null;
}): boolean {
  if (isAudioCppUmbrellaRepo(id)) return false;
  return (
    AUDIO_CPP_AUDIO_TYPES.has(audioType ?? "") ||
    [id, baseModel ?? "", ...(tags ?? []), libraryName ?? ""].some((value) =>
      AUDIO_RUNTIME_EVIDENCE.test(value.toLowerCase()),
    )
  );
}

/** CSM GGUF never loads in llama-server; keep in step with communityAudioRowIsRunnable. */
export function speechGgufIsUndecodable({
  isGguf,
  id,
  baseModel,
  tags,
}: {
  isGguf: boolean;
  id: string;
  baseModel?: string | null;
  tags?: readonly string[] | null;
}): boolean {
  if (!isGguf) return false;
  return [id, baseModel ?? "", ...(tags ?? [])]
    .map((value) => value.toLowerCase())
    .some((value) => CSM_PATH_SEGMENT.test(value));
}

const CSM_PATH_SEGMENT = /(?:^|[-_./\\])csm(?:$|[-_./\\])/;

export function localAudioRowIsUndecodableGguf({
  audioType,
  exportType,
  isDirectGguf = false,
}: {
  audioType?: string | null;
  exportType?: string | null;
  isDirectGguf?: boolean;
}): boolean {
  const isGguf = exportType === "gguf" || isDirectGguf;
  return isGguf && (audioType ?? "").toLowerCase() === "csm";
}

export function audioPickIsRoutable({
  id,
  task,
  isGguf,
  isCurated,
  isLocalCheckpoint = false,
  taskFromGgufArch = false,
  baseModel,
  tags,
  libraryName,
  audioType,
}: {
  id: string;
  task: string | null | undefined;
  isGguf: boolean;
  isCurated: boolean;
  isLocalCheckpoint?: boolean;
  taskFromGgufArch?: boolean;
  baseModel?: string | null;
  tags?: readonly string[] | null;
  libraryName?: string | null;
  audioType?: string | null;
}): boolean {
  // Orpheus keeps the llama arch and runs on SNAC; unknown codecs fail closed.
  if (taskFromGgufArch && isGguf && task === "text-to-speech") {
    const codec = (audioType ?? "").toLowerCase();
    if (codec === "csm" || !codec) return false;
    return ["snac", "bicodec", "dac"].includes(codec) || AUDIO_CPP_AUDIO_TYPES.has(codec);
  }
  if (isCurated) return true;
  // Hub audio tags also cover models Audio cannot run.
  if (task === "audio-to-audio") return audioType === AUDIO_CPP_SEP_AUDIO_TYPE;
  if (task === "text-to-audio") {
    if (NATIVE_AUDIO_TYPES.has(audioType ?? "")) return true;
    return (
      isGguf &&
      (taskFromGgufArch ||
        isLocalCheckpoint ||
        isAudioRuntimeGgufEvidence({ id, baseModel, tags, libraryName, audioType }))
    );
  }
  // outputs/ checkpoints have no Hub identity, so trust the backend's task.
  if (isLocalCheckpoint) {
    if (speechGgufIsUndecodable({ isGguf, id, baseModel, tags })) return false;
    return (
      task === "text-to-speech" || task === "automatic-speech-recognition"
    );
  }
  return communityAudioRowIsRunnable({
    isStt: task === "automatic-speech-recognition",
    isTts: task === "text-to-speech",
    isGguf,
    id,
    baseModel,
    tags,
    libraryName,
    audioType,
  });
}

export function mlxSpeechRow(
  row: {
    audio_type?: string | null;
    audio_workflows?: readonly string[] | null;
    partial?: boolean;
  },
  servesMlx: boolean,
): boolean {
  return (
    servesMlx &&
    !row.partial &&
    row.audio_type === "audio_vlm" &&
    row.audio_workflows?.includes("speak") === true
  );
}

export function macMlxSttRowIsRunnable({
  isMac,
  isStt,
  isGguf,
  libraryName,
}: {
  isMac: boolean;
  isStt: boolean;
  isGguf: boolean;
  libraryName?: string | null;
}): boolean {
  return isMac && isStt && !isGguf && libraryName?.toLowerCase() === "mlx-audio";
}

export function macTtsHubRowIsRunnable({
  isMac,
  isTts,
  isGguf,
  hasRunnableGgufSibling,
  audioType,
}: {
  isMac: boolean;
  isTts: boolean;
  isGguf: boolean;
  hasRunnableGgufSibling: boolean;
  audioType?: string | null;
}): boolean {
  return (
    !isMac ||
    !isTts ||
    isGguf ||
    hasRunnableGgufSibling ||
    Boolean(
      audioType &&
      NATIVE_AUDIO_TYPES.has(audioType) &&
      audioType !== "minimax_music3",
    )
  );
}

export function taskCatalogFormatMatches(
  format: FormatFilter,
  matchesFormat: boolean,
): boolean {
  return format === "all" || matchesFormat;
}

export function taskPickerRowMatches({
  isCatalogSeed,
  isHidden = false,
  format,
  matchesFormat,
  matchesTask,
  isRecommendable,
}: {
  isCatalogSeed: boolean;
  isHidden?: boolean;
  format: FormatFilter;
  matchesFormat: boolean;
  matchesTask: boolean;
  isRecommendable: boolean;
}): boolean {
  if (isHidden && !isCatalogSeed) {
    return false;
  }
  if (isCatalogSeed) {
    return taskCatalogFormatMatches(format, matchesFormat);
  }
  if (!matchesTask) {
    return false;
  }
  return format === "all" ? isRecommendable : matchesFormat;
}

export function curatedAudioInventoryMatches({
  isActiveCatalogArtifact,
  catalogScope,
  catalogTask,
  pickerTask,
}: {
  isActiveCatalogArtifact: boolean;
  catalogScope: string | null | undefined;
  catalogTask: "tts" | "stt" | "vad" | null | undefined;
  pickerTask: string | readonly string[] | null | undefined;
}): boolean {
  // A null catalogScope here is a fetched catalog row the page already scoped.
  if (isActiveCatalogArtifact && catalogScope == null && pickerTask?.length) return true;
  if (
    !isActiveCatalogArtifact ||
    catalogScope !== "audio" ||
    !catalogTask ||
    !pickerTask
  )
    return false;
  const expected = AUDIO_TASK_PIPELINE_TAG[catalogTask];
  return Array.isArray(pickerTask)
    ? pickerTask.includes(expected)
    : pickerTask === expected;
}

const AUDIO_TASK_PIPELINE_TAG = {
  tts: "text-to-speech",
  stt: "automatic-speech-recognition",
  vad: "voice-activity-detection",
} as const;

export function curatedAudioInventoryTask({
  inventoryTask,
  isExactCatalogArtifact,
  catalogScope,
  catalogTask,
}: {
  inventoryTask: string | null | undefined;
  isExactCatalogArtifact: boolean;
  catalogScope: string | null | undefined;
  catalogTask: "tts" | "stt" | "vad" | null | undefined;
}): string | null {
  if (
    inventoryTask !== "text-generation" ||
    !isExactCatalogArtifact ||
    catalogScope !== "audio" ||
    !catalogTask
  ) {
    return inventoryTask ?? null;
  }
  return AUDIO_TASK_PIPELINE_TAG[catalogTask];
}

export function allowedHiddenModelIdMatches(
  allowedHiddenModelIds: ReadonlySet<string> | undefined,
  ...modelIds: (string | null | undefined)[]
): boolean {
  return modelIds.some(
    (modelId) =>
      typeof modelId === "string" &&
      allowedHiddenModelIds?.has(modelId.trim().toLowerCase()),
  );
}

export function umbrellaFolderRowAllowed(
  row: { repoId: string; umbrellaFolder?: boolean },
  allowedHiddenModelIds: ReadonlySet<string> | undefined,
): boolean {
  return (
    !row.umbrellaFolder ||
    allowedHiddenModelIdMatches(allowedHiddenModelIds, row.repoId)
  );
}

const UNSUPPORTED_DIFFUSION_TASK = "image-diffusion-unsupported";

export function taskForMediaPick(
  pipelineTag: string | null | undefined,
  inventoryTask: string | null | undefined,
): string | null {
  // The loader enforces the on-device verdict over the Hub tag.
  if (inventoryTask === UNSUPPORTED_DIFFUSION_TASK) return inventoryTask;
  // Cache inventory often calls Audio GGUFs text-generation.
  return pipelineTag && pipelineTag !== "text-generation"
    ? pipelineTag
    : (inventoryTask ?? pipelineTag ?? null);
}

/** STT sidecars cannot serve filesystem checkpoints yet. */
export function filesystemRowsSupportedForTask(
  pickerTask: string | readonly string[] | null | undefined,
  rowTask?: string | null,
): boolean {
  const pickerIncludesStt = Array.isArray(pickerTask)
    ? pickerTask.includes("automatic-speech-recognition")
    : pickerTask === "automatic-speech-recognition";
  return !pickerIncludesStt && rowTask !== "automatic-speech-recognition";
}

export function withPipelineTag(
  meta: ModelSelectorChangeMeta,
  pipelineTag: string | null | undefined,
): ModelSelectorChangeMeta {
  return pipelineTag ? { ...meta, pipelineTag } : meta;
}
