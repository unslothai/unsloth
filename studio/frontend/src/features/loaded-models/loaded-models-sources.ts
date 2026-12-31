// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUDIO_CPP_AUDIO_TYPES,
  audioCppDictationModelFor,
  audioCppDisplayName,
  isAudioCppFolderId,
} from "../audio/audio-cpp-catalog.ts";
import {
  type AudioWorkflowId,
  audioWorkflowForAudioType,
  isAudioWorkflowId,
} from "../audio/workflows.ts";
import { loadedMediaName } from "../../lib/loaded-media-name.ts";
import { engagedQuantLabel, storedPrecisionLabel } from "../../lib/resolved-precision.ts";
import type { InferenceStatusResponse } from "@/features/chat/types/api";
import type { DiffusionStatus } from "@/features/images/api";
import type { VideoStatus } from "@/features/video/api";

export type LoadedModelKind =
  | "text"
  | "tts"
  | "image"
  | "video"
  | "stt"
  | "embedding";

export type LoadedModelSource =
  | "chat"
  | "image"
  | "video"
  | "stt"
  | "embedding";

export type SttEngine = "transformers" | "mtmd" | "gguf" | "audiocpp" | "npu";

export type LoadedModelEntry = {
  id: string;
  kind: LoadedModelKind;
  source: LoadedModelSource;
  name: string;
  label?: string;
  quant?: string | null;
  full?: string;
  servingCheckpoint?: string;
  residentLoadId?: string;
  residentMib?: number;
  residentOnGpu?: boolean;
  /** llama.cpp Vulkan buffers, MiB by ordinal. */
  residentVulkanMib?: Readonly<Record<string, number>>;
  detail: string;
  workflows?: AudioWorkflowId[];
  sttEngine?: SttEngine;
  inactive?: boolean;
  loading?: boolean;
};

export type SttEngineStatus = {
  loaded_model?: string | null;
  device?: string | null;
  loading?: boolean;
};

export type SttStatusResponse = SttEngineStatus & {
  transformers?: SttEngineStatus | null;
  mtmd?: SttEngineStatus | null;
  gguf?: SttEngineStatus | null;
  audiocpp?: SttEngineStatus | null;
  npu?: SttEngineStatus | null;
};

const STT_ENGINE_LABELS: Record<SttEngine, string> = {
  transformers: "Transformers",
  mtmd: "llama.cpp",
  gguf: "whisper.cpp",
  audiocpp: "GGUF",
  npu: "AMD NPU",
};

/** Where a row's model is used, by runtime holding the weights, not model kind. */
export type LoadedModelTarget =
  | {
      open: "route";
      to: "/chat" | "/images" | "/video" | "/audio";
      search?: { workflow: AudioWorkflowId };
      label: string;
    }
  | { open: "settings"; tab: "voice" | "data"; label: string };

export function loadedModelTarget(
  source: LoadedModelSource,
  workflows?: readonly AudioWorkflowId[],
  currentAudioWorkflow?: AudioWorkflowId,
): LoadedModelTarget {
  if (source === "chat" && workflows?.length) {
    // Switching workflow would stop generation on it.
    if (currentAudioWorkflow && workflows.includes(currentAudioWorkflow)) {
      return { open: "route", to: "/audio", label: "Audio" };
    }
    return {
      open: "route",
      to: "/audio",
      search: { workflow: workflows[0] },
      label: "Audio",
    };
  }
  switch (source) {
    case "image":
      return { open: "route", to: "/images", label: "Images" };
    case "video":
      return { open: "route", to: "/video", label: "Video" };
    case "stt":
      return { open: "settings", tab: "voice", label: "Voice settings" };
    case "embedding":
      return { open: "settings", tab: "data", label: "Data settings" };
    default:
      return { open: "route", to: "/chat", label: "Chat" };
  }
}

export const LOADED_MODEL_KIND_LABELS: Record<LoadedModelKind, string> = {
  text: "Chat",
  tts: "Speech",
  image: "Image",
  video: "Video",
  stt: "Dictation",
  embedding: "Embeddings",
};

const AUDIO_WORKFLOW_KIND_LABELS: Partial<Record<AudioWorkflowId, string>> = {
  music: "Music",
  separate: "Separation",
  convert: "Voice conversion",
};

export function loadedModelKindLabel(
  entry: Pick<LoadedModelEntry, "kind" | "workflows">,
): string {
  const workflow = entry.workflows?.[0];
  return (
    (workflow && AUDIO_WORKFLOW_KIND_LABELS[workflow]) ??
    LOADED_MODEL_KIND_LABELS[entry.kind]
  );
}

function joinDetail(...parts: (string | null | undefined)[]): string {
  const seen = new Set<string>();
  const kept: string[] = [];
  for (const part of parts) {
    if (!part) continue;
    const key = part.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    kept.push(part);
  }
  return kept.join(" · ");
}

export function shortModelLabel(name: string): string {
  const dictation = audioCppDictationModelFor(name);
  if (dictation) return audioCppDisplayName(dictation.id);
  if (isAudioCppFolderId(name)) return audioCppDisplayName(name);
  const normalized = name.replace(/[\\/]+$/, "");
  const segments = normalized.split(/[\\/]+/).filter(Boolean);
  if (segments.length <= 2) return normalized;
  return segments.slice(-2).join("/");
}

export function loadedModelLabel(
  entry: Pick<LoadedModelEntry, "name" | "label">,
): string {
  return shortModelLabel(entry.label || entry.name);
}

export function formatResidentMib(mib: number | null | undefined): string | null {
  if (typeof mib !== "number" || !Number.isFinite(mib) || mib <= 0) return null;
  const gib = mib / 1024;
  return `${gib >= 10 ? gib.toFixed(0) : gib.toFixed(1)} GiB`;
}

function residentMib(value: unknown): { residentMib?: number } {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? { residentMib: value }
    : {};
}

function residentVulkanMib(value: unknown): { residentVulkanMib?: Record<string, number> } {
  if (!value || typeof value !== "object") return {};
  const sizes = Object.fromEntries(
    Object.entries(value).filter(
      ([ordinal, mib]) =>
        /^\d+$/.test(ordinal) && typeof mib === "number" && Number.isFinite(mib) && mib > 0,
    ),
  ) as Record<string, number>;
  return Object.keys(sizes).length > 0 ? { residentVulkanMib: sizes } : {};
}

export function describeInferenceStatus(
  status: InferenceStatusResponse | null,
): LoadedModelEntry[] {
  if (!status) return [];
  const entries: LoadedModelEntry[] = [];
  const active = status.active_model;
  if (active) {
    const audioType = status.audio_type ?? null;
    // is_audio means TTS here, except whisper (ASR) and audio_vlm (chat).
    const isTts =
      Boolean(status.is_audio) &&
      audioType !== "whisper" &&
      audioType !== "audio_vlm";
    const isStt = Boolean(status.is_audio) && audioType === "whisper";
    const audioWorkflows = (status.audio_workflows ?? []).filter(
      isAudioWorkflowId,
    );
    // The GGUF audio runtime reports is_gguf false.
    const runtime =
      status.is_gguf || AUDIO_CPP_AUDIO_TYPES.has(audioType ?? "")
        ? "GGUF"
        : status.is_mlx
          ? "MLX"
          : status.is_npu
            ? "NPU"
            : "Transformers";
    entries.push({
      id: `chat:${active}`,
      kind: isTts ? "tts" : isStt ? "stt" : "text",
      source: "chat",
      ...(isTts
        ? {
            workflows:
              audioWorkflows.length > 0
                ? audioWorkflows
                : [audioWorkflowForAudioType(audioType)],
          }
        : {}),
      name: active,
      detail: joinDetail(
        runtime,
        status.gguf_variant,
        status.is_vision ? "Vision" : null,
      ),
      ...residentMib(status.resident_mib),
      ...(typeof status.resident_on_gpu === "boolean" ? { residentOnGpu: status.resident_on_gpu } : {}),
      ...residentVulkanMib(status.resident_vulkan_mib),
    });
  }
  for (const name of status.loading ?? []) {
    if (entries.some((entry) => entry.name === name)) continue;
    entries.push({
      id: `chat:${name}`,
      kind: "text",
      source: "chat",
      name,
      detail: "Loading",
      loading: true,
    });
  }
  // Match by checkpoint, /unload's routing key; labels can collide.
  const serving = status.serving ?? [];
  const checkpoints = status.serving_checkpoints ?? [];
  const activeCheckpoint = status.model_identifier || active;
  for (let i = 0; i < serving.length; i++) {
    const name = serving[i];
    const checkpoint = checkpoints[i] || name;
    const isActive =
      checkpoints[i] && status.model_identifier
        ? checkpoint === status.model_identifier
        : checkpoint === activeCheckpoint || name === active;
    if (!name || (active && isActive)) continue;
    if (entries.some((entry) => entry.id === `chat:${checkpoint}`)) continue;
    const quant = status.serving_quants?.[i];
    const twin = quant && serving.filter((other) => other === name).length > 1;
    entries.push({
      id: `chat:${checkpoint}`,
      kind: "text",
      source: "chat",
      name,
      ...(twin ? { label: `${name}:${quant}` } : {}),
      detail: joinDetail(twin ? quant : null, "Also serving"),
      servingCheckpoint: checkpoint,
    });
    const shown = entries.find((entry) => entry.id === `chat:${active}`);
    if (twin && shown && name === active && status.gguf_variant && !shown.label) {
      shown.label = `${active}:${status.gguf_variant}`;
    }
  }
  for (const name of status.loaded ?? []) {
    if (name === active) continue;
    if (entries.some((entry) => entry.name === name)) continue;
    entries.push({
      id: `chat:${name}`,
      kind: "text",
      source: "chat",
      name,
      detail: "Still in memory",
      inactive: true,
    });
  }
  return entries;
}

export function withServingResident(
  entry: LoadedModelEntry,
  status: InferenceStatusResponse | null,
): LoadedModelEntry {
  if (!status || !entry.servingCheckpoint) return entry;
  // Match by checkpoint: primary may share this row's label.
  const answered = status.model_identifier
    ? status.model_identifier === entry.servingCheckpoint
    : status.active_model === entry.name;
  if (!answered) return entry;
  return {
    ...entry,
    ...residentMib(status.resident_mib),
    ...(typeof status.resident_on_gpu === "boolean" ? { residentOnGpu: status.resident_on_gpu } : {}),
    ...residentVulkanMib(status.resident_vulkan_mib),
  };
}

export function precisionLabel(value: string | null | undefined): string | null {
  if (!value || value === "none") return null;
  const known: Record<string, string> = {
    bfloat16: "BF16",
    float16: "FP16",
    float32: "FP32",
  };
  return known[value] ?? value.toUpperCase();
}

export function quantBackendLabel(
  value: string | null | undefined,
): string | null {
  if (!value) return null;
  const known: Record<string, string> = {
    flashinfer: "FlashInfer",
    torchao: "torchao",
  };
  return known[value.toLowerCase()] ?? value;
}

function mediaLabel(status: DiffusionStatus | VideoStatus) {
  const named = loadedMediaName(status);
  if (!named) return {};
  const { name, quant, full } = named;
  return { label: name, full, ...(quant ? { quant } : {}) };
}

export function describeDiffusionStatus(
  status: DiffusionStatus | null,
): LoadedModelEntry[] {
  if (!status?.loaded || !status.repo_id) return [];
  const isGguf =
    status.model_kind === "gguf" ||
    status.dtype?.toLowerCase() === "gguf" ||
    Boolean(status.gguf_variant);
  return [
    {
      id: `image:${status.repo_id}`,
      kind: "image",
      source: "image",
      name: status.repo_id,
      ...(status.resident_load_id ? { residentLoadId: status.resident_load_id } : {}),
      ...mediaLabel(status),
      ...residentMib(status.resident_mib),
      ...(status.device ? { residentOnGpu: status.device !== "cpu" } : {}),
      detail: joinDetail(
        status.family,
        // Dense fast paths swap the GGUF for a torchao build.
        isGguf && !status.transformer_quant ? "GGUF" : null,
        // `dtype` is compute dtype; prefer the quant.
        engagedQuantLabel(status) ??
          precisionLabel(status.gguf_variant) ??
          storedPrecisionLabel(status.transformer_stored_precision) ??
          precisionLabel(status.dtype),
        quantBackendLabel(status.transformer_quant_backend),
        status.device,
      ),
    },
  ];
}

export function describeVideoStatus(
  status: VideoStatus | null,
): LoadedModelEntry[] {
  if (!status?.loaded || !status.repo_id) return [];
  return [
    {
      id: `video:${status.repo_id}`,
      kind: "video",
      source: "video",
      name: status.repo_id,
      ...(status.resident_load_id ? { residentLoadId: status.resident_load_id } : {}),
      ...mediaLabel(status),
      ...residentMib(status.resident_mib),
      ...(status.device ? { residentOnGpu: status.device !== "cpu" } : {}),
      detail: joinDetail(
        status.family,
        status.model_kind === "gguf" || status.gguf_variant ? "GGUF" : null,
        // `dtype` is compute precision, so last.
        precisionLabel(status.gguf_variant) ??
          engagedQuantLabel(status) ??
          storedPrecisionLabel(status.transformer_stored_precision) ??
          precisionLabel(status.dtype),
        quantBackendLabel(status.transformer_quant_backend),
        status.device,
      ),
    },
  ];
}

export function sttEngineStatus(
  status: SttStatusResponse,
  engine: SttEngine,
): SttEngineStatus | null {
  const block = status[engine];
  if (block) return block;
  return engine === "transformers"
    ? { loaded_model: status.loaded_model, device: status.device }
    : null;
}

export function describeSttStatus(
  status: SttStatusResponse | null,
): LoadedModelEntry[] {
  if (!status) return [];
  const engines: SttEngine[] = ["transformers", "mtmd", "gguf", "audiocpp", "npu"];
  const entries: LoadedModelEntry[] = [];
  for (const engine of engines) {
    const block = sttEngineStatus(status, engine);
    if (block?.loading && !block.loaded_model) {
      entries.push({
        id: `stt:${engine}`,
        kind: "stt",
        source: "stt",
        name: STT_ENGINE_LABELS[engine],
        detail: "Loading",
        sttEngine: engine,
        loading: true,
      });
      continue;
    }
    if (!block?.loaded_model) continue;
    entries.push({
      id: `stt:${engine}`,
      kind: "stt",
      source: "stt",
      name: block.loaded_model,
      // audio.cpp reports its name as device.
      detail: joinDetail(
        STT_ENGINE_LABELS[engine],
        engine === "npu" ||
          (engine === "audiocpp" && block.device?.startsWith("audio.cpp"))
          ? null
          : block.device,
      ),
      sttEngine: engine,
    });
  }
  return entries;
}

/** "replaced" matters: image/video/STT unloads free anything held. */
export type ResidentVerdict = "match" | "gone" | "replaced";

export function verifyResident(
  entryName: string,
  resident: string | null | undefined,
  matches: (left: string, right: string) => boolean,
): ResidentVerdict {
  if (!resident) return "gone";
  return matches(entryName, resident) ? "match" : "replaced";
}

export function mergeLoadedModels(
  groups: LoadedModelEntry[][],
): LoadedModelEntry[] {
  const seen = new Set<string>();
  const merged: LoadedModelEntry[] = [];
  for (const group of groups) {
    for (const entry of group) {
      if (seen.has(entry.id)) continue;
      seen.add(entry.id);
      merged.push(entry);
    }
  }
  return merged;
}

export function withPendingLoads(
  rows: LoadedModelEntry[],
  pending: Map<LoadedModelSource, string | null>,
): LoadedModelEntry[] {
  if (pending.size === 0) return rows;
  const extra: LoadedModelEntry[] = [];
  for (const [source, model] of pending) {
    // Status rows win only if loading or same load: image/video keep old pipelines during downloads.
    if (
      rows.some(
        (row) =>
          row.source === source &&
          (row.loading === true || model == null || row.name === model),
      )
    ) {
      continue;
    }
    extra.push({
      id: `${source}:pending`,
      kind: PENDING_KINDS[source],
      source,
      name: model ?? "Loading model",
      detail: "Loading",
      loading: true,
    });
  }
  return extra.length > 0 ? [...rows, ...extra] : rows;
}

const PENDING_KINDS: Record<LoadedModelSource, LoadedModelKind> = {
  chat: "text",
  image: "image",
  video: "video",
  stt: "stt",
  embedding: "embedding",
};

export type EmbeddingStatusResponse = {
  // biome-ignore lint/style/useNamingConvention: API schema
  embedding_model?: string;
  loaded?: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  backend_loaded?: boolean;
};

export function describeEmbeddingStatus(
  status: EmbeddingStatusResponse | null,
): LoadedModelEntry[] {
  const resident = status?.backend_loaded ?? status?.loaded ?? false;
  if (!resident) return [];
  return [
    {
      id: "embedding:rag",
      kind: "embedding",
      source: "embedding",
      name: embeddingRowName(status),
      detail: "Documents",
    },
  ];
}

export function embeddingRowName(
  status: EmbeddingStatusResponse | null,
): string {
  return (status?.loaded ? status.embedding_model : undefined) || "Embedding model";
}

export function heldByAnotherAccount(
  statuses: readonly ({ yours?: boolean } | null | undefined)[],
): boolean {
  return statuses.some((status) => status?.yours === false);
}

export function sameLoadedModels(
  left: readonly LoadedModelEntry[],
  right: readonly LoadedModelEntry[],
): boolean {
  if (left === right) return true;
  if (left.length !== right.length) return false;
  return left.every((entry, i) => {
    const other = right[i];
    return (
      entry.id === other.id &&
      entry.kind === other.kind &&
      entry.source === other.source &&
      entry.name === other.name &&
      entry.label === other.label &&
      entry.quant === other.quant &&
      entry.full === other.full &&
      entry.detail === other.detail &&
      entry.inactive === other.inactive &&
      entry.loading === other.loading &&
      entry.sttEngine === other.sttEngine &&
      entry.servingCheckpoint === other.servingCheckpoint &&
      entry.residentLoadId === other.residentLoadId &&
      entry.residentMib === other.residentMib &&
      entry.residentOnGpu === other.residentOnGpu &&
      JSON.stringify(entry.residentVulkanMib ?? null) ===
        JSON.stringify(other.residentVulkanMib ?? null) &&
      (entry.workflows ?? []).join() === (other.workflows ?? []).join()
    );
  });
}

export type LoadedModelsCardState = "rows" | "otherAccount" | "empty" | "reconnecting" | null;

export function loadedModelsCardState(
  rowCount: number,
  heldByOther: boolean,
  justEnabled: boolean,
  statusUnavailable = false,
): LoadedModelsCardState {
  if (statusUnavailable) return "reconnecting";
  if (rowCount > 0) return "rows";
  if (heldByOther) return "otherAccount";
  return justEnabled ? "empty" : null;
}
