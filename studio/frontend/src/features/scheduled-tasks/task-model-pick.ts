// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


const NON_TEXT_TASKS = new Set([
  "automatic-speech-recognition",
  "speech-recognition-unsupported",
  "text-to-speech",
  "text-to-audio",
  "audio-to-audio",
]);

const EXTERNAL_PREFIX = "external::";
const LOCAL_QUANT = /^[\w.-]+$/;
const PATH_WITH_QUANT = /^(.*[\\/].*):([\w.-]+)$/;
const REPO_WITH_QUANT =
  /^([A-Za-z0-9][\w.-]*\/[\w.-]+):([\w.-]+(?:\/[\w.-]+)*)$/;

export interface TaskPickMeta {
  source: string;
  isLora?: boolean;
  isDownloaded?: boolean;
  isDiffusion?: boolean;
  isGguf?: boolean;
  ggufVariant?: string;
  pipelineTag?: string | null;
  audioType?: string | null;
}

export type TaskPickRejection = "incompatible" | "missing" | "adapter";

export function taskPickRejection(
  meta: TaskPickMeta,
): TaskPickRejection | null {
  if (meta.isLora) return "adapter";
  if (meta.isDiffusion) return "incompatible";
  if (meta.audioType)
    return meta.audioType === "audio_vlm" ? null : "incompatible";
  if (meta.pipelineTag && NON_TEXT_TASKS.has(meta.pipelineTag))
    return "incompatible";
  if (meta.pipelineTag?.includes("diffusion")) return "incompatible";
  if (meta.isDownloaded === false) return "missing";
  return null;
}

export function taskModelValue(id: string, meta: TaskPickMeta): string {
  if (
    meta.source === "hub" &&
    meta.isGguf !== false &&
    meta.ggufVariant &&
    !id.startsWith(EXTERNAL_PREFIX) &&
    REPO_WITH_QUANT.test(`${id}:${meta.ggufVariant}`)
  ) {
    return `${id}:${meta.ggufVariant}`;
  }
  if (
    meta.source === "local" &&
    meta.isGguf !== false &&
    meta.ggufVariant &&
    LOCAL_QUANT.test(meta.ggufVariant) &&
    !id.replace(/^[A-Za-z]:/, "").includes(":")
  ) {
    return `${id}:${meta.ggufVariant}`;
  }
  return id;
}

export function taskModelSelection(value: string | null): {
  id: string;
  ggufVariant: string | null;
} {
  if (!value) return { id: "", ggufVariant: null };
  if (value.startsWith(EXTERNAL_PREFIX))
    return { id: value, ggufVariant: null };
  const match = REPO_WITH_QUANT.exec(value) ?? PATH_WITH_QUANT.exec(value);
  return match
    ? { id: match[1], ggufVariant: match[2] }
    : { id: value, ggufVariant: null };
}

export function isHubRepoId(id: string): boolean {
  return (
    !id.startsWith(EXTERNAL_PREFIX) && /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/.test(id)
  );
}

export function taskLoraOption<
  T extends {
    id: string;
    name: string;
    baseModel?: string;
    updatedAt?: number;
    source?: "training" | "exported" | "local";
    exportType?: "lora" | "merged" | "gguf";
    sizeBytes?: number | null;
    audioType?: string | null;
    ggufBase?: string | null;
  },
>(lora: T) {
  const {
    id,
    name,
    baseModel,
    updatedAt,
    source,
    exportType,
    sizeBytes,
    audioType,
    ggufBase,
  } = lora;
  return {
    id,
    name,
    baseModel,
    updatedAt,
    source,
    exportType,
    sizeBytes,
    audioType,
    ggufBase,
  };
}

export function isTaskLocalRow(row: {
  partial?: boolean;
  task?: string | null;
  pipeline_tag?: string | null;
  audio_type?: string | null;
  capabilities?: { can_chat?: boolean | null } | null;
}): boolean {
  const task = row.task ?? row.pipeline_tag ?? null;
  if (!row.partial && row.capabilities?.can_chat === false) return false;
  if (task?.includes("diffusion")) return false;
  if (row.audio_type) return row.audio_type === "audio_vlm";
  return !(task && NON_TEXT_TASKS.has(task));
}
