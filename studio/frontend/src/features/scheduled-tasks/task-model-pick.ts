// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Import-free so node:test can load it.

const NON_TEXT_TASKS = new Set([
  "automatic-speech-recognition",
  "speech-recognition-unsupported",
  "text-to-speech",
  "text-to-audio",
  "audio-to-audio",
]);

// buildExternalModelId's prefix: its ids carry colons that are not a quant.
const EXTERNAL_PREFIX = "external::";
// A quant may be folder-qualified (`beta-Q4_K_M/model`); split_model_ref keeps it when a Hub repo precedes it.
const LOCAL_QUANT = /^[\w.-]+$/;
// A path (it has a separator) then one quant; a bare Windows path never splits at its drive colon.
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

/** Why a pick cannot be a task's model: a task writes text, never downloads, and loads whole models. */
export function taskPickRejection(
  meta: TaskPickMeta,
): TaskPickRejection | null {
  // `source: "lora"` names where a training output came from; only isLora says it is an adapter.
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

/**
 * What a task stores for a pick. A Hub GGUF keeps its quant as `repo:QUANT`, the form the scheduler's
 * resident check and auto-switch read (`split_model_ref`); a bare repo would run whichever quant is loaded.
 */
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
  // A local GGUF folder answers to "<id>:<quant>" (local_model_resolver indexes the row's id); bare, it
  // loads its first quant. An id already carrying a tag (Ollama's name:tag) is left alone.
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

/** The picker's selection for a stored value: the repo, and the quant when one is pinned. */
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

/** A Hub repo id (not a path or a connection), the only kind whose absence the inventory can prove. */
export function isHubRepoId(id: string): boolean {
  return (
    !id.startsWith(EXTERNAL_PREFIX) && /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/.test(id)
  );
}

/** Chat's mapping of a trained or exported model, `audioType` included: the picker hides audio exports by it. */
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

/** The old dropdown's local filter: a checkpoint whose complete scan says it cannot chat never runs a task. */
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
