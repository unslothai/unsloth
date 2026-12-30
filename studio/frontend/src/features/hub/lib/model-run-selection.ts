// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUDIO_CPP_REPO } from "@/features/audio/audio-cpp-catalog";
import { audioWorkflowForPick } from "@/features/audio/route-search";
import type { ModelConfigHandoffRequest } from "@/features/model-picker";
import {
  audioPickIsRoutable,
  curatedAudioInventoryTask,
  speechGgufIsUndecodable,
  taskForMediaPick,
} from "@/features/model-picker/components/model-selector/audio-picker-policy";
import {
  AUDIO_CATALOG,
  artifactForRepoId,
} from "@/features/model-picker/components/model-selector/model-catalog";
import type { SelectedModelView } from "../types";
import { EMBEDDING_TAGS } from "./hf-model-meta.ts";
import { routableToMediaPage } from "./local-path.ts";
import { isOwnFileModel } from "./own-media-model.ts";

export interface HubModelRunSelection {
  checkpointFilename?: string;
  ggufVariant?: string;
  ggufFilename?: string;
  expectedBytes?: number;
  /** ggufVariant is an MLX precision folder; the load fetches it. */
  precisionFolder?: boolean;
  downloaded?: boolean;
  audioTools?: readonly string[] | null;
}

function isPresent(value: string | null | undefined): value is string {
  return Boolean(value?.trim());
}

function hasSupportedFormat(model: SelectedModelView): boolean {
  if (model.modelFormat === "gguf") {
    return model.isGguf;
  }
  return (
    (model.modelFormat === "safetensors" ||
      model.modelFormat === "checkpoint" ||
      model.modelFormat === "adapter") &&
    !model.isGguf
  );
}

const GENERATIVE_CAPABILITIES = new Set([
  "conversational",
  "tools",
  "reasoning",
  "code",
  "vision",
  "audio",
  "diffusion",
]);

export function isEmbeddingOnly(model: SelectedModelView): boolean {
  if (
    model.isGguf ||
    !model.capabilities.some((capability) => capability.key === "embedding")
  ) {
    return false;
  }
  if (EMBEDDING_TAGS.has(model.pipelineTag?.trim().toLowerCase() ?? "")) {
    return true;
  }
  return !model.capabilities.some((capability) =>
    GENERATIVE_CAPABILITIES.has(capability.key),
  );
}

function hasCompleteInventoryModel(model: SelectedModelView): boolean {
  return model.isDownloaded && !model.isPartial && isPresent(model.loadId);
}

function hasRunnableChatModel(model: SelectedModelView): boolean {
  return (
    model.runtimeCanChat &&
    hasCompleteInventoryModel(model) &&
    !isEmbeddingOnly(model) &&
    hasSupportedFormat(model)
  );
}

function hasValidSelection(
  model: SelectedModelView,
  selection: HubModelRunSelection,
): boolean {
  const hasGgufVariant = isPresent(selection.ggufVariant);
  const hasGgufFilename = isPresent(selection.ggufFilename);
  if (model.modelFormat !== "gguf") {
    return !(hasGgufVariant || hasGgufFilename);
  }
  return !model.requiresVariant || hasGgufVariant;
}

function createHandoffMeta(
  model: SelectedModelView,
  selection: HubModelRunSelection,
  usesLocalIdentity: boolean,
): ModelConfigHandoffRequest["meta"] {
  const meta: ModelConfigHandoffRequest["meta"] = {
    source: usesLocalIdentity ? "local" : "hub",
    isLora: model.modelFormat === "adapter",
    loadId: model.loadId,
    isDownloaded: true,
    isGguf: model.modelFormat === "gguf",
    pipelineTag: model.task ?? model.pipelineTag ?? null,
  };
  if (isPresent(selection.ggufVariant)) {
    meta.ggufVariant = selection.ggufVariant;
  }
  if (isPresent(selection.ggufFilename)) {
    meta.ggufFilename = selection.ggufFilename;
  }
  if (
    selection.expectedBytes != null &&
    Number.isFinite(selection.expectedBytes) &&
    selection.expectedBytes > 0
  ) {
    meta.expectedBytes = selection.expectedBytes;
  }
  return meta;
}

function createPrecisionFolderHandoff(
  requestId: string,
  model: SelectedModelView,
  selection: HubModelRunSelection,
): ModelConfigHandoffRequest | null {
  const id = model.hubRepoId ?? model.id;
  if (
    !isPresent(id) ||
    !isPresent(selection.ggufVariant) ||
    isEmbeddingOnly(model)
  ) {
    return null;
  }
  const meta: ModelConfigHandoffRequest["meta"] = {
    source: "hub",
    isLora: false,
    isDownloaded: selection.downloaded === true,
    isGguf: false,
    ggufVariant: selection.ggufVariant,
    pipelineTag: model.task ?? model.pipelineTag ?? null,
  };
  if (isPresent(selection.ggufFilename)) {
    meta.ggufFilename = selection.ggufFilename;
  }
  if (
    selection.expectedBytes != null &&
    Number.isFinite(selection.expectedBytes) &&
    selection.expectedBytes > 0
  ) {
    meta.expectedBytes = selection.expectedBytes;
  }
  return { requestId, id, displayName: model.title, meta };
}

/** Offline, cached curated audio GGUFs carry only text-generation. */
export function hubAudioTask(
  model: SelectedModelView,
  task: string | null,
): string | null {
  const artifact = model.hubRepoId
    ? artifactForRepoId(model.hubRepoId, AUDIO_CATALOG)
    : null;
  return curatedAudioInventoryTask({
    inventoryTask: task,
    isExactCatalogArtifact: artifact !== null,
    catalogScope: artifact?.group.scope,
    catalogTask: artifact?.group.task,
  });
}

/** The same question as for a row of the Audio page's own model menu. */
function ownFileRunsOnAudioPage(
  model: SelectedModelView,
  task: string | null,
): boolean {
  const id = model.loadId;
  const { audioType, audioTools } = model;
  // Speech recognition cannot open a file of a folder yet.
  if (!id || model.audioUnsupported || task === "automatic-speech-recognition") {
    return false;
  }
  return (
    audioWorkflowForPick({ id, task, audioType, audioTools }) !== null &&
    audioPickIsRoutable({
      id,
      task,
      audioType,
      audioTools,
      isGguf: model.isGguf,
      isCurated: false,
      taskFromGgufArch: true,
    })
  );
}

export function hubModelRunsOnAudioPage(
  model: SelectedModelView,
  task: string | null,
): boolean {
  if (isOwnFileModel(model)) return ownFileRunsOnAudioPage(model, task);
  const id = model.hubRepoId;
  if (!id || !routableToMediaPage(model.kind, model.localSource)) return false;
  // The shared audio.cpp repo's many models are listed on the Audio page.
  if (id.toLowerCase() === AUDIO_CPP_REPO.toLowerCase()) return false;
  if (model.audioUnsupported) return false;
  if (model.audioTools?.length) return true;
  task = hubAudioTask(model, task);
  const audioType = model.audioType ?? null;
  if (audioWorkflowForPick({ id, task, audioType }) === null) return false;
  return audioPickIsRoutable({
    id,
    task,
    isGguf: model.isGguf,
    isCurated: artifactForRepoId(id, AUDIO_CATALOG) !== null,
    // Only the audio runtime's header classifier tags local GGUFs text-to-audio.
    taskFromGgufArch: model.isGguf && model.task === "text-to-audio",
    baseModel: model.baseModel,
    tags: model.tags,
    libraryName: model.libraryName,
    audioType,
  });
}

// ASR is left out: chat keeps its Run for transcription models.
const CHAT_UNLOADABLE_AUDIO_TASKS: ReadonlySet<string> = new Set([
  "text-to-speech",
  "text-to-audio",
  "audio-to-audio",
]);

const LLAMA_CPP_GGUF_LIBRARIES: ReadonlySet<string> = new Set([
  "transformers",
  "gguf",
  "llama.cpp",
]);

export function hubSelectionRunsInChat(
  model: SelectedModelView,
  selection: HubModelRunSelection,
): boolean {
  return (
    model.runtimeCanChat &&
    Boolean(model.audioTools?.length) &&
    Boolean(selection.ggufVariant) &&
    !selection.audioTools?.length
  );
}

export function hubAudioRunRefused(
  model: SelectedModelView,
  task: string | null,
): boolean {
  if (model.audioUnsupported) return true;
  if (model.audioTools?.length) return false;
  const id = model.hubRepoId;
  if (!id || !routableToMediaPage(model.kind, model.localSource)) return false;
  const audioTask = hubAudioTask(model, task);
  if (!audioTask || !CHAT_UNLOADABLE_AUDIO_TASKS.has(audioTask)) return false;
  const library = model.libraryName?.toLowerCase();
  if (
    audioTask === "text-to-speech" &&
    model.isGguf &&
    (!library || LLAMA_CPP_GGUF_LIBRARIES.has(library)) &&
    !speechGgufIsUndecodable({
      isGguf: true,
      id,
      baseModel: model.baseModel,
      tags: model.tags,
    })
  )
    return false;
  return !hubModelRunsOnAudioPage(model, task);
}

/** Why an own file has no Run. Without it, a sound file no page takes would be offered as a chat model. */
export function ownFileProblem(model: SelectedModelView): string | null {
  if (!isOwnFileModel(model)) return null;
  if (model.problem) return model.problem;
  const task = taskForMediaPick(model.pipelineTag, model.task);
  const isSound =
    CHAT_UNLOADABLE_AUDIO_TASKS.has(task ?? "") ||
    task === "speech-recognition-unsupported";
  return isSound && !hubModelRunsOnAudioPage(model, task)
    ? "Unsloth cannot run this kind of sound model yet. The Audio page lists the ones it runs."
    : null;
}

export function isHubModelRunEligible({
  model,
  isDataset,
  mediaRuntime,
  nonGgufRuntimeAvailable,
}: {
  model: SelectedModelView | null;
  isDataset: boolean;
  mediaRuntime: boolean;
  nonGgufRuntimeAvailable: boolean;
}): boolean {
  if (!model || isDataset || model.audioUnsupported) {
    return false;
  }

  if (isOwnFileModel(model)) {
    // A picture GGUF of no known family would otherwise be offered as a chat model.
    if (ownFileProblem(model)) return false;
    if (mediaRuntime) return hasCompleteInventoryModel(model);
  }
  if (mediaRuntime) {
    return (
      hasCompleteInventoryModel(model) &&
      isPresent(model.hubRepoId) &&
      routableToMediaPage(model.kind, model.localSource)
    );
  }

  if (!hasRunnableChatModel(model)) {
    return false;
  }

  return model.modelFormat === "gguf" || nonGgufRuntimeAvailable;
}

export function createHubModelConfigHandoff({
  requestId,
  model,
  selection,
}: {
  requestId: string;
  model: SelectedModelView;
  selection: HubModelRunSelection;
}): ModelConfigHandoffRequest | null {
  if (!isPresent(requestId)) {
    return null;
  }
  if (selection.precisionFolder) {
    return createPrecisionFolderHandoff(requestId, model, selection);
  }
  if (!hasRunnableChatModel(model)) {
    return null;
  }

  if (!hasValidSelection(model, selection)) {
    return null;
  }

  const usesLocalIdentity = model.isLocal && model.localSource !== "hf_cache";
  const id = usesLocalIdentity ? model.id : (model.hubRepoId ?? model.id);
  if (!isPresent(id)) {
    return null;
  }

  return {
    requestId,
    id,
    displayName: model.title,
    meta: createHandoffMeta(model, selection, usesLocalIdentity),
  };
}
