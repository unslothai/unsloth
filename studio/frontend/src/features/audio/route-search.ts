// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUDIO_CPP_AUDIO_TYPES,
  type AudioCppTool,
  audioCppModelFor,
  audioCppToolsFor,
  workflowOfTool,
} from "./audio-cpp-catalog";
import {
  type AudioWorkflowId,
  MUSIC_AUDIO_TYPES,
  audioWorkflowForTask,
  isAudioWorkflowId,
} from "./workflows";

const NATIVE_AUDIO_TYPES = new Set([
  "higgs_tts2",
  "moss_tts_local",
  "moss_tts_nano",
  "higgs_tts3",
  "minimax_music3",
  ...AUDIO_CPP_AUDIO_TYPES,
]);

const AUDIO_ROUTE_TASKS: ReadonlySet<string> = new Set([
  "text-to-speech",
  "automatic-speech-recognition",
  "text-to-audio",
]);

export interface AudioRouteSearch {
  model?: string;
  quant?: string;
  ggufQuant?: string;
  task?: string;
  audioType?: string;
  loadId?: string;
  /** Without this, a suffixless GGUF id reads as Transformers. */
  gguf?: boolean;
  item?: string;
  workflow?: AudioWorkflowId;
}

export function validateAudioSearch(
  search: Record<string, unknown>,
): AudioRouteSearch {
  return {
    ...(typeof search.model === "string" ? { model: search.model } : {}),
    ...(typeof search.quant === "string" ? { quant: search.quant } : {}),
    ...(typeof search.ggufQuant === "string"
      ? { ggufQuant: search.ggufQuant }
      : {}),
    ...(typeof search.task === "string" && AUDIO_ROUTE_TASKS.has(search.task)
      ? { task: search.task }
      : {}),
    ...(typeof search.audioType === "string" &&
    NATIVE_AUDIO_TYPES.has(search.audioType)
      ? { audioType: search.audioType }
      : {}),
    ...(typeof search.loadId === "string" && search.loadId.trim()
      ? { loadId: search.loadId }
      : {}),
    ...(search.gguf === true || search.gguf === "true" ? { gguf: true } : {}),
    ...(typeof search.item === "string" ? { item: search.item } : {}),
    ...(isAudioWorkflowId(search.workflow)
      ? { workflow: search.workflow }
      : {}),
  };
}

export function audioRouteIntent(search: {
  task?: string | null;
  workflow?: string | null;
}): AudioWorkflowId | null {
  if (isAudioWorkflowId(search.workflow)) {
    return search.workflow;
  }
  return audioWorkflowForTask(search.task);
}

export type AudioWorkflowUrlAction =
  | { kind: "intent"; workflow: AudioWorkflowId }
  | { kind: "write"; workflow: AudioWorkflowId }
  | { kind: "none" };

export function audioWorkflowUrlAction({
  urlWorkflow,
  lastSynced,
  committed,
  hasModel,
  hasItem,
}: {
  urlWorkflow: AudioWorkflowId | null;
  lastSynced: AudioWorkflowId | null;
  committed: AudioWorkflowId;
  hasModel: boolean;
  hasItem: boolean;
}): AudioWorkflowUrlAction {
  // The model and Library handoffs own the URL until cleanup.
  if (hasModel || hasItem) return { kind: "none" };
  if (urlWorkflow !== null && lastSynced === null) {
    return { kind: "intent", workflow: urlWorkflow };
  }
  if (urlWorkflow === committed) return { kind: "none" };
  if (urlWorkflow !== null && urlWorkflow !== lastSynced) {
    return { kind: "intent", workflow: urlWorkflow };
  }
  return { kind: "write", workflow: committed };
}

export function audioWorkflowForPick(pick: {
  id: string;
  task?: string | null;
  audioType?: string | null;
  audioTools?: readonly string[] | null;
}): AudioWorkflowId | null {
  const asked =
    pick.task === "audio-to-audio" ? "separate" : audioWorkflowForTask(pick.task);
  const seed = audioCppModelFor(pick.id);
  const tools = pick.audioTools?.length
    ? (pick.audioTools as readonly AudioCppTool[])
    : seed
      ? audioCppToolsFor(seed)
      : [];
  const runs = tools.map(workflowOfTool).filter(isAudioWorkflowId);
  if (runs.length > 0) {
    if (asked !== null && runs.includes(asked)) return asked;
    return runs.includes("speak") ? "speak" : runs[0];
  }
  return (asked ?? "speak") === "speak" && MUSIC_AUDIO_TYPES.has(pick.audioType ?? "")
    ? "music"
    : asked;
}

export function audioPickSearch(
  id: string,
  pick: {
    ggufFilename?: string | null;
    ggufVariant?: string | null;
    task?: string | null;
    audioType?: string | null;
    audioTools?: readonly string[] | null;
    loadId?: string | null;
    isGguf?: boolean | null;
  },
): AudioRouteSearch {
  return {
    model: id,
    // `quant` is the gguf filename; labels go in ggufQuant.
    quant: pick.ggufFilename ?? undefined,
    ggufQuant: pick.ggufVariant ?? undefined,
    task: pick.task ?? undefined,
    audioType: pick.audioType ?? undefined,
    loadId: pick.loadId ?? undefined,
    gguf: pick.isGguf ? true : undefined,
    workflow:
      audioWorkflowForPick({
        id,
        task: pick.task,
        audioType: pick.audioType,
        audioTools: pick.audioTools,
      }) ?? undefined,
  };
}
