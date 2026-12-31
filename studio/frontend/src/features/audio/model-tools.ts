// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUDIO_CPP_SEP_AUDIO_TYPE,
  type AudioCppTool,
  audioCppModelFor,
  audioCppToolsFor,
} from "./audio-cpp-catalog";
import { audioTaskFor, isMusicGenerationModel } from "./catalog";
import { npuTtsModelFor } from "./npu-speech";
import {
  type AudioWorkflowId,
  audioWorkflowForAudioType,
  audioWorkflowForTask,
} from "./workflows";

export type AudioTool = AudioCppTool;

const TOOLS: readonly AudioTool[] = [
  "speak",
  "clone",
  "design",
  "edit",
  "convert",
  "music",
  "sounds",
  "separate",
  "clean",
  "transcribe",
];

export interface AudioModelRow {
  id: string;
  task?: string | null;
  audioType?: string | null;
  audioWorkflows?: readonly string[] | null;
  audioTools?: readonly string[] | null;
  tags?: readonly string[] | null;
}

export interface AudioToolEntry {
  tools: Readonly<Record<string, string>>;
  supported: boolean;
  sings?: boolean | null;
}

export type AudioToolCatalog = ReadonlyMap<string, AudioToolEntry>;

const known = (tools: readonly string[]) =>
  TOOLS.filter((tool) => tools.includes(tool));

export const catalogKey = (id: string) =>
  id.trim().toLowerCase().replace(/\/+$/, "");

const AUDIO_CPP_NAME = /audio[-_.]?cpp/i;

export function toolsOf(
  row: AudioModelRow,
  catalog?: AudioToolCatalog,
): readonly AudioTool[] | null {
  if (row.audioTools?.length) return known(row.audioTools);
  const npu = npuTtsModelFor(row.id);
  if (npu) return [npu.tool];
  const entry = catalog?.get(catalogKey(row.id));
  if (entry?.supported) return known(Object.keys(entry.tools));
  const seed = audioCppModelFor(row.id);
  if (seed) return known(audioCppToolsFor(seed));
  const task = audioTaskFor(row.id);
  if (entry && !task) return [];
  if (row.audioWorkflows?.length) return known(row.audioWorkflows);
  if (row.audioType === AUDIO_CPP_SEP_AUDIO_TYPE) return ["separate"];
  if (isMusicGenerationModel(row.id, row.audioType)) return ["music"];
  if (row.audioType) return [audioWorkflowForAudioType(row.audioType)];
  if ([row.id, ...(row.tags ?? [])].some((name) => AUDIO_CPP_NAME.test(name)))
    return null;
  const workflow: AudioWorkflowId | null =
    audioWorkflowForTask(row.task) ??
    (task === "stt" ? "transcribe" : task === "tts" ? "speak" : null);
  return workflow && [workflow];
}

export function servesTool(
  row: AudioModelRow,
  tool: AudioTool,
  catalog?: AudioToolCatalog,
): boolean {
  return toolsOf(row, catalog)?.includes(tool) === true;
}

export function speaksInCopiedVoices(
  row: AudioModelRow,
  catalog?: AudioToolCatalog,
): boolean {
  return servesTool(row, "speak", catalog) && servesTool(row, "clone", catalog);
}

export function singsLyrics(id: string, catalog?: AudioToolCatalog): boolean {
  return (
    (catalog?.get(catalogKey(id))?.sings ?? audioCppModelFor(id)?.sings) !== false
  );
}

export interface LoadedAudioModel {
  audio_tools?: readonly string[] | null;
  audio_workflows?: readonly string[] | null;
  audio_type?: string | null;
}

export function toolsOfLoaded(model: LoadedAudioModel): readonly AudioTool[] {
  if (model.audio_tools?.length) return known(model.audio_tools);
  if (model.audio_workflows?.length) return known(model.audio_workflows);
  return [audioWorkflowForAudioType(model.audio_type)];
}

export function toolForLoaded(model: LoadedAudioModel, tool: AudioTool): AudioTool {
  const tools = toolsOfLoaded(model);
  if (tools.includes(tool) && tool !== "transcribe") return tool;
  return tools.find((one) => one !== "transcribe") ?? "speak";
}
