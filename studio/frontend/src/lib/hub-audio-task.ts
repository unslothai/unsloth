// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PipelineType } from "@huggingface/hub";
import type { AudioCppTool } from "@/features/audio";

const HUB_AUDIO_TASKS: readonly PipelineType[] = [
  "text-to-speech",
  "text-to-audio",
  "automatic-speech-recognition",
  "audio-to-audio",
];

const TOOL_TASKS: Readonly<Record<AudioCppTool, readonly PipelineType[]>> = {
  speak: ["text-to-speech"],
  clone: [],
  design: [],
  edit: [],
  convert: [],
  music: ["text-to-audio"],
  sounds: [],
  separate: [],
  clean: [],
  transcribe: ["automatic-speech-recognition"],
};

export const hubTasksForTool = (tool: AudioCppTool): readonly PipelineType[] =>
  TOOL_TASKS[tool];

export function hubAudioToolSearch(
  raw: unknown,
  capability: string | undefined,
): AudioCppTool | undefined {
  return capability === "audio" && typeof raw === "string" && Object.hasOwn(TOOL_TASKS, raw)
    ? (raw as AudioCppTool)
    : undefined;
}

export function hubAudioTaskSearch(
  raw: unknown,
  capability: string | undefined,
): PipelineType[] | undefined {
  if (capability !== "audio") return undefined;
  const tasks = (Array.isArray(raw) ? raw : [raw]).filter(
    (task): task is PipelineType =>
      HUB_AUDIO_TASKS.includes(task as PipelineType),
  );
  return tasks.length > 0 ? tasks : undefined;
}

export function matchesHubAudioTask(
  pipelineTag: string | null | undefined,
  tasks: readonly PipelineType[] | null | undefined,
): boolean {
  return (
    !tasks ||
    tasks.length === 0 ||
    !pipelineTag ||
    tasks.includes(pipelineTag as PipelineType)
  );
}
