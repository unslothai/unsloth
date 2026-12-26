// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PipelineType } from "@huggingface/hub";

const HUB_AUDIO_TASKS: readonly PipelineType[] = [
  "text-to-speech",
  "text-to-audio",
  "automatic-speech-recognition",
  "audio-to-audio",
];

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

/** Typed searches drop the task server-side. */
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
