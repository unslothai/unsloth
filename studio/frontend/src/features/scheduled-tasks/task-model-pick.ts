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

export interface TaskPickMeta {
  source: string;
  isDownloaded?: boolean;
  isDiffusion?: boolean;
  pipelineTag?: string | null;
  audioType?: string | null;
}

/** Why a pick cannot be a task's model: a task writes text, and never downloads before its run. */
export function taskPickRejection(
  meta: TaskPickMeta,
): "incompatible" | "missing" | null {
  if (meta.isDiffusion) return "incompatible";
  if (meta.audioType)
    return meta.audioType === "audio_vlm" ? null : "incompatible";
  if (meta.pipelineTag && NON_TEXT_TASKS.has(meta.pipelineTag))
    return "incompatible";
  if (meta.pipelineTag?.includes("diffusion")) return "incompatible";
  if (meta.source === "hub" && meta.isDownloaded === false) return "missing";
  return null;
}
