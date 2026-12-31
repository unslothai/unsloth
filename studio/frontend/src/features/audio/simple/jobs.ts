// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isJob, JOB_WORKFLOW, workflowOfTool } from "../audio-cpp-catalog.ts";
import type { AudioTool } from "../model-tools";
import type { AudioWorkflowId } from "../workflows";

export { isJob, JOB_WORKFLOW, workflowOfTool };

export type SimpleJob = keyof typeof JOB_WORKFLOW;
export type SimpleTool = AudioTool;

export const jobOfTools = (
  tools: readonly SimpleTool[] | null,
  workflow: AudioWorkflowId,
): SimpleJob | null =>
  !tools || tools.includes(workflow)
    ? null
    : (tools.filter(isJob).find((job) => JOB_WORKFLOW[job] === workflow) ?? null);

export const DESIGN_LINE =
  "Hello there. This is how I sound when I talk, when I tell a story, and when I ask you a question. So, what should I say next?";

interface Made {
  audio?: {
    workflow: string;
    role: string | null;
    mode: string | null;
    style?: string | null;
  } | null;
  media?: { prompt: string } | null;
}

export const isDesigned = ({ audio, media }: Made) =>
  audio?.workflow === "speak" &&
  Boolean(audio.style) &&
  media?.prompt === DESIGN_LINE;

const CLEANED = new Set(["voice", "restored"]);

export function toolOf(item: Made): SimpleTool | null {
  const { audio } = item;
  if (!audio) return null;
  if (audio.workflow === "music" && audio.mode === "sfx") return "sounds";
  if (audio.workflow === "separate" && CLEANED.has(audio.role ?? ""))
    return "clean";
  if (isDesigned(item)) return "design";
  return audio.workflow as AudioWorkflowId;
}
