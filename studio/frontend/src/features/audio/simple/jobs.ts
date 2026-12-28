// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { AudioWorkflowId } from "../workflows";

export type SimpleJob = "sounds" | "clean" | "design";
export type SimpleTool = AudioWorkflowId | SimpleJob;

export const JOB_WORKFLOW: Record<SimpleJob, AudioWorkflowId> = {
  sounds: "music",
  clean: "separate",
  design: "speak",
};

export const isJob = (id: string): id is SimpleJob => id in JOB_WORKFLOW;

export const workflowOfTool = (tool: SimpleTool): AudioWorkflowId =>
  isJob(tool) ? JOB_WORKFLOW[tool] : tool;

export const DESIGN_LINE =
  "Hello there. This is how I sound when I talk, when I tell a story, and when I ask you a question. So, what should I say next?";

interface OpenModel {
  active_model?: string | null;
  audio_music?: unknown;
  audio_separation?: unknown;
  audio_required_inputs?: readonly string[] | null;
}

const DESIGNS = /Qwen3-TTS.*VoiceDesign|MOSS-VoiceGenerator|Maya1|VoxCPM2/i;

const NEEDS_DESCRIPTION = /Qwen3-TTS.*VoiceDesign|MOSS-VoiceGenerator|Maya1/i;

const modesOf = (music: unknown): string[] | null => {
  const modes = (music as { modes?: { id?: string }[] } | null)?.modes;
  return Array.isArray(modes) ? modes.map(({ id }) => id ?? "") : null;
};

export function fitsJob(
  status: OpenModel | null,
  workflow: AudioWorkflowId,
  job: SimpleJob | null,
): boolean {
  if (!status) return false;
  if (workflow === "music") {
    const modes = modesOf(status.audio_music);
    if (!modes) return job !== "sounds";
    return modes.includes(job === "sounds" ? "sfx" : "song");
  }
  if (workflow === "separate") {
    const goal =
      (status.audio_separation as { goal?: string } | null)?.goal ?? "stems";
    return (goal === "voice" || goal === "restore") === (job === "clean");
  }
  if (workflow === "speak")
    return job === "design"
      ? DESIGNS.test(status.active_model ?? "")
      : !status.audio_required_inputs?.includes("instruct") &&
          !NEEDS_DESCRIPTION.test(status.active_model ?? "");
  return true;
}

const SOUNDS_ONLY = /-SFX|ControlFoley/i;
const SOUNDS_TOO = /Stable-Audio-3-Medium|MiDashengLM-Gen/i;

export const nameSings = (id: string) =>
  !/Stable-Audio|MiDashengLM-Gen/i.test(id);

export function nameFitsJob(
  id: string,
  workflow: AudioWorkflowId,
  job: SimpleJob | null,
  goal: string | null = null,
): boolean {
  if (workflow === "music")
    return job === "sounds"
      ? SOUNDS_ONLY.test(id) || SOUNDS_TOO.test(id)
      : !SOUNDS_ONLY.test(id);
  if (workflow === "separate")
    return (goal === "voice" || goal === "restore") === (job === "clean");
  if (workflow === "speak")
    return job === "design" ? DESIGNS.test(id) : !NEEDS_DESCRIPTION.test(id);
  return true;
}

export const jobOfModel = (
  id: string,
  workflow: AudioWorkflowId,
  goal: string | null = null,
): SimpleJob | null =>
  nameFitsJob(id, workflow, null, goal)
    ? null
    : ((Object.keys(JOB_WORKFLOW) as SimpleJob[]).find(
        (job) =>
          JOB_WORKFLOW[job] === workflow &&
          nameFitsJob(id, workflow, job, goal),
      ) ?? null);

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
