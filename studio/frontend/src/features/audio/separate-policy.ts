// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SeparationGoal } from "./audio-cpp-catalog";
import type { AudioGenerationPresentation } from "./audio-page-policy";
import type { AudioSourceSelection } from "./audio-run-request";
import type { AudioToolPanel } from "./tools/types";

export const SEPARATE_EXPIRED_MESSAGE = "This recording expired. Add it again.";

/** Mirrors SEPARATE_MAX_SECONDS in studio/backend/routes/inference.py. */
export const SEPARATE_MAX_SECONDS = 600;

export const ROFORMER_FAMILIES: ReadonlySet<string> = new Set([
  "bs_roformer",
  "mel_band_roformer",
]);

export type SeparateBlockerKind =
  | "source"
  | "source-busy"
  | "source-expired"
  | "source-error"
  | "too-long";

export interface SeparateBlocker {
  kind: SeparateBlockerKind;
  reason: string;
}

function clock(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

export function separateBlocker({
  source,
  sourceBusy,
  sourceExpired,
  sourceError,
}: {
  source: AudioSourceSelection | null;
  sourceBusy: boolean;
  sourceExpired: boolean;
  sourceError: string | null;
}): SeparateBlocker | null {
  if (sourceBusy) {
    return {
      kind: "source-busy",
      reason: "Waiting for the track to finish uploading.",
    };
  }
  if (sourceError) return { kind: "source-error", reason: sourceError };
  if (!source) return { kind: "source", reason: "Add a recording." };
  if (sourceExpired) {
    return {
      kind: "source-expired",
      reason: SEPARATE_EXPIRED_MESSAGE,
    };
  }
  if (
    source.durationS !== null &&
    source.durationS > SEPARATE_MAX_SECONDS + 0.5
  ) {
    return {
      kind: "too-long",
      reason: `Separate takes recordings up to 10 minutes long. This one is ${clock(source.durationS)}.`,
    };
  }
  return null;
}

/** The rate was measured on these only. */
const TIMED_ON_CPU = new Set(["htdemucs", "htdemucs_6stems"]);

export function separateCpuWarning(
  family: string | null | undefined,
  device: string | null | undefined,
): string | null {
  if (device !== "cpu" || !family) return null;
  if (ROFORMER_FAMILIES.has(family)) {
    return "This model is very slow in CPU RAM: a short recording can take minutes. Under Load model into, Automatic uses the GPU if there is one.";
  }
  return TIMED_ON_CPU.has(family)
    ? "Slower in CPU RAM: about a second for each second of sound."
    : "This model is slower in CPU RAM. Under Load model into, Automatic uses the GPU if there is one.";
}

export interface OverlapValue {
  overlap: boolean;
}

export function overlapRequest(value: OverlapValue | undefined): {
  options?: { num_overlap: number };
} {
  return value?.overlap === false ? { options: { num_overlap: 1 } } : {};
}

export function overlapReloads(
  lastOverlap: boolean | undefined,
  overlap: boolean,
): boolean {
  return (lastOverlap ?? true) !== overlap;
}

const GOAL_COPY: Record<
  SeparationGoal,
  { verb: string; oneFile: boolean }
> = {
  stems: { verb: "Separating", oneFile: false },
  voice: {
    verb: "Isolating the voice",
    oneFile: true,
  },
  restore: {
    verb: "Restoring",
    oneFile: true,
  },
  speakers: {
    verb: "Separating",
    oneFile: false,
  },
};

const goalCopy = (goal: SeparationGoal | null | undefined) =>
  GOAL_COPY[goal ?? "stems"];

export function separateVerb(goal: SeparationGoal | null | undefined): string {
  return goalCopy(goal).verb;
}

export function separateRunOptions<T>(
  toolOptions: Readonly<Record<string, T>> | undefined,
  specOptions: Readonly<Record<string, T>>,
): Record<string, T> | undefined {
  const merged = { ...(toolOptions ?? {}), ...specOptions };
  return Object.keys(merged).length > 0 ? merged : undefined;
}

export function separatePresentation(
  presentation: AudioGenerationPresentation | null,
  phase: string | null,
  reloading: boolean,
  goal: SeparationGoal | null = null,
): AudioGenerationPresentation | null {
  if (!presentation) return null;
  const verb = separateVerb(goal);
  switch (phase) {
    case "preparing":
      return { ...presentation, status: "Preparing the recording…" };
    case "generating":
      return {
        ...presentation,
        status: reloading
          ? `Reloading the model with the new overlap, then ${verb.toLowerCase()}…`
          : `${verb}…`,
      };
    case "finishing":
      return {
        ...presentation,
        status: goalCopy(goal).oneFile ? "Saving…" : "Saving the parts…",
      };
    case "stopping":
      return { ...presentation, status: "Stopping…" };
    default:
      return presentation;
  }
}

/** Overlap is a load-time setting, so changing it reloads the model. */
export const roformerOverlapLogic: Omit<
  AudioToolPanel<OverlapValue>,
  "Component"
> = {
  id: "roformer-overlap",
  families: [...ROFORMER_FAMILIES],
  workflows: ["separate"],
  title: "Overlap",
  claims: [],
  initial: () => ({ overlap: true }),
  toRequest: (value) => overlapRequest(value),
};
