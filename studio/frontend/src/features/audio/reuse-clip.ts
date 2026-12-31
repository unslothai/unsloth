// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { VOICE_OPTION_NAMES } from "./audio-options.ts";
import type { AudioSourceSelection, ConvertMode } from "./audio-run-request";
import type { EditDelivery, EditMode } from "./edit-adapters";

type Scalar = boolean | number | string;

export interface ClipRecipe {
  voice: {
    source: "saved" | "builtin";
    voiceId: string | null;
    builtin: Scalar | null;
  };
  instructions: string;
  language: string;
  temperature: number | null;
  options: Record<string, Scalar>;
}

const text = (value: unknown) => (typeof value === "string" ? value : "");
const scalar = (value: unknown): value is Scalar =>
  ["boolean", "number", "string"].includes(typeof value);

export function clipRecipe(
  clip: {
    voice_id?: string | null;
    settings?: Record<string, unknown> | null;
  },
  voiceOption: string | null,
): ClipRecipe | null {
  const settings = clip.settings ?? {};
  if (!clip.voice_id && Object.keys(settings).every((name) => name === "seed"))
    return null;
  const kept =
    settings.options && typeof settings.options === "object"
      ? (settings.options as Record<string, unknown>)
      : {};
  const options: ClipRecipe["options"] = {};
  for (const [name, value] of Object.entries(kept))
    if (scalar(value) && name !== "seed" && name !== voiceOption)
      options[name] = value;
  // An older clip can hold its ready-made voice under another of the names.
  const older = VOICE_OPTION_NAMES.map((name) => kept[name]).find(scalar);
  const ready =
    (voiceOption && kept[voiceOption]) ??
    settings.voice ??
    (voiceOption ? older : null);
  return {
    voice: clip.voice_id
      ? { source: "saved", voiceId: clip.voice_id, builtin: null }
      : {
          source: "builtin",
          voiceId: null,
          builtin: scalar(ready) && ready !== "" ? ready : null,
        },
    instructions: text(settings.instructions),
    language: text(settings.language),
    temperature:
      typeof settings.temperature === "number" ? settings.temperature : null,
    options,
  };
}

export function editRecipe(clip: {
  prompt: string;
  source_clip_id?: string | null;
  reference_name?: string | null;
  settings?: Record<string, unknown> | null;
}): {
  edited: string;
  editedTouched: true;
  recipeText: string;
  undo: null;
  mode: EditMode;
  delivery?: EditDelivery;
  source?: AudioSourceSelection;
  transcript?: string;
  transcriptFor?: string | null;
  transcriptTouched?: false;
} {
  const {
    mode,
    speed,
    pitch_steps: pitchSteps,
    original_text,
    process,
    cut,
  } = clip.settings ?? {};
  const id = clip.source_clip_id;
  const transcript = process ? (cut ? "" : clip.prompt) : text(original_text);
  return {
    edited: clip.prompt,
    editedTouched: true,
    recipeText: clip.prompt,
    undo: null,
    mode: mode === "delivery" ? "delivery" : "words",
    ...(mode === "delivery" && {
      delivery: {
        speed: typeof speed === "number" ? speed : 1,
        pitchSteps: typeof pitchSteps === "number" ? pitchSteps : 0,
      },
    }),
    ...(id && {
      source: {
        kind: "clip",
        id,
        name: clip.reference_name ?? "Recording",
        durationS: null,
      },
      transcript,
      transcriptFor: transcript ? id : null,
      transcriptTouched: false,
    }),
  };
}

export function convertRecipe(clip: {
  settings?: Record<string, unknown> | null;
}): { mode?: ConvertMode; pitchAuto?: boolean; pitch?: number } {
  const { mode, pitch, pitch_auto: pitchAuto } = clip.settings ?? {};
  return {
    ...((mode === "speech" || mode === "singing") && { mode }),
    ...(typeof pitchAuto === "boolean" && {
      pitchAuto,
      pitch: typeof pitch === "number" ? pitch : 0,
    }),
  };
}
