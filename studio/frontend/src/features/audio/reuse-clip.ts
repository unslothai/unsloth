// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { AudioSourceSelection, ConvertMode } from "./audio-run-request";
import type { EditDelivery, EditMode } from "./edit-adapters";

type Scalar = boolean | number | string;

export interface ClipRecipe {
  /** A saved voice, a ready-made one, or the model's own. */
  voice: {
    source: "saved" | "builtin";
    voiceId: string | null;
    builtin: Scalar | null;
  };
  instructions: string;
  language: string;
  temperature: number | null;
  /** Without the seed, which would repeat the clip. */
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
  const ready = (voiceOption && kept[voiceOption]) ?? settings.voice;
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

/** The recording an edit was made from, what it said, and what it was to say. */
export function editRecipe(clip: {
  prompt: string;
  source_clip_id?: string | null;
  reference_name?: string | null;
  settings?: Record<string, unknown> | null;
}): {
  edited: string;
  editedTouched: true;
  mode: EditMode;
  delivery?: EditDelivery;
  source?: AudioSourceSelection;
  transcript?: string;
  transcriptFor?: string | null;
} {
  const {
    mode,
    speed,
    pitch_steps: pitchSteps,
    original_text,
  } = clip.settings ?? {};
  const id = clip.source_clip_id;
  const transcript = text(original_text);
  return {
    edited: clip.prompt,
    editedTouched: true,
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
    }),
  };
}

/** How a voice was changed, beside its two recordings. */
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
