// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


type Scalar = boolean | number | string;

export interface ClipRecipe {
  voice: { saved: string; name: string } | { ready: Scalar } | null;
  instructions: string;
  language: string;
  temperature: number | null;
  /** The model's own settings, without the voice and the seed: the same seed would make the same clip. */
  options: Record<string, Scalar>;
}

const text = (value: unknown) => (typeof value === "string" ? value : "");
const scalar = (value: unknown): value is Scalar =>
  ["boolean", "number", "string"].includes(typeof value);

export function clipRecipe(
  clip: {
    voice_id?: string | null;
    reference_name?: string | null;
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
      ? { saved: clip.voice_id, name: clip.reference_name ?? "Saved voice" }
      : scalar(ready) && ready !== ""
        ? { ready }
        : null,
    instructions: text(settings.instructions),
    language: text(settings.language),
    temperature:
      typeof settings.temperature === "number" ? settings.temperature : null,
    options,
  };
}
