// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DiffusionLoraInfo } from "../api.ts";

export interface StepRecipe {
  steps: number;
  guidance: number;
}

const NAMED_STEPS =
  /(?:^|[^0-9.])([1-9]|1[0-6])[-_ ]?step(?:s(?![a-z0-9]|[-_ ]?\d{3,5}(?!\d))|(?![a-z0-9]|[-_ ]?\d))/;
const TURBO_AS_LORA = /turbo[-_]lora[-_](?:avg[-_])?(?:rank|r)[-_]?\d/;

export function namedLoraRecipe(name: string): StepRecipe | null {
  const id = name.trim().toLowerCase();
  const krea = /krea[-_ ]?2(?![0-9])/.test(id);
  if (!krea && !/(?:qwen|(?:^|[^a-z])q)[-_ ]?image/.test(id)) return null;
  const cut = id.indexOf(":");
  const parts = cut > 0 ? [id.slice(cut + 1), id.slice(0, cut)] : [id];
  const guidance = krea ? 0 : 1; // both: one pass, no negative prompt
  for (const part of parts) {
    // "krea-2-step" is not two steps.
    const own = (part.split("/").pop() ?? "").replace(/krea[-_ ]?2(?![0-9])/, "krea");
    const steps = NAMED_STEPS.exec(own);
    if (steps) return { steps: Number(steps[1]), guidance };
    if (TURBO_AS_LORA.test(own) && (krea || own.includes("2.1"))) return { steps: 8, guidance };
  }
  return null;
}

export function loraPresetRecipe(
  selected: ReadonlyArray<{ id: string; weight?: number }>,
  catalog: ReadonlyArray<DiffusionLoraInfo>,
): StepRecipe | null {
  for (const spec of selected) {
    if (spec.weight === 0) continue;
    const id = spec.id.trim();
    const preset = catalog.find((l) => l.id === id);
    if (preset?.recommended_steps) {
      return { steps: preset.recommended_steps, guidance: preset.recommended_guidance ?? 1 };
    }
    const named = namedLoraRecipe(preset?.source === "local" ? preset.display_name : id);
    if (named) return named;
  }
  return null;
}

export function pickRecipe(
  modelDefaults: StepRecipe,
  selected: ReadonlyArray<{ id: string; weight?: number }>,
  catalog: ReadonlyArray<DiffusionLoraInfo>,
): StepRecipe {
  return loraPresetRecipe(selected, catalog) ?? modelDefaults;
}

/** The steps and guidance put in the form, and the ones it has without a speed LoRA. */
export interface HeldRecipe {
  shown: StepRecipe;
  model: StepRecipe;
  /** The loaded model takes no LoRAs, so a selected one waits without its steps. */
  off?: boolean;
}

/** A speed LoRA that is still selected keeps its recipe; without one the form's own comes back. */
export function recipeForLoras(
  held: HeldRecipe,
  selected: ReadonlyArray<{ id: string; weight?: number }>,
  catalog: ReadonlyArray<DiffusionLoraInfo>,
): StepRecipe {
  const active = (held.off ? [] : selected).flatMap((spec) => loraPresetRecipe([spec], catalog) ?? []);
  const same = ({ steps, guidance }: StepRecipe) => steps === held.shown.steps && guidance === held.shown.guidance;
  return active.find(same) ?? active[0] ?? held.model;
}
