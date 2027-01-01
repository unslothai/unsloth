// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function usesNegativePrompt(guidance: number): boolean {
  return guidance > 1;
}

/** Default guidance 1: distilled. */
function isDistilled(defaultGuidance: number | null | undefined): boolean {
  return defaultGuidance === 1;
}

export function negativePromptHint(defaultGuidance: number | null | undefined): string {
  return isDistilled(defaultGuidance)
    ? "This model runs at guidance 1, where a negative prompt has no effect. Say in the prompt what you want to see instead."
    : "What to steer the video away from. Only used when guidance is above 1.";
}

export function guidanceNote(defaultGuidance: number | null | undefined, guidance: number): string | null {
  return isDistilled(defaultGuidance) && guidance > 1
    ? "This model is made for guidance 1. Higher values can take twice as long and overdrive the colors."
    : null;
}

export function fixedRecipeNote(
  defaults: { steps: number; guidance: number; fixed_recipe?: boolean } | null | undefined,
  steps: number,
  guidance: number,
): string | null {
  return defaults?.fixed_recipe && (steps !== defaults.steps || guidance !== defaults.guidance)
    ? `This model always runs ${defaults.steps} steps at guidance ${defaults.guidance}. Other values are set back.`
    : null;
}
