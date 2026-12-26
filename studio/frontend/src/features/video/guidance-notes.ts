// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** At guidance 1 no video pipeline reads the negative prompt; below 1 it would steer towards it, or be ignored. */
export function usesNegativePrompt(guidance: number): boolean {
  return guidance > 1;
}

/** A loaded model whose own default is guidance 1 is distilled: it was trained without a guided pass. */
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
