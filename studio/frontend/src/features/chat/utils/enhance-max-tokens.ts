// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MAX_TOKENS = 2048;

// Unset: a window-sized backend (llama-server) fits it to what the prompt leaves.
export function enhanceMaxTokens(
  windowSized: boolean,
  baseMaxTokens: number | undefined,
  draftLength: number,
): number | undefined {
  if (windowSized && draftLength > MAX_TOKENS) return undefined;
  return Math.max(baseMaxTokens ?? 0, MAX_TOKENS);
}
