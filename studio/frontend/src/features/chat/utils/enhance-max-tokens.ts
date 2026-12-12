// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MAX_TOKENS = 2048;

// Unset, a local backend gives the rewrite whatever window the prompt leaves;
// a draft's length can exceed it. A provider's own minimum can sit above the cap.
export function enhanceMaxTokens(
  external: boolean,
  baseMaxTokens: number | undefined,
  draftLength: number,
): number | undefined {
  if (!external && draftLength > MAX_TOKENS) return undefined;
  return Math.max(baseMaxTokens ?? 0, MAX_TOKENS);
}
