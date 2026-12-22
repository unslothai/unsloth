// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Characters the model is sent for a file, noted when the composer reads it. */
const lengths = new WeakMap<File, number>();

export function noteAttachmentLength(file: File, text: string | null): void {
  lengths.set(file, text?.length ?? 0);
}

// The estimate the chat's own count uses until a model has counted.
const CHARS_PER_TOKEN = 4;
const VERY_LONG_TOKENS = 100_000;

/** The size of a file worth a warning before it is sent: more than the model reads at once, or very long for any. */
export function longAttachmentTokens(file: File | undefined, contextLength: number | null): number | null {
  const tokens = Math.round((file ? (lengths.get(file) ?? 0) : 0) / CHARS_PER_TOKEN);
  return tokens > Math.min(contextLength ?? VERY_LONG_TOKENS, VERY_LONG_TOKENS) ? tokens : null;
}
