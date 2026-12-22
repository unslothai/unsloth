// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const lengths = new WeakMap<File, number>();

export function noteAttachmentLength(file: File, text: string | null): void {
  lengths.set(file, text?.length ?? 0);
}

const CHARS_PER_TOKEN = 4;
const VERY_LONG_TOKENS = 100_000;

export function longAttachmentTokens(file: File | undefined, contextLength: number | null): number | null {
  const tokens = Math.round((file ? (lengths.get(file) ?? 0) : 0) / CHARS_PER_TOKEN);
  return tokens > Math.min(contextLength ?? VERY_LONG_TOKENS, VERY_LONG_TOKENS) ? tokens : null;
}
