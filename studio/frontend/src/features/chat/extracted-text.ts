// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const MAX_COMMENTED_CHARS = 200;

export function commentLine(kind: string, author: string, on: string, text: string): string {
  const quote = on.length > MAX_COMMENTED_CHARS ? `${on.slice(0, MAX_COMMENTED_CHARS)}…` : on;
  return `[${kind}${author && ` by ${author}`}${quote && ` on "${quote}"`}: ${text}]`;
}

/** collapses extractor spacing while keeping source line breaks. */
export function normalizeExtractedText(text: string): string {
  return text
    .replace(/[^\S\n]+/g, " ")
    .replace(/ ?\n ?/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}
