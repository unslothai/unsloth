// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type QuoteParts = { text: string; comment: string };

/** Selected reply text as the composer keeps it: line endings unified, runs of blank lines folded. */
export function normalizeQuoteText(text: string): string {
  return text
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function quoteChipLabel(text: string, max = 48): string {
  const flat = normalizeQuoteText(text).replace(/\s+/g, " ");
  return flat.length > max ? `${flat.slice(0, max - 1).trimEnd()}…` : flat;
}
