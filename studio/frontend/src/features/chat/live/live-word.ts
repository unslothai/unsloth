// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Imports nothing, so files that load with the app can ask without pulling in the Markdown parser.

const LIVE_WORD_RE = /(?:```|~~~)[\t ]*(?:svg|html|xml|jsx|tsx)(?:[\t ]+|[-:])live(?!\S)/i;

export function mayHoldLive(text: string): boolean {
  return LIVE_WORD_RE.test(text);
}

export function liveSource(source: string): string {
  return source.replace(/\r\n?/g, "\n").trimEnd();
}
