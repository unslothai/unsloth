// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A closing fence stands on its own line; a sloppy one still closes at the next run.
// Unclosed fences are anchored to line start; unanchored, a stray ``` swallowed the message.
export const FENCED_CODE =
  /(?:^|\n)[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(?<fence>`{3,}|~{3,})[^`\n]*(?=\n)[\s\S]*?\n[ \t>]*\k<fence>[`~]*(?=[ \t]*(?:\n|$))|```[\s\S]*?```|~~~[\s\S]*?~~~|(?:^|\n)[ \t]{0,3}(?:```(?![\s\S]*?```)|~~~(?![\s\S]*?~~~))[\s\S]*$/;
