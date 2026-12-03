// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const CONTEXT_OR_MEMORY_FAILURE_PATTERNS: readonly RegExp[] = [
  /\bout of memory\b/i,
  /\bnot enough memory\b/i,
  /\binsufficient memory\b/i,
  /\bcudamalloc\b/i,
  /\bhipoutofmemory\b/i,
  /\boutofdevicememory\b/i,
  /\bfailed to allocate\b/i,
  /\bcould(?:n't| not) allocate\b/i,
  /\bfailed to create (?:llama_)?context\b/i,
  /\bfailed to initialize the context\b/i,
  /\bcontext of [\d,]+ tokens does not fit\b/i,
  /\bno context fits\b/i,
  /\blower the context\b/i,
  /\bcontext (?:length|window)\b/i,
  /\bkv cache\b/i,
  /\bexceeds? (?:available |estimated )?(?:vram|memory)\b/i,
];

/** Whether a model-load error indicates memory or context-size exhaustion where lowering context helps. */
export function isContextOrMemoryLoadFailure(message: string): boolean {
  if (!message) {
    return false;
  }
  return CONTEXT_OR_MEMORY_FAILURE_PATTERNS.some((pattern) =>
    pattern.test(message),
  );
}

export function loadFailureToastParts(message: string): {
  summary: string;
  detail: string;
} {
  let visible = message;
  for (const marker of ["\n\nllama-server output:", "\n\nFull log: "]) {
    const at = visible.indexOf(marker);
    if (at !== -1) {
      visible = visible.slice(0, at);
    }
  }
  const [summary, ...rest] = visible.trim().split("\n");
  return { summary, detail: rest.join("\n").trim() };
}
