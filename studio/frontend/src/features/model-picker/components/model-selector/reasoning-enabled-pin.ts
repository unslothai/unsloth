// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const REASONING_ENABLED_PREFIX = "unsloth_model_reasoning_enabled::";

function readPin(modelId: string): boolean | null {
  try {
    const raw = localStorage.getItem(`${REASONING_ENABLED_PREFIX}${modelId}`);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch {
    // Private mode, or storage is full.
  }
  return null;
}

export function pinnedReasoningEnabled(
  modelId: string | null | undefined,
): boolean | null {
  return modelId ? readPin(modelId) : null;
}

export function persistReasoningEnabled(
  modelId: string,
  enabled: boolean,
): void {
  if (!modelId) return;
  try {
    localStorage.setItem(
      `${REASONING_ENABLED_PREFIX}${modelId}`,
      String(enabled),
    );
  } catch {
    // Private mode, or storage is full.
  }
}

// Qwen3.5/3.6 at 9B or below default Think off, like the backend gate in llama_cpp.py.
export function reasoningDefaultOnLoad(
  modelId: string,
  supportsReasoning: boolean,
): boolean {
  if (!supportsReasoning) return false;
  const mid = modelId.toLowerCase();
  if (!mid.includes("qwen3.5") && !mid.includes("qwen3.6")) return true;
  // Right to left, so the file name beats the repo; the trailing boundary rejects "8bit".
  const sizeRe = /(?:^|[-_.])(\d+\.?\d*)\s*([bm])(?:$|[-_.])/;
  const sizeMatch = mid
    .replace(/\\/g, "/")
    .split("/")
    .reduceRight<RegExpMatchArray | null>(
      (found, seg) => found ?? seg.match(sizeRe),
      null,
    );
  if (!sizeMatch) return true;
  const size = parseFloat(sizeMatch[1]);
  const sizeB = sizeMatch[2] === "m" ? size / 1000 : size;
  return sizeB > 9;
}

export function resolveReasoningEnabledOnLoad(options: {
  reasoningAlwaysOn: boolean;
  supportsReasoning: boolean;
  supportsReasoningOff: boolean;
  pinned: boolean | null;
  reloadingSameModel: boolean;
  previousEnabled: boolean;
  reasoningDefault: boolean;
}): boolean {
  if (options.reasoningAlwaysOn) return true;
  if (!options.supportsReasoning) return options.reasoningDefault;
  if (!options.supportsReasoningOff) return true;
  // Not the pin: a chat switch restores its value without writing it.
  if (options.reloadingSameModel) return options.previousEnabled;
  if (options.pinned !== null) return options.pinned;
  return options.reasoningDefault;
}
