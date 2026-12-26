// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const REASONING_ENABLED_PREFIX = "unsloth_model_reasoning_enabled::";

function readPin(modelId: string): boolean | null {
  try {
    const raw = localStorage.getItem(`${REASONING_ENABLED_PREFIX}${modelId}`);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch {
    // Private mode or full storage.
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
    // Private mode or full storage.
  }
}

// Mirrors llama_cpp.py: Qwen3.5/3.6 up to 9B default Think off.
export function reasoningDefaultOnLoad(
  modelId: string,
  supportsReasoning: boolean,
): boolean {
  if (!supportsReasoning) return false;
  const mid = modelId.toLowerCase();
  if (!mid.includes("qwen3.5") && !mid.includes("qwen3.6")) return true;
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
  // Same-model reload: previous value beats pin, as chat switches restore without writing it.
  if (options.reloadingSameModel) return options.previousEnabled;
  if (options.pinned !== null) return options.pinned;
  return options.reasoningDefault;
}
