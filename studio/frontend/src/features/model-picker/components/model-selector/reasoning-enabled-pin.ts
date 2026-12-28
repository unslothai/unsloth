// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const REASONING_ENABLED_PREFIX = "unsloth_model_reasoning_enabled::";

function readPin(modelId: string): boolean | null {
  try {
    const raw = localStorage.getItem(`${REASONING_ENABLED_PREFIX}${modelId}`);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch {
    // ok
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
    // ok
  }
}

const LOCAL_EFFORT_KEY = "unsloth_local_model_reasoning_effort";

function readLocalEfforts(): Record<string, unknown> {
  try {
    const saved: unknown = JSON.parse(
      localStorage.getItem(LOCAL_EFFORT_KEY) ?? "{}",
    );
    if (saved && typeof saved === "object" && !Array.isArray(saved)) {
      return saved as Record<string, unknown>;
    }
  } catch {
    // ok
  }
  return {};
}

/** The level the user picked while this local model was loaded. */
export function persistLocalReasoningEffort(
  modelId: string,
  effort: string,
): void {
  try {
    localStorage.setItem(
      LOCAL_EFFORT_KEY,
      JSON.stringify({ ...readLocalEfforts(), [modelId]: effort }),
    );
  } catch {
    // ok
  }
}

/**
 * The user's pick for this model, else the model's own default when the saved level was picked for another model.
 * Null: nothing is known per model, so the saved level decides.
 */
export function localReasoningEffort<T extends string>(
  modelIds: readonly (string | null | undefined)[],
  levels: readonly T[],
  modelDefault: string | null | undefined,
): T | null {
  const efforts = readLocalEfforts();
  const offered = (level: unknown) =>
    levels.find((candidate) => candidate === level) ?? null;
  for (const id of modelIds) {
    const picked =
      id && Object.hasOwn(efforts, id) ? offered(efforts[id]) : null;
    if (picked) return picked;
  }
  return Object.keys(efforts).length > 0 ? offered(modelDefault) : null;
}

// Mirrors llama_cpp.py: Qwen3.5/3.6 to 9B default Think off.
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
  // A switch writes no pin.
  if (options.reloadingSameModel) return options.previousEnabled;
  if (options.pinned !== null) return options.pinned;
  return options.reasoningDefault;
}
