// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sanitizeInferenceParams, toFullPreset } from "../utils/chat-settings-storage";
import {
  normalizePresetLoadConfig,
  type PresetLoadConfig,
} from "./preset-load-config";
import {
  BUILTIN_PRESET_NAMES,
  getBuiltinVariantName,
  getPresetOwnedParams,
  getUniquePresetName,
  MAX_TOKENS_MIN,
  type Preset,
  type PresetOwnedParams,
} from "./preset-policy";

export const PRESET_EXPORT_VERSION = 1;

export interface ExportedChatPreset {
  name: string;
  params: PresetOwnedParams;
  loadConfig?: PresetLoadConfig;
}

export interface ChatPresetExportBundle {
  version: typeof PRESET_EXPORT_VERSION;
  presets: ExportedChatPreset[];
}

export type ParseImportedPresetsResult =
  | { ok: true; presets: Preset[] }
  | { ok: false; error: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === "object" && !Array.isArray(value);
}

export function toExportedPreset(preset: Preset): ExportedChatPreset {
  const loadConfig = normalizePresetLoadConfig(preset.loadConfig);
  return {
    name: preset.name.trim() || "Preset",
    params: getPresetOwnedParams(preset.params),
    ...(loadConfig ? { loadConfig } : {}),
  };
}

export function serializePresetForClipboard(preset: Preset): string {
  return JSON.stringify(toExportedPreset(preset), null, 2);
}

export function serializePresetsForExport(presets: readonly Preset[]): string {
  const bundle: ChatPresetExportBundle = {
    version: PRESET_EXPORT_VERSION,
    presets: presets.map(toExportedPreset),
  };
  return JSON.stringify(bundle, null, 2);
}

const MAX_IMPORTED_TOKENS = 1_048_576;

type SanitizedInferenceParams = NonNullable<ReturnType<typeof sanitizeInferenceParams>>;

function clampNumber(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function clampInteger(value: number, min: number, max: number): number {
  return clampNumber(Math.round(value), min, max);
}

function sanitizeImportedPresetParams(rawParams: unknown): SanitizedInferenceParams | undefined {
  const sanitized = sanitizeInferenceParams(rawParams);
  if (!sanitized) {
    return undefined;
  }

  const clamped: SanitizedInferenceParams = {};
  if (sanitized.temperature !== undefined) {
    clamped.temperature = clampNumber(sanitized.temperature, 0, 2);
  }
  if (sanitized.topP !== undefined) {
    clamped.topP = clampNumber(sanitized.topP, 0, 1);
  }
  if (sanitized.topK !== undefined) {
    clamped.topK = clampInteger(sanitized.topK, 0, 100);
  }
  if (sanitized.minP !== undefined) {
    clamped.minP = clampNumber(sanitized.minP, 0, 1);
  }
  if (sanitized.minPMode !== undefined) {
    clamped.minPMode = sanitized.minPMode;
  }
  if (sanitized.repetitionPenalty !== undefined) {
    clamped.repetitionPenalty = clampNumber(sanitized.repetitionPenalty, 1, 2);
  }
  if (sanitized.presencePenalty !== undefined) {
    clamped.presencePenalty = clampNumber(sanitized.presencePenalty, 0, 2);
  }
  if (sanitized.maxTokens !== undefined) {
    clamped.maxTokens = clampInteger(sanitized.maxTokens, MAX_TOKENS_MIN, MAX_IMPORTED_TOKENS);
  }
  if (sanitized.systemPrompt !== undefined) {
    clamped.systemPrompt = sanitized.systemPrompt;
  }
  if (sanitized.systemVariables !== undefined) {
    clamped.systemVariables = sanitized.systemVariables;
  }
  if (sanitized.seed !== undefined) {
    clamped.seed = sanitized.seed;
  }

  return Object.keys(clamped).length > 0 ? clamped : undefined;
}

function parseSingleImportedPreset(raw: unknown): Preset | null {
  if (!isRecord(raw) || typeof raw.name !== "string") {
    return null;
  }
  const name = raw.name.trim();
  if (!name) {
    return null;
  }
  if (raw.params !== undefined && !isRecord(raw.params)) {
    return null;
  }
  const params = sanitizeImportedPresetParams(raw.params);
  const loadConfig = normalizePresetLoadConfig(raw.loadConfig);
  if (params === undefined && loadConfig === undefined) {
    return null;
  }
  return toFullPreset({
    name,
    params: params ?? {},
    ...(loadConfig ? { loadConfig } : {}),
  });
}

export function parseImportedPresets(rawJson: string): ParseImportedPresetsResult {
  const trimmed = rawJson.trim();
  if (!trimmed) {
    return { ok: false, error: "Paste or select a preset JSON payload first." };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed) as unknown;
  } catch {
    return { ok: false, error: "Invalid JSON. Check syntax and try again." };
  }

  let candidates: unknown[];
  if (Array.isArray(parsed)) {
    candidates = parsed;
  } else if (isRecord(parsed) && "presets" in parsed) {
    if (
      parsed.version !== undefined &&
      parsed.version !== PRESET_EXPORT_VERSION
    ) {
      return {
        ok: false,
        error: `Unsupported preset export version: ${String(parsed.version)}.`,
      };
    }
    if (!Array.isArray(parsed.presets)) {
      return {
        ok: false,
        error: "Expected a \"presets\" array in the preset export file.",
      };
    }
    candidates = parsed.presets;
  } else if (isRecord(parsed)) {
    candidates = [parsed];
  } else {
    return {
      ok: false,
      error: "Expected a preset object, array, or export bundle.",
    };
  }

  const presets: Preset[] = [];
  for (const candidate of candidates) {
    const preset = parseSingleImportedPreset(candidate);
    if (preset) {
      presets.push(preset);
    }
  }

  if (presets.length === 0) {
    return {
      ok: false,
      error: "No valid presets found. Each preset needs a name and settings.",
    };
  }
  return { ok: true, presets };
}

export function mergeImportedPresets(
  existingCustomPresets: readonly Preset[],
  imported: readonly Preset[],
): { merged: Preset[]; added: Preset[] } {
  const usedNames = new Set<string>([
    ...BUILTIN_PRESET_NAMES,
    ...existingCustomPresets.map((preset) => preset.name),
  ]);
  const added: Preset[] = imported.map((preset) => {
    const trimmed = preset.name.trim() || "Imported Preset";
    const uniqueName = BUILTIN_PRESET_NAMES.has(trimmed)
      ? getBuiltinVariantName(trimmed, usedNames)
      : getUniquePresetName(trimmed, usedNames);
    return {
      ...preset,
      name: uniqueName,
    };
  });
  return {
    merged: [...existingCustomPresets, ...added],
    added,
  };
}

export function presetExportFilename(presetName?: string): string {
  if (!presetName || !presetName.trim()) {
    return "unsloth-presets.json";
  }
  const slug = presetName
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return `unsloth-preset-${slug || "custom"}.json`;
}
