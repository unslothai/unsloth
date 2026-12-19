// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PersistedChatSettings } from "../api/chat-settings-api";
import type { SavedSampling } from "../lib/sampling-memory";
import type { PersistedInferenceParams } from "../types/runtime";
import { isExternalModelId } from "../external-providers";
import { normalizeModelIdentity } from "../../hub/lib/model-identity";
import {
  isOllamaManifestRef,
  isPresenceBumpQwen,
  resolveQwenThinkingParams,
} from "./qwen-sampling-table";

function isOpaqueModelRef(modelId: string): boolean {
  return isExternalModelId(modelId) || isOllamaManifestRef(modelId);
}

const LEGACY_QWEN_DEFAULTS = {
  temperature: 0.6,
  topP: 0.95,
  topK: 20,
  minP: 0.01,
  repetitionPenalty: 1.0,
  presencePenalty: 0.0,
} as const;

const LEGACY_THINKING_QWEN_DEFAULTS = {
  ...LEGACY_QWEN_DEFAULTS,
  minP: 0.0,
  presencePenalty: 1.5,
} as const;

const LEGACY_GLOBAL_QWEN_DEFAULTS = {
  temperature: 0.6,
  topP: 0.95,
  minP: 0.01,
  presencePenalty: 0.0,
} as const;

const LEGACY_GLOBAL_THINKING_QWEN_DEFAULTS = {
  ...LEGACY_GLOBAL_QWEN_DEFAULTS,
  minP: 0.0,
  presencePenalty: 1.5,
} as const;

const LEGACY_OPTIONAL_GLOBAL_QWEN_DEFAULTS = {
  topK: 20,
  repetitionPenalty: 1.0,
} as const;

function currentQwenDefaults(
  modelId: string,
  thinkingOn: boolean,
): PersistedInferenceParams | null {
  if (!isPresenceBumpQwen(modelId)) return null;
  const resolved = resolveQwenThinkingParams(modelId, thinkingOn);
  if (!resolved || resolved.presencePenalty === undefined) return null;
  return {
    temperature: resolved.temperature,
    topP: resolved.topP,
    topK: resolved.topK,
    minP: resolved.minP,
    presencePenalty: resolved.presencePenalty,
  };
}

export { isPresenceBumpQwen };

function matchesSnapshot(
  params: PersistedInferenceParams,
  snapshot: PersistedInferenceParams,
): boolean {
  return Object.entries(snapshot).every(
    ([key, value]) => params[key as keyof PersistedInferenceParams] === value,
  );
}

function isLegacyQwenDefaultSnapshot(
  params: PersistedInferenceParams,
): boolean {
  return (
    matchesSnapshot(params, LEGACY_QWEN_DEFAULTS) ||
    matchesSnapshot(params, LEGACY_THINKING_QWEN_DEFAULTS)
  );
}

function isLegacyGlobalQwenDefaultSnapshot(
  params: PersistedInferenceParams | undefined,
): boolean {
  return (
    params !== undefined &&
    (matchesSnapshot(params, LEGACY_GLOBAL_QWEN_DEFAULTS) ||
      matchesSnapshot(params, LEGACY_GLOBAL_THINKING_QWEN_DEFAULTS)) &&
    Object.entries(LEGACY_OPTIONAL_GLOBAL_QWEN_DEFAULTS).every(
      ([key, value]) => {
        const stored = params[key as keyof PersistedInferenceParams];
        return stored === undefined || stored === value;
      },
    )
  );
}

function changedDefaults(
  legacy: PersistedInferenceParams,
  current: PersistedInferenceParams,
): PersistedInferenceParams {
  const changed: PersistedInferenceParams = {};
  for (const [key, value] of Object.entries(current)) {
    const field = key as keyof PersistedInferenceParams;
    if (legacy[field] !== value) {
      (changed as Record<string, unknown>)[key] = value;
    }
  }
  return changed;
}

function isBuiltInDefault(settings: PersistedChatSettings): boolean {
  return (
    (settings.activePreset === undefined ||
      settings.activePreset === "Default") &&
    (settings.activePresetSource === undefined ||
      settings.activePresetSource === "builtin-default")
  );
}

export type QwenDefaultsMigration = {
  settings: PersistedChatSettings;
  patch: PersistedChatSettings | null;
  migratedModelIds: string[];
};

function migrateStoredModelDefaults(
  stored: Record<string, PersistedInferenceParams> | undefined,
  activeCheckpoint: string,
  currentDefaults: PersistedInferenceParams,
): {
  migratedModelIds: string[];
  migratedByModel: Record<string, PersistedInferenceParams>;
  patchByModel: Record<string, PersistedInferenceParams>;
} {
  const migratedModelIds: string[] = [];
  const migratedByModel: Record<string, PersistedInferenceParams> = {};
  const patchByModel: Record<string, PersistedInferenceParams> = {};
  const storedEntries = Object.entries(stored ?? {});
  // normalizeModelIdentity, not toLowerCase: POSIX paths are case-sensitive.
  const activeIdentity = normalizeModelIdentity(activeCheckpoint);
  const activeIsOpaque = isOpaqueModelRef(activeCheckpoint);
  // Only a sole alias: with two spellings one may hold the user's own sampling.
  const aliases = activeIsOpaque
    ? []
    : storedEntries.filter(
        ([modelId]) =>
          !isOpaqueModelRef(modelId) &&
          normalizeModelIdentity(modelId) === activeIdentity,
      );
  const activeStoredId =
    storedEntries.find(([modelId]) => modelId === activeCheckpoint)?.[0] ??
    (aliases.length === 1 ? aliases[0][0] : undefined);
  for (const [modelId, entry] of storedEntries) {
    const isActiveCheckpoint = modelId === activeStoredId;
    const changed = changedDefaults(entry, currentDefaults);
    if (
      isActiveCheckpoint &&
      isPresenceBumpQwen(modelId) &&
      isLegacyQwenDefaultSnapshot(entry) &&
      Object.keys(changed).length > 0
    ) {
      const normalizedModelId = activeCheckpoint;
      const migratedEntry = { ...entry, ...currentDefaults };
      migratedModelIds.push(normalizedModelId);
      migratedByModel[normalizedModelId] = migratedEntry;
      patchByModel[normalizedModelId] =
        modelId === normalizedModelId
          ? changed
          : migratedEntry;
      if (modelId !== normalizedModelId) {
        // The server merge only sets keys, so the old spelling survives unless overwritten.
        migratedByModel[modelId] = migratedEntry;
        patchByModel[modelId] = changed;
      }
    } else {
      migratedByModel[modelId] = entry;
    }
  }
  return { migratedModelIds, migratedByModel, patchByModel };
}

export function migrateLegacyQwenDefaults(
  settings: PersistedChatSettings,
  activeCheckpoint: string,
  thinkingOn: boolean,
  globalBelongsToActiveCheckpoint = false,
  migrateOwnedGlobalAlongsideModelMemory = false,
  /** Saved by the user for this model, so these fields keep their values. */
  savedSampling: SavedSampling | null = null,
): QwenDefaultsMigration {
  const storedRaw = settings.inferenceParamsByModel;
  const stored =
    storedRaw !== undefined && Object.keys(storedRaw).length > 0
      ? storedRaw
      : undefined;
  if (!isBuiltInDefault(settings)) {
    return { settings, patch: null, migratedModelIds: [] };
  }

  const modelDefaults = currentQwenDefaults(activeCheckpoint, thinkingOn);
  if (modelDefaults === null) {
    return { settings, patch: null, migratedModelIds: [] };
  }
  const currentDefaults: PersistedInferenceParams = Object.fromEntries(
    Object.entries(modelDefaults).filter(
      ([key]) => savedSampling?.[key as keyof SavedSampling] === undefined,
    ),
  );
  const currentGlobalDefaults = { ...currentDefaults };
  delete currentGlobalDefaults.topK;

  const { migratedModelIds, migratedByModel, patchByModel } =
    migrateStoredModelDefaults(stored, activeCheckpoint, currentDefaults);

  const migrateGlobal =
    (stored === undefined || migrateOwnedGlobalAlongsideModelMemory) &&
    globalBelongsToActiveCheckpoint &&
    isPresenceBumpQwen(activeCheckpoint) &&
    isLegacyGlobalQwenDefaultSnapshot(settings.inferenceParams);
  const globalChanges = migrateGlobal
    ? changedDefaults(settings.inferenceParams ?? {}, currentGlobalDefaults)
    : null;
  // An already-current global yields {}, which is truthy and would send an empty patch.
  const globalPatch =
    globalChanges && Object.keys(globalChanges).length > 0
      ? globalChanges
      : null;

  if (migratedModelIds.length === 0 && !globalPatch) {
    return { settings, patch: null, migratedModelIds };
  }

  return {
    settings: {
      ...settings,
      ...(stored ? { inferenceParamsByModel: migratedByModel } : {}),
      ...(migrateGlobal
        ? {
            inferenceParams: {
              ...settings.inferenceParams,
              ...currentGlobalDefaults,
            },
          }
        : {}),
    },
    patch: {
      ...(migratedModelIds.length > 0
        ? { inferenceParamsByModel: patchByModel }
        : {}),
      ...(globalPatch ? { inferenceParams: globalPatch } : {}),
    },
    migratedModelIds,
  };
}
