// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  InferenceParams,
  PersistedInferenceParams,
} from "../types/runtime";

import { normalizeSavedMinP } from "./min-p-policy.ts";

export type PersistedInferenceParamKey = keyof PersistedInferenceParams;

/** Max sentinel that old builds clamp; a stored window size goes stale (#10671). */
export const REMEMBERED_MAX_TOKENS_MAX = 2 ** 31 - 1;

export function recordMaxTokensAsMax<T extends PersistedInferenceParams>(
  entry: T,
  contextWindow: number | null,
  kept?: number,
): T {
  if (
    contextWindow === null ||
    entry.maxTokens === undefined ||
    entry.maxTokens < contextWindow
  ) {
    return entry;
  }
  const maxTokens =
    kept !== undefined &&
    kept !== REMEMBERED_MAX_TOKENS_MAX &&
    kept >= contextWindow
      ? kept
      : REMEMBERED_MAX_TOKENS_MAX;
  return { ...entry, maxTokens };
}

export const PERSISTED_INFERENCE_PARAM_KEYS = [
  "temperature",
  "topP",
  "topK",
  "minP",
  "minPMode",
  "repetitionPenalty",
  "presencePenalty",
  "maxSeqLength",
  "maxTokens",
  "systemPrompt",
  "systemVariables",
  "trustRemoteCode",
  "fastMode",
  "seed",
] as const satisfies readonly PersistedInferenceParamKey[];

export const REMEMBERED_INFERENCE_PARAM_KEYS =
  PERSISTED_INFERENCE_PARAM_KEYS.filter(
    (key): key is PersistedInferenceParamKey => key !== "maxSeqLength",
  );

export function setInferenceParam(
  params: InferenceParams,
  key: PersistedInferenceParamKey,
  value: PersistedInferenceParams[PersistedInferenceParamKey],
): void {
  (params as Record<PersistedInferenceParamKey, unknown>)[key] = value;
}

export function pickRememberedParams(
  params: InferenceParams,
): PersistedInferenceParams {
  const picked: PersistedInferenceParams = {};
  for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
    const value = params[key];
    if (value !== undefined) {
      setInferenceParam(picked as InferenceParams, key, value);
    }
  }
  return picked;
}

function movedRememberedParam(changed: PersistedInferenceParams): boolean {
  return REMEMBERED_INFERENCE_PARAM_KEYS.some(
    (key) => changed[key] !== undefined,
  );
}

/** Only moved keys, or other tabs get clobbered. */
export function pickRememberedChanges(
  changed: PersistedInferenceParams,
): PersistedInferenceParams {
  const picked: PersistedInferenceParams = {};
  for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
    const value = changed[key];
    if (value !== undefined) {
      setInferenceParam(picked as InferenceParams, key, value);
    }
  }
  return picked;
}

export function getRememberedParamsPatch(
  enabled: boolean,
  paramsByModel: Record<string, PersistedInferenceParams>,
  modelId: string | undefined,
  changedParams: PersistedInferenceParams,
  snapshot: PersistedInferenceParams,
): Record<string, PersistedInferenceParams> | null {
  if (!(enabled && modelId && movedRememberedParam(changedParams))) {
    return null;
  }
  return { ...paramsByModel, [modelId]: snapshot };
}

export function getReplayedParams(
  enabled: boolean,
  paramsByModel: Record<string, PersistedInferenceParams>,
  current: InferenceParams,
  modelId: string,
  checkpointChanged: boolean,
  maxTokensCap?: number,
): InferenceParams {
  const capped = (params: InferenceParams): InferenceParams =>
    maxTokensCap !== undefined && params.maxTokens > maxTokensCap
      ? { ...params, maxTokens: maxTokensCap }
      : params;
  if (!(enabled && checkpointChanged)) {
    return capped(current);
  }
  const saved = paramsByModel[modelId];
  const remembered = saved ? normalizeSavedMinP(saved) : undefined;
  if (!remembered) {
    return capped(current);
  }
  // Not a spread, or maxSeqLength leaks into params.
  const replayed = { ...current };
  for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
    const value = remembered[key];
    if (value !== undefined) {
      setInferenceParam(replayed, key, value);
    }
  }
  if (replayed.maxTokens === REMEMBERED_MAX_TOKENS_MAX) {
    replayed.maxTokens = maxTokensCap ?? current.maxTokens;
  }
  if (maxTokensCap !== undefined && replayed.maxTokens > maxTokensCap) {
    replayed.maxTokens = maxTokensCap;
  }
  return replayed;
}
