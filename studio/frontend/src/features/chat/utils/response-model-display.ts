// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  customProviderDisplayName,
  parseExternalModelId,
} from "../external-providers";
import type { ModelStamp } from "../model-switch";

export const MODEL_NOT_RECORDED = "Not recorded";

export type ResponseDetailsMetadata = {
  modelId?: string;
  modelLabel?: string;
  responseModelId?: string;
  providerId?: string;
  providerName?: string;
  providerType?: string;
  startedAt?: number;
  finishedAt?: number;
  durationMs?: number;
  sessionId?: string | null;
  cancelId?: string;
  toolCalls?: string[];
  tools?: Record<string, boolean | undefined>;
};

export type ContextUsageMetadata = {
  promptTokens?: number;
  completionTokens?: number;
  totalTokens?: number;
  cachedTokens?: number;
  cacheWriteTokens?: number;
  modelId?: string;
};

export type MessageCustomMetadata = {
  responseDetails?: ResponseDetailsMetadata;
  modelStamp?: ModelStamp;
  contextUsage?: ContextUsageMetadata;
  serverTimings?: Record<string, unknown>;
  reasoningDuration?: number;
};

export type ModelSummaryLike = {
  id: string;
  name?: string;
};

export type ProviderSummaryLike = {
  id: string;
  name?: string;
  providerType?: string | null;
};

export function resolveResponseModelDisplay(
  custom: MessageCustomMetadata | undefined,
  models: readonly ModelSummaryLike[],
  providers: readonly ProviderSummaryLike[],
): {
  responseDetails: ResponseDetailsMetadata | undefined;
  usage: ContextUsageMetadata | undefined;
  serverTimings: Record<string, unknown> | undefined;
  modelLabel: string;
  providerLabel: string | null;
} {
  const responseDetails = custom?.responseDetails;
  const modelStamp = custom?.modelStamp;
  const usage = custom?.contextUsage;
  const serverTimings = custom?.serverTimings;

  const recordedModelId =
    responseDetails?.responseModelId ??
    responseDetails?.modelId ??
    modelStamp?.modelId ??
    usage?.modelId;
  const parsedExternal = parseExternalModelId(recordedModelId);
  const provider = parsedExternal
    ? providers.find((candidate) => candidate.id === parsedExternal.providerId)
    : null;
  const modelSummary = models.find(
    (candidate) => candidate.id === recordedModelId,
  );
  const modelLabel =
    responseDetails?.modelLabel ??
    responseDetails?.responseModelId ??
    modelStamp?.label ??
    parsedExternal?.modelId ??
    modelSummary?.name ??
    recordedModelId ??
    MODEL_NOT_RECORDED;
  const providerType =
    responseDetails?.providerType ?? modelStamp?.providerType;
  const providerLabel =
    responseDetails?.providerName ??
    modelStamp?.providerName ??
    provider?.name ??
    (providerType
      ? customProviderDisplayName(providerType)
      : parsedExternal
        ? customProviderDisplayName(provider?.providerType)
        : recordedModelId
          ? "Local model"
          : null);

  return {
    responseDetails,
    usage,
    serverTimings,
    modelLabel,
    providerLabel,
  };
}

export function shouldShowActionBarResponseModel(options: {
  isLast: boolean;
  modelLabel: string;
  inCharacterReply: boolean;
  showResponseModel: boolean;
}): boolean {
  if (!options.isLast || options.modelLabel === MODEL_NOT_RECORDED) {
    return false;
  }
  // Character replies already show the model in the name line when showResponseModel is on.
  return !(options.inCharacterReply && options.showResponseModel);
}

export function shouldShowFloatingResponseModel(options: {
  isLast: boolean;
  isRunning: boolean;
  speaking: boolean;
  inCharacterReply: boolean;
}): boolean {
  if (options.inCharacterReply) {
    return false;
  }
  const actionBarVisible = !options.isRunning || options.speaking;
  return !(options.isLast && actionBarVisible);
}
