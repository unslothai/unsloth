// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useChatRuntimeStore } from "../../chat/index.ts";
import type { MemoryEstimateRequest } from "../api/memory-estimate.ts";

type ResidentState = Pick<
  ReturnType<typeof useChatRuntimeStore.getState>,
  | "modelLoading"
  | "loadedEngramPrecision"
  | "loadedEffectiveKvCacheDtype"
  | "loadedKvCacheDtype"
  | "loadedNParallel"
  | "loadedNBatch"
  | "loadedNUbatch"
  | "loadedCtxCheckpoints"
  | "loadedSpeculativeType"
  | "loadedSpecDraftNMax"
  | "loadedSpecDraftCacheDtype"
  | "loadedTensorParallel"
  | "loadedDisableVision"
  | "loadedGpuMemoryMode"
  | "loadedGpuLayers"
  | "loadedNCpuMoe"
  | "loadedGpuIds"
  | "loadedSplitRatio"
  | "loadedLlamaExtraArgs"
  | "loadedLoadMode"
  | "loadedCpuFallback"
  | "specFallbackReason"
  | "mmprojFallbackReason"
>;

export function selectResidentEstimateSettings(state: ResidentState) {
  if (
    state.modelLoading ||
    state.loadedGpuMemoryMode == null ||
    state.loadedSpeculativeType == null ||
    state.loadedTensorParallel == null ||
    state.loadedDisableVision == null ||
    (state.loadedGpuMemoryMode === "manual" &&
      (state.loadedGpuLayers == null || state.loadedNCpuMoe == null)) ||
    state.loadedCpuFallback ||
    state.specFallbackReason ||
    state.mmprojFallbackReason
  ) {
    return null;
  }
  return {
    engramPrecision: state.loadedEngramPrecision,
    cacheTypeKv: state.loadedEffectiveKvCacheDtype ?? state.loadedKvCacheDtype,
    nParallel: state.loadedNParallel,
    nBatch: state.loadedNBatch,
    nUbatch: state.loadedNUbatch,
    ctxCheckpoints: state.loadedCtxCheckpoints,
    speculativeType: state.loadedSpeculativeType,
    specDraftNMax: state.loadedSpecDraftNMax,
    specDraftCacheType: state.loadedSpecDraftCacheDtype,
    tensorParallel: state.loadedTensorParallel,
    disableVision: state.loadedDisableVision,
    gpuMemoryMode: state.loadedGpuMemoryMode,
    gpuLayers:
      state.loadedGpuLayers != null && state.loadedGpuLayers >= 0
        ? state.loadedGpuLayers
        : null,
    nCpuMoe: state.loadedNCpuMoe,
    selectedGpuIds: state.loadedGpuIds,
    tensorSplit: state.loadedSplitRatio,
    llamaExtraArgs: state.loadedLlamaExtraArgs,
    loadMode: state.loadedLoadMode,
  };
}

/** Copy only source identity from the pending request. `mlx`: the resident is an MLX load,
 *  which reads its window from maxSeqLength and its cache width from mlxKvQuant, not nCtx, and
 *  is priced at the offload it applied rather than what Auto would pick now. */
export function resolveResidentEstimateRequest(
  source: MemoryEstimateRequest | null,
  settings: ReturnType<typeof selectResidentEstimateSettings>,
  context: number | null,
  mlx?: {
    loadIn4bit?: boolean;
    kvQuant: string | null;
    pleOffload?: number | null;
    expertOffload?: number | null;
  },
): MemoryEstimateRequest | null {
  if (
    !source ||
    (!settings && !mlx) ||
    context == null ||
    !Number.isFinite(context) ||
    context <= 0
  )
    return null;
  return {
    modelPath: source.modelPath,
    ggufVariant: source.ggufVariant,
    hfToken: source.hfToken,
    nativePathToken: source.nativePathToken,
    ...(settings ?? {}),
    nCtx: Math.floor(context),
    ...(mlx
      ? {
          maxSeqLength: Math.floor(context),
          ...(mlx.loadIn4bit === undefined ? {} : { loadIn4bit: mlx.loadIn4bit }),
          mlxKvQuant: mlx.kvQuant,
          mlxPleOffload: mlx.pleOffload ?? "off",
          mlxExpertOffload: mlx.expertOffload ?? "off",
        }
      : {}),
  };
}
