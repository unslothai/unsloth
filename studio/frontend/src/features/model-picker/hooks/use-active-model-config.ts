// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isExternalModelId, useChatRuntimeStore } from "@/features/chat";
import { usePlatformStore } from "@/config/env";
import { isGgufEngine, isManagedEngineId } from "@/lib/managed-engine";
import { isNpuModelId } from "@/features/npu";
import { looksLikeLocalPath } from "@/lib/local-path";
import { useMemo } from "react";
import {
  type PerModelConfig,
  isServedByLlamaCpp,
  residentIsServedByMlx,
} from "../model-config/per-model-config";

export interface ActiveModelConfigState {
  checkpoint: string | null;
  isGguf: boolean;
  /** True for a GGUF on any engine; `isGguf` is llama.cpp only. */
  isGgufModel: boolean;
  config: PerModelConfig | null;
}

export function useActiveModelConfig(): ActiveModelConfigState {
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint) || null;
  const maxSeqLength = useChatRuntimeStore((s) => s.params.maxSeqLength);
  const engine = useChatRuntimeStore((s) => s.params.engine ?? "auto");
  const engineParallelism = useChatRuntimeStore((s) => s.params.engineParallelism ?? "tensor");
  const enginePrecision = useChatRuntimeStore((s) => s.params.enginePrecision ?? "auto");
  const engineKvCacheDtype = useChatRuntimeStore(
    (s) => s.params.engineKvCacheDtype ?? "auto",
  );
  const engineSeed = useChatRuntimeStore((s) => s.params.engineSeed ?? null);
  const engineGpuMemoryUtilization = useChatRuntimeStore(
    (s) => s.params.engineGpuMemoryUtilization ?? null,
  );
  const engineMtp = useChatRuntimeStore((s) => s.params.engineMtp ?? "auto");
  const engineParallelRequests = useChatRuntimeStore(
    (s) => s.params.engineParallelRequests ?? null,
  );
  const loadIn4bit = useChatRuntimeStore((s) => s.params.loadIn4bit !== false);
  const activeGgufVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const activeLoadId = useChatRuntimeStore((s) => s.activeLoadId);
  const residentCheckpoint = useChatRuntimeStore((s) => s.residentCheckpoint);
  const loadedIsGguf = useChatRuntimeStore((s) => s.loadedIsGguf);
  const loadedIsMlx = useChatRuntimeStore((s) => s.loadedIsMlx);
  const loadedEngine = useChatRuntimeStore((s) => s.loadedEngine);
  const activeNativePathToken = useChatRuntimeStore(
    (s) => s.activeNativePathToken,
  );
  const customContextLength = useChatRuntimeStore((s) => s.customContextLength);
  const kvCacheDtype = useChatRuntimeStore((s) => s.kvCacheDtype);
  const mlxKvQuant = useChatRuntimeStore((s) => s.mlxKvQuant);
  const mlxInt8Prefill = useChatRuntimeStore((s) => s.mlxInt8Prefill);
  const mlxAnePrefill = useChatRuntimeStore((s) => s.mlxAnePrefill);
  const mlxFastVerify = useChatRuntimeStore((s) => s.mlxFastVerify);
  const mlxPreserveDtype = useChatRuntimeStore((s) => s.mlxPreserveDtype);
  const mlxPleOffload = useChatRuntimeStore((s) => s.mlxPleOffload);
  const mlxExpertOffload = useChatRuntimeStore((s) => s.mlxExpertOffload);
  const npuPowerMode = useChatRuntimeStore((s) => s.npuPowerMode);
  const npuPrefillChunkLen = useChatRuntimeStore((s) => s.npuPrefillChunkLen);
  const npuImgPreResize = useChatRuntimeStore((s) => s.npuImgPreResize);
  const speculativeType = useChatRuntimeStore((s) => s.speculativeType);
  const specDraftNMax = useChatRuntimeStore((s) => s.specDraftNMax);
  const nParallel = useChatRuntimeStore((s) => s.nParallel);
  // preserve inherited launch intent until the corresponding control changes.
  const reasoningBudget = useChatRuntimeStore((s) =>
    s.reasoningBudget === s.loadedReasoningBudget
      ? (s.loadedReasoningBudgetRequested ?? s.reasoningBudget)
      : s.reasoningBudget,
  );
  const reasoningBudgetMessage = useChatRuntimeStore(
    (s) =>
      s.reasoningBudgetMessage === s.loadedReasoningBudgetMessage
        ? (s.loadedReasoningBudgetMessageRequested ?? s.reasoningBudgetMessage)
        : s.reasoningBudgetMessage,
  );
  const nBatch = useChatRuntimeStore((s) => s.nBatch);
  const nUbatch = useChatRuntimeStore((s) => s.nUbatch);
  const specDraftCacheDtype = useChatRuntimeStore(
    (s) => s.specDraftCacheDtype,
  );
  const loadMode = useChatRuntimeStore((s) => s.loadMode);
  const ctxCheckpoints = useChatRuntimeStore((s) => s.ctxCheckpoints);
  const cacheRam = useChatRuntimeStore((s) => s.cacheRam);
  const tensorParallel = useChatRuntimeStore((s) => s.tensorParallel);
  const disableVision = useChatRuntimeStore((s) => s.disableVision);
  const engramPrecision = useChatRuntimeStore((s) => s.engramPrecision);
  const chatTemplateOverride = useChatRuntimeStore(
    (s) => s.chatTemplateOverride,
  );
  const loadedLlamaRuntimeId = useChatRuntimeStore((s) => s.loadedLlamaRuntimeId);
  const loadedLlamaExtraArgs = useChatRuntimeStore(
    (s) => s.loadedLlamaExtraArgs,
  );
  const gpuMemoryMode = useChatRuntimeStore((s) => s.gpuMemoryMode);
  const gpuLayers = useChatRuntimeStore((s) => s.gpuLayers);
  const nCpuMoe = useChatRuntimeStore((s) => s.nCpuMoe);
  const selectedGpuIds = useChatRuntimeStore((s) => s.selectedGpuIds);
  const selectedGpuIndexKind = useChatRuntimeStore(
    (s) => s.selectedGpuIndexKind,
  );
  const splitRatio = useChatRuntimeStore((s) => s.splitRatio);

  const isGguf = isServedByLlamaCpp({
    loadedIsGguf,
    activeGgufVariant,
    activeNativePathToken,
    checkpoint,
  });
  const isGgufModel =
    isGguf || (!isExternalModelId(checkpoint) && isGgufEngine(loadedEngine));
  const deviceType = usePlatformStore((s) => s.deviceType);
  const chatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const mlxInference = usePlatformStore((s) => s.mlxInference);
  const isMlx = residentIsServedByMlx(
    isGguf,
    deviceType,
    chatOnlyReason,
    loadedIsMlx,
    mlxInference,
  );

  // Null off MLX, or the model compares unequal to its own defaults.
  const effectiveMlxKvQuant = isMlx ? (mlxKvQuant ?? null) : null;
  const effectiveMlxInt8Prefill = isMlx && mlxInt8Prefill;
  const effectiveMlxAnePrefill = isMlx && mlxAnePrefill;
  const effectiveMlxFastVerify = isMlx && mlxFastVerify;
  const effectiveMlxPleOffload = isMlx ? (mlxPleOffload ?? null) : null;
  const effectiveMlxExpertOffload = isMlx ? (mlxExpertOffload ?? null) : null;

  const config = useMemo<PerModelConfig | null>(() => {
    if (!checkpoint || isExternalModelId(checkpoint)) {
      return null;
    }
    const base: PerModelConfig = {
      engine,
      enginePrecision,
      engineParallelism,
      engineMtp,
      engineParallelRequests,
      customContextLength: customContextLength ?? null,
      // Self-sizing backends carry no pin: this is the resolved length, not the user's choice.
      maxSeqLength: isGgufModel || isMlx || isNpuModelId(checkpoint) ? null : maxSeqLength,
      kvCacheDtype: kvCacheDtype ?? null,
      mlxKvQuant: effectiveMlxKvQuant,
      mlxInt8Prefill: effectiveMlxInt8Prefill,
      mlxAnePrefill: effectiveMlxAnePrefill,
      mlxFastVerify: effectiveMlxFastVerify,
      mlxPreserveDtype: isMlx && mlxPreserveDtype === true,
      mlxPleOffload: effectiveMlxPleOffload,
      mlxExpertOffload: effectiveMlxExpertOffload,
      // The store keeps the last NPU load's values after a GPU model loads.
      npuPowerMode: isNpuModelId(checkpoint) ? npuPowerMode : null,
      npuPrefillChunkLen: isNpuModelId(checkpoint) ? npuPrefillChunkLen : null,
      npuImgPreResize: isNpuModelId(checkpoint) ? npuImgPreResize : null,
      // FastFlowLM has no speculative decoding; "auto" here reads as an edit right after an NPU load.
      speculativeType: isNpuModelId(checkpoint) ? null : (speculativeType ?? "auto"),
      specDraftNMax: specDraftNMax ?? null,
      nParallel: nParallel ?? null,
      reasoningBudget: isGguf || isMlx ? reasoningBudget : -1,
      reasoningBudgetMessage: isGguf || isMlx ? reasoningBudgetMessage : "",
      nBatch: nBatch ?? null,
      nUbatch: nUbatch ?? null,
      specDraftCacheDtype: specDraftCacheDtype ?? null,
      loadMode: loadMode ?? null,
      ctxCheckpoints: ctxCheckpoints ?? null,
      cacheRam: cacheRam ?? null,
      tensorParallel: tensorParallel ?? false,
      disableVision: disableVision ?? false,
      engramPrecision: isGguf ? (engramPrecision ?? null) : null,
      chatTemplateOverride: chatTemplateOverride ?? null,
      ...(!isGguf && (!isMlx || looksLikeLocalPath(activeLoadId || checkpoint))
        ? { loadIn4bit }
        : {}),
    };
    if (!isGguf) {
      return isManagedEngineId(engine)
        ? {
            ...base,
            engineKvCacheDtype,
            engineSeed,
            engineGpuMemoryUtilization,
            selectedGpuIds,
            selectedGpuIndexKind,
          }
        : base;
    }
    return {
      ...base,
      gpuMemoryMode,
      gpuLayers,
      nCpuMoe,
      selectedGpuIds,
      selectedGpuIndexKind,
      tensorSplit: splitRatio,
      ...(loadedLlamaRuntimeId && loadedLlamaRuntimeId !== "default" && residentCheckpoint && (residentCheckpoint === checkpoint || residentCheckpoint === activeLoadId) ? { llamaRuntimeId: loadedLlamaRuntimeId } : {}),
      // Undefined until the runtime reports a list, so the editor can hydrate the stored row.
      ...(loadedLlamaExtraArgs != null
        ? { llamaExtraArgs: [...loadedLlamaExtraArgs] }
        : {}),
    };
  }, [
    checkpoint,
    activeLoadId,
    residentCheckpoint,
    isGguf,
    isGgufModel,
    isMlx,
    maxSeqLength,
    engine,
    enginePrecision,
    engineParallelism,
    engineKvCacheDtype,
    engineSeed,
    engineGpuMemoryUtilization,
    engineMtp,
    engineParallelRequests,
    loadIn4bit,
    customContextLength,
    kvCacheDtype,
    effectiveMlxKvQuant,
    effectiveMlxInt8Prefill,
    effectiveMlxAnePrefill,
    effectiveMlxFastVerify,
    mlxPreserveDtype,
    effectiveMlxPleOffload,
    effectiveMlxExpertOffload,
    npuPowerMode,
    npuPrefillChunkLen,
    npuImgPreResize,
    speculativeType,
    specDraftNMax,
    nParallel,
    reasoningBudget,
    reasoningBudgetMessage,
    nBatch,
    nUbatch,
    specDraftCacheDtype,
    loadMode,
    ctxCheckpoints,
    cacheRam,
    tensorParallel,
    disableVision,
    engramPrecision,
    chatTemplateOverride,
    loadedLlamaExtraArgs,
    loadedLlamaRuntimeId,
    gpuMemoryMode,
    gpuLayers,
    nCpuMoe,
    selectedGpuIds,
    selectedGpuIndexKind,
    splitRatio,
  ]);

  return { checkpoint, isGguf, isGgufModel, config };
}
