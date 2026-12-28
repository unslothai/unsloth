// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// ModelConfigPage seeds state once per mount: key it on the live config, or Apply writes stale values.

import type { PerModelConfig } from "./per-model-config";

export function gpuFieldsSignature(config: PerModelConfig): string {
  const gpuSelection =
    config.selectedGpuIds == null
      ? "automatic"
      : [
          // Order is device order, so reorders count.
          config.selectedGpuIds.join(","),
          config.selectedGpuIndexKind === undefined
            ? "physical"
            : (config.selectedGpuIndexKind ?? "deferred"),
        ].join("@");
  return [
    config.gpuMemoryMode ?? "auto",
    config.gpuLayers == null || config.gpuLayers < 0 ? -1 : config.gpuLayers,
    config.nCpuMoe ?? 0,
    gpuSelection,
    (config.tensorSplit ?? []).join(","),
  ].join("|");
}

function hashString(value: string): number {
  let hash = 5381;
  for (let i = 0; i < value.length; i += 1) {
    hash = (Math.imul(hash, 33) ^ value.charCodeAt(i)) >>> 0;
  }
  return hash;
}

export function loadedConfigSignature(
  config: PerModelConfig | null | undefined,
): string {
  if (!config) {
    return "none";
  }
  return [
    config.engine ?? "auto",
    config.enginePrecision ?? "auto",
    config.engineParallelism ?? "tensor",
    config.engineKvCacheDtype ?? "auto",
    config.engineSeed ?? "",
    config.engineGpuMemoryUtilization ?? "",
    config.engineMtp ?? "auto",
    config.engineParallelRequests ?? "",
    config.engineVramReserveMib ?? "",
    config.loadIn4bit === false ? "16" : "4",
    config.customContextLength ?? "",
    config.maxSeqLength ?? "",
    config.kvCacheDtype ?? "",
    config.mlxKvQuant ?? "",
    config.mlxInt8Prefill ? "1" : "0",
    config.mlxAnePrefill ? "1" : "0",
    config.mlxFastVerify ? "1" : "0",
    config.mlxPreserveDtype ? "1" : "0",
    config.mlxPleOffload ?? "",
    config.mlxExpertOffload ?? "",
    config.npuPowerMode ?? "",
    config.npuPrefillChunkLen ?? "",
    config.npuImgPreResize ?? "",
    config.speculativeType ?? "",
    config.specDraftNMax ?? "",
    config.specDraftCacheDtype ?? "",
    config.specDraftModel ?? "",
    config.nParallel ?? "",
    config.reasoningBudget ?? "",
    `${(config.reasoningBudgetMessage ?? "").length}:${hashString(config.reasoningBudgetMessage ?? "")}`,
    config.nBatch ?? "",
    config.nUbatch ?? "",
    config.loadMode ?? "",
    config.ctxCheckpoints ?? "",
    config.cacheRam ?? "",
    config.tensorParallel ? "1" : "0",
    config.disableVision ? "1" : "0",
    config.engramPrecision?.toUpperCase() ?? "",
    config.chatTemplateOverride == null
      ? ""
      : `${config.chatTemplateOverride.length}:${hashString(config.chatTemplateOverride)}`,
    config.llamaExtraArgs == null
      ? ""
      : `${config.llamaExtraArgs.length}:${hashString(config.llamaExtraArgs.join("\u0000"))}`,
    gpuFieldsSignature(config),
  ].join("|");
}

export function modelConfigInstanceKey(
  modelId: string,
  ggufVariant: string | null | undefined,
  loadedConfig: PerModelConfig | null | undefined,
): string {
  return `${modelId}::${ggufVariant ?? ""}::${loadedConfigSignature(loadedConfig)}`;
}
