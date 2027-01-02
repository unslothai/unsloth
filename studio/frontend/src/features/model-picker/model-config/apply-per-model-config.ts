// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  GPU_LAYERS_AUTO,
  normalizeSpeculativeType,
  readPersistedSpeculativeType,
  reconcilePersistedGpuSelection,
  useChatRuntimeStore,
} from "@/features/chat/stores/chat-runtime-store";
import { reconcileTensorSplit } from "@/hooks/gpu-tensor-split";
import { defaultInferenceParams } from "@/features/chat/presets/preset-policy";
// Separate module so signature-only hosts skip the chat runtime store.
import { gpuFieldsSignature } from "./config-signature";
import {
  DEFAULT_PER_MODEL_CONFIG,
  type PerModelConfig,
  normalizeEngramPrecision,
  normalizeMaxSeqLength,
  sameEngramPrecision,
} from "./per-model-config";

export { gpuFieldsSignature };

function cleanTemplate(value: string | null | undefined): string | null {
  return value?.trim() ? value : null;
}

export function applyPerModelConfigToRuntime(
  config: PerModelConfig,
  options: { isDiffusion?: boolean } = {},
): void {
  // Without the default, an unsaved model inherits the previous model's value.
  const maxSeqLength =
    normalizeMaxSeqLength(config.maxSeqLength) ??
    defaultInferenceParams.maxSeqLength;
  const store = useChatRuntimeStore.getState();
  const engine = config.engine ?? "auto";
  const engineParallelism = config.engineParallelism ?? "tensor";
  const enginePrecision = config.enginePrecision ?? "auto";
  const engineKvCacheDtype = config.engineKvCacheDtype ?? "auto";
  const engineSeed = config.engineSeed ?? null;
  const engineGpuMemoryUtilization = config.engineGpuMemoryUtilization ?? null;
  const engineMtp = config.engineMtp ?? "auto";
  const engineParallelRequests = config.engineParallelRequests ?? null;
  const loadIn4bit = config.loadIn4bit !== false;
  if (
    maxSeqLength !== store.params.maxSeqLength ||
    engine !== (store.params.engine ?? "auto") ||
    enginePrecision !== (store.params.enginePrecision ?? "auto") ||
    engineParallelism !== (store.params.engineParallelism ?? "tensor") ||
    engineKvCacheDtype !== (store.params.engineKvCacheDtype ?? "auto") ||
    engineSeed !== (store.params.engineSeed ?? null) ||
    engineGpuMemoryUtilization !==
      (store.params.engineGpuMemoryUtilization ?? null) ||
    engineMtp !== (store.params.engineMtp ?? "auto") ||
    engineParallelRequests !== (store.params.engineParallelRequests ?? null) ||
    loadIn4bit !== (store.params.loadIn4bit !== false)
  ) {
    store.setParams({
      ...store.params,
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
    });
  }
  const gpuSelection =
    config.selectedGpuIds !== undefined
      ? reconcilePersistedGpuSelection(
          config.selectedGpuIds,
          config.selectedGpuIndexKind,
          options.isDiffusion,
        )
      : { ids: null, indexKind: null };
  useChatRuntimeStore.setState({
    customContextLength: config.customContextLength ?? null,
    mlxKvQuant: config.mlxKvQuant ?? null,
    mlxInt8Prefill: config.mlxInt8Prefill ?? false,
    mlxAnePrefill: config.mlxAnePrefill ?? false,
    mlxFastVerify: config.mlxFastVerify ?? false,
    mlxPreserveDtype: config.mlxPreserveDtype ?? false,
    mlxPleOffload: config.mlxPleOffload ?? null,
    mlxExpertOffload: config.mlxExpertOffload ?? null,
    kvCacheDtype: config.kvCacheDtype ?? null,
    speculativeType:
      normalizeSpeculativeType(config.speculativeType) ??
      readPersistedSpeculativeType(),
    specDraftNMax: config.specDraftNMax ?? null,
    specDraftCacheDtype: config.specDraftCacheDtype ?? null,
    specDraftModel: config.specDraftModel ?? null,
    nParallel: config.nParallel ?? null,
    reasoningBudget: options.isDiffusion ? -1 : config.reasoningBudget,
    reasoningBudgetMessage: options.isDiffusion
      ? ""
      : config.reasoningBudgetMessage,
    // The diffusion runner ignores the llama-server batch flags.
    nBatch: options.isDiffusion ? null : (config.nBatch ?? null),
    nUbatch: options.isDiffusion ? null : (config.nUbatch ?? null),
    loadMode: options.isDiffusion ? null : (config.loadMode ?? null),
    ctxCheckpoints: options.isDiffusion ? null : (config.ctxCheckpoints ?? null),
    cacheRam: options.isDiffusion ? null : (config.cacheRam ?? null),
    tensorParallel: options.isDiffusion
      ? false
      : (config.tensorParallel ?? false),
    disableVision: options.isDiffusion
      ? false
      : (config.disableVision ?? false),
    engramPrecision: options.isDiffusion
      ? null
      : normalizeEngramPrecision(config.engramPrecision),
    chatTemplateOverride: cleanTemplate(config.chatTemplateOverride),
    gpuMemoryMode: options.isDiffusion ? "auto" : (config.gpuMemoryMode ?? "auto"),
    gpuLayers: config.gpuLayers ?? GPU_LAYERS_AUTO,
    nCpuMoe: config.nCpuMoe ?? 0,
    splitRatio: options.isDiffusion
      ? null
      : reconcileTensorSplit(config.tensorSplit, config.selectedGpuIds, gpuSelection.ids),
    selectedGpuIds: gpuSelection.ids,
    selectedGpuIndexKind: gpuSelection.indexKind,
  });
}

export function applyModelLoadConfigToRuntime(
  config: PerModelConfig | null | undefined,
  options: { isDiffusion?: boolean } = {},
): boolean {
  const hasConfig = config != null;
  applyPerModelConfigToRuntime(config ?? DEFAULT_PER_MODEL_CONFIG, options);
  return hasConfig;
}

type ChatRuntime = ReturnType<typeof useChatRuntimeStore.getState>;

/** A picked preset set load settings that the running model does not have yet. */
export function loadSettingsAwaitReload(s: ChatRuntime): boolean {
  const pairs: [unknown, unknown][] = [
    [s.customContextLength, s.loadedCustomContextLength],
    [s.kvCacheDtype, s.loadedKvCacheDtype],
    [normalizeSpeculativeType(s.speculativeType), normalizeSpeculativeType(s.loadedSpeculativeType)],
    [s.specDraftNMax, s.loadedSpecDraftNMax],
    [s.specDraftCacheDtype, s.loadedSpecDraftCacheDtype],
    // The server reports its default count for a blank control.
    [s.nParallel ?? s.loadedNParallel, s.loadedNParallel],
    [s.nBatch, s.loadedNBatch],
    [s.nUbatch, s.loadedNUbatch],
    [s.loadMode, s.loadedLoadMode],
    [s.ctxCheckpoints, s.loadedCtxCheckpoints],
    [s.cacheRam, s.loadedCacheRam],
    [s.tensorParallel, s.loadedTensorParallel ?? false],
    [s.disableVision, s.loadedDisableVision ?? false],
  ];
  return pairs.some(([now, loaded]) => (now ?? null) !== (loaded ?? null));
}

export function currentRuntimePerModelConfig(
  options: { includeMaxSeqLength?: boolean } = {},
): PerModelConfig {
  const s = useChatRuntimeStore.getState();
  return {
    engine: s.params.engine ?? "auto",
    enginePrecision: s.params.enginePrecision ?? "auto",
    engineParallelism: s.params.engineParallelism ?? "tensor",
    engineKvCacheDtype: s.params.engineKvCacheDtype ?? "auto",
    engineSeed: s.params.engineSeed ?? null,
    engineGpuMemoryUtilization: s.params.engineGpuMemoryUtilization ?? null,
    engineMtp: s.params.engineMtp ?? "auto",
    engineParallelRequests: s.params.engineParallelRequests ?? null,
    loadIn4bit: s.params.loadIn4bit !== false,
    customContextLength: s.customContextLength ?? null,
    maxSeqLength: options.includeMaxSeqLength
      ? normalizeMaxSeqLength(s.params.maxSeqLength)
      : null,
    kvCacheDtype: s.kvCacheDtype ?? null,
    mlxKvQuant: s.mlxKvQuant ?? null,
    mlxInt8Prefill: s.mlxInt8Prefill ?? false,
    mlxAnePrefill: s.mlxAnePrefill ?? false,
    mlxFastVerify: s.mlxFastVerify ?? false,
    mlxPreserveDtype: s.mlxPreserveDtype ?? false,
    mlxPleOffload: s.mlxPleOffload ?? null,
    mlxExpertOffload: s.mlxExpertOffload ?? null,
    npuPowerMode: s.npuPowerMode ?? null,
    npuPrefillChunkLen: s.npuPrefillChunkLen ?? null,
    npuImgPreResize: s.npuImgPreResize ?? null,
    speculativeType: normalizeSpeculativeType(s.speculativeType),
    specDraftNMax: s.specDraftNMax ?? null,
    specDraftCacheDtype: s.specDraftCacheDtype ?? null,
    specDraftModel: s.specDraftModel ?? null,
    nParallel: s.nParallel ?? null,
    reasoningBudget:
      s.reasoningBudget === s.loadedReasoningBudget
        ? (s.loadedReasoningBudgetRequested ?? s.reasoningBudget)
        : s.reasoningBudget,
    reasoningBudgetMessage:
      s.reasoningBudgetMessage === s.loadedReasoningBudgetMessage
        ? (s.loadedReasoningBudgetMessageRequested ?? s.reasoningBudgetMessage)
        : s.reasoningBudgetMessage,
    nBatch: s.nBatch ?? null,
    nUbatch: s.nUbatch ?? null,
    loadMode: s.loadMode ?? null,
    ctxCheckpoints: s.ctxCheckpoints ?? null,
    cacheRam: s.cacheRam ?? null,
    tensorParallel: s.tensorParallel ?? false,
    disableVision: s.disableVision ?? false,
    engramPrecision: s.engramPrecision ?? null,
    chatTemplateOverride: cleanTemplate(s.chatTemplateOverride),
    // GPU knobs are snapshotted too so a failed switch rolls them back.
    gpuMemoryMode: s.gpuMemoryMode,
    gpuLayers: s.gpuLayers,
    nCpuMoe: s.nCpuMoe,
    selectedGpuIds: s.selectedGpuIds,
    selectedGpuIndexKind: s.selectedGpuIndexKind,
    tensorSplit: s.splitRatio,
  };
}

/** `followGlobal` is only for the running config; stored configs keep null distinct from explicit values. */
export function perModelConfigsEqual(
  a: PerModelConfig,
  b: PerModelConfig,
  { followGlobal = false }: { followGlobal?: boolean } = {},
): boolean {
  const speculative = followGlobal
    ? resolvedSpeculativeType
    : normalizeSpeculativeType;
  return (
    (a.engine ?? "auto") === (b.engine ?? "auto") &&
    (a.enginePrecision ?? "auto") === (b.enginePrecision ?? "auto") &&
    (a.engineParallelism ?? "tensor") === (b.engineParallelism ?? "tensor") &&
    (a.engineKvCacheDtype ?? "auto") === (b.engineKvCacheDtype ?? "auto") &&
    (a.engineSeed ?? null) === (b.engineSeed ?? null) &&
    (a.engineGpuMemoryUtilization ?? null) ===
      (b.engineGpuMemoryUtilization ?? null) &&
    (a.engineMtp ?? "auto") === (b.engineMtp ?? "auto") &&
    (a.engineParallelRequests ?? null) === (b.engineParallelRequests ?? null) &&
    (a.loadIn4bit !== false) === (b.loadIn4bit !== false) &&
    (a.customContextLength ?? null) === (b.customContextLength ?? null) &&
    normalizeMaxSeqLength(a.maxSeqLength) ===
      normalizeMaxSeqLength(b.maxSeqLength) &&
    (a.kvCacheDtype ?? null) === (b.kvCacheDtype ?? null) &&
    (a.mlxKvQuant ?? null) === (b.mlxKvQuant ?? null) &&
    Boolean(a.mlxInt8Prefill) === Boolean(b.mlxInt8Prefill) &&
    Boolean(a.mlxAnePrefill) === Boolean(b.mlxAnePrefill) &&
    Boolean(a.mlxFastVerify) === Boolean(b.mlxFastVerify) &&
    Boolean(a.mlxPreserveDtype) === Boolean(b.mlxPreserveDtype) &&
    (a.mlxPleOffload ?? null) === (b.mlxPleOffload ?? null) &&
    (a.mlxExpertOffload ?? null) === (b.mlxExpertOffload ?? null) &&
    (a.npuPowerMode ?? null) === (b.npuPowerMode ?? null) &&
    (a.npuPrefillChunkLen ?? null) === (b.npuPrefillChunkLen ?? null) &&
    (a.npuImgPreResize ?? null) === (b.npuImgPreResize ?? null) &&
    speculative(a.speculativeType) === speculative(b.speculativeType) &&
    (a.specDraftNMax ?? null) === (b.specDraftNMax ?? null) &&
    (a.specDraftCacheDtype ?? null) === (b.specDraftCacheDtype ?? null) &&
    (a.specDraftModel ?? null) === (b.specDraftModel ?? null) &&
    (a.nParallel ?? null) === (b.nParallel ?? null) &&
    a.reasoningBudget === b.reasoningBudget &&
    a.reasoningBudgetMessage === b.reasoningBudgetMessage &&
    (a.nBatch ?? null) === (b.nBatch ?? null) &&
    (a.nUbatch ?? null) === (b.nUbatch ?? null) &&
    (a.loadMode ?? null) === (b.loadMode ?? null) &&
    (a.ctxCheckpoints ?? null) === (b.ctxCheckpoints ?? null) &&
    (a.cacheRam ?? null) === (b.cacheRam ?? null) &&
    Boolean(a.tensorParallel) === Boolean(b.tensorParallel) &&
    Boolean(a.disableVision) === Boolean(b.disableVision) &&
    sameEngramPrecision(a.engramPrecision, b.engramPrecision) &&
    cleanTemplate(a.chatTemplateOverride) ===
      cleanTemplate(b.chatTemplateOverride) &&
    extraArgsSignature(a.llamaExtraArgs) === extraArgsSignature(b.llamaExtraArgs) &&
    gpuFieldsEqual(a, b)
  );
}

function resolvedSpeculativeType(value: string | null | undefined): string {
  return normalizeSpeculativeType(value) ?? readPersistedSpeculativeType();
}

/** "Not loaded" and "cleared" compare equal. */
function extraArgsSignature(value: string[] | null | undefined): string {
  return (value ?? []).join("\u0000");
}

function gpuFieldsEqual(a: PerModelConfig, b: PerModelConfig): boolean {
  return gpuFieldsSignature(a) === gpuFieldsSignature(b);
}
