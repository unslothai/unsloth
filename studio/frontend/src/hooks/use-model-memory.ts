// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Deep paths: the @/features/chat barrel imports this file back; the cycle blanks dev pages.
import { estimateKvCache } from "@/features/chat/api/chat-api";
import {
  CHAT_GPU_MEMORY_MODE_KEY,
  CHAT_SPECULATIVE_TYPE_KEY,
} from "@/features/chat/stores/chat-runtime-keys";
import {
  readPersistedGpuMemoryMode,
  readPersistedSpeculativeType,
  useChatRuntimeStore,
} from "@/features/chat/stores/chat-runtime-store";
import {
  normalizeGgufVariantIdentity,
  normalizeModelIdentity,
} from "@/features/hub/lib/model-identity";
import {
  PER_MODEL_CONFIG_STORAGE_KEY,
  PER_MODEL_CONFIG_UPDATED_EVENT,
  type PerModelConfig,
  listPerModelConfigs,
} from "@/features/model-picker/model-config/per-model-config";
import {
  loadVramBudgetSettings,
  subscribeVramBudgetSettings,
} from "@/features/settings/api/vram-budget";
import {
  type ModelMemorySegments,
  computeModelMemory,
  estimateCacheKey,
  estimateIsUnsized,
  extraArgsAddResidentFiles,
  extraArgsOwnPlacement,
  extraArgsShapeKvCache,
  memoryBarWeightsBytes,
} from "@/lib/model-memory";
import { useInferenceGpuInfo } from "./use-gpu-info";
import { useEffect, useMemo, useState, useSyncExternalStore } from "react";

export interface ModelMemorySource {
  repoId: string;
  quant: string;
  sizeBytes?: number | null;
  lookupTableBytes?: number | null;
  loadId?: string | null;
}

interface Estimate {
  kvBytes: number | null;
  weightsBytes: number | null;
  specBytes: number | null;
  nCtx: number;
  projectorBytes: number | null;
  kvCheckpointBytes: number | null;
  specFixedBytes: number | null;
  computeBytes: number | null;
  contextIsPinned: boolean | null;
  inheritedDevicePin: boolean | null;
  gpuTotalBytes: number | null;
  gpuFloorBytes: number | null;
  specUnpriced: boolean;
}

const CACHE = new Map<string, Estimate>();
const IN_FLIGHT = new Map<string, Promise<Estimate>>();

const CACHE_LIMIT = 256;

const FAILURE_TTL_MS = 30_000;

const failedAt = new Map<string, number>();

function remember(cacheKey: string, estimate: Estimate, failed: boolean): void {
  if (CACHE.size >= CACHE_LIMIT && !CACHE.has(cacheKey)) {
    const oldest = CACHE.keys().next().value;
    if (oldest !== undefined) {
      CACHE.delete(oldest);
      failedAt.delete(oldest);
    }
  }
  CACHE.set(cacheKey, estimate);
  if (failed) failedAt.set(cacheKey, Date.now());
  else failedAt.delete(cacheKey);
}

function cached(cacheKey: string): Estimate | undefined {
  const hit = CACHE.get(cacheKey);
  if (!hit) return undefined;
  const failedTime = failedAt.get(cacheKey);
  if (failedTime !== undefined && Date.now() - failedTime > FAILURE_TTL_MS) {
    CACHE.delete(cacheKey);
    failedAt.delete(cacheKey);
    return undefined;
  }
  return hit;
}

const MISS: Estimate = {
  kvBytes: null,
  weightsBytes: null,
  specBytes: null,
  nCtx: 0,
  projectorBytes: null,
  kvCheckpointBytes: null,
  specFixedBytes: null,
  computeBytes: null,
  contextIsPinned: null,
  inheritedDevicePin: null,
  gpuTotalBytes: null,
  gpuFloorBytes: null,
  specUnpriced: false,
};

function subscribeToConfigChanges(onChange: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const onConfigWrite = () => {
    configsDirty = true;
    onChange();
  };
  window.addEventListener(PER_MODEL_CONFIG_UPDATED_EVENT, onConfigWrite);
  const onStorage = (event: Event) => {
    const key = (event as StorageEvent).key;
    if (key == null || watchedStorageKeys().includes(key)) onConfigWrite();
  };
  window.addEventListener("storage", onStorage);
  const unsubscribeStore = useChatRuntimeStore.subscribe(onChange);
  return () => {
    window.removeEventListener(PER_MODEL_CONFIG_UPDATED_EVENT, onConfigWrite);
    window.removeEventListener("storage", onStorage);
    unsubscribeStore();
  };
}

/** A function: an import cycle can leave these consts in TDZ. */
const watchedStorageKeys = () => [
  PER_MODEL_CONFIG_STORAGE_KEY,
  CHAT_GPU_MEMORY_MODE_KEY,
  CHAT_SPECULATIVE_TYPE_KEY,
];

const subscribeNothing = () => () => {};

const readZeroEpoch = () => 0;

let configEpoch = 0;
let lastConfigSignature = "";
let lastPrefSignature = "";
// The store ticks per streamed token, so only re-serialise configs after a write.
let configsDirty = true;

function readConfigEpoch(): number {
  const pin = useChatRuntimeStore.getState();
  const pinSignature = `${(pin.selectedGpuIds ?? []).join(",")} ${pin.selectedGpuIndexKind ?? ""} ${pin.speculativeType ?? ""}`;
  const prefSignature = `${readPersistedGpuMemoryMode()} ${readPersistedSpeculativeType()} ${pinSignature}`;
  if (prefSignature !== lastPrefSignature) {
    lastPrefSignature = prefSignature;
    configEpoch += 1;
  }
  if (configsDirty) {
    configsDirty = false;
    const signature = JSON.stringify(listPerModelConfigs());
    if (signature !== lastConfigSignature) {
      lastConfigSignature = signature;
      configEpoch += 1;
    }
  }
  return configEpoch;
}

function configFor(source: ModelMemorySource): PerModelConfig | undefined {
  const wantId = normalizeModelIdentity(source.repoId);
  const wantVariant = normalizeGgufVariantIdentity(source.quant);
  return listPerModelConfigs().find(
    (e) =>
      normalizeModelIdentity(e.modelId) === wantId &&
      normalizeGgufVariantIdentity(e.ggufVariant) === wantVariant,
  )?.config;
}

function pinnedContext(config: PerModelConfig | undefined): number | undefined {
  return config?.customContextLength || config?.maxSeqLength || undefined;
}

function budgetIsMeaningful(config: PerModelConfig | undefined): boolean {
  const mode = config?.gpuMemoryMode ?? readPersistedGpuMemoryMode();
  if (mode === "manual") return false;
  const sessionPin = useChatRuntimeStore.getState().selectedGpuIds;
  if (sessionPin != null && sessionPin.length > 0) return false;
  if (!config) return true;
  if (extraArgsOwnPlacement(config.llamaExtraArgs)) return false;
  if (extraArgsShapeKvCache(config.llamaExtraArgs)) return false;
  if (extraArgsAddResidentFiles(config.llamaExtraArgs)) return false;
  return (
    config.selectedGpuIds == null &&
    (config.gpuLayers == null || config.gpuLayers < 0) &&
    (config.nCpuMoe == null || config.nCpuMoe === 0)
  );
}

function effectiveSpeculativeType(
  config: PerModelConfig | undefined,
): string | undefined {
  // Runtime value first: forced modes are never persisted.
  return (
    config?.speculativeType ??
    useChatRuntimeStore.getState().speculativeType ??
    readPersistedSpeculativeType()
  );
}

async function fetchEstimate(
  cacheKey: string,
  source: ModelMemorySource,
  nCtx: number | undefined,
  config: PerModelConfig | undefined,
): Promise<Estimate> {
  const known = cached(cacheKey) ?? IN_FLIGHT.get(cacheKey);
  if (known) return known;

  const run = estimateKvCache(source.repoId, source.quant, nCtx, {
    cacheTypeKv: config?.kvCacheDtype,
    nParallel: config?.nParallel,
    speculativeType: effectiveSpeculativeType(config),
    specDraftNMax: config?.specDraftNMax,
    specDraftCacheType: config?.specDraftCacheDtype,
    ctxCheckpoints: config?.ctxCheckpoints,
    disableVision: config?.disableVision,
    nBatch: config?.nBatch,
    nUbatch: config?.nUbatch,
    tensorParallel: config?.tensorParallel,
  })
    .then((r) => {
      const estimate: Estimate = {
        kvBytes: r.kv_bytes,
        weightsBytes:
          r.weights_bytes == null
            ? null
            : Math.max(0, r.weights_bytes - (r.lookup_table_bytes ?? 0)),
        specBytes: r.spec_bytes,
        nCtx: r.n_ctx ?? 0,
        projectorBytes: r.projector_bytes ?? null,
        kvCheckpointBytes: r.kv_checkpoint_bytes ?? null,
        specFixedBytes: r.spec_fixed_bytes ?? null,
        computeBytes: r.compute_bytes ?? null,
        contextIsPinned: r.context_is_pinned ?? null,
        inheritedDevicePin: r.inherited_device_pin ?? null,
        gpuTotalBytes: r.gpu_bytes ?? null,
        gpuFloorBytes: r.gpu_floor_bytes ?? null,
        specUnpriced: r.spec_unpriced === true,
      };
      remember(cacheKey, estimate, estimateIsUnsized(estimate));
      return estimate;
    })
    .catch(() => {
      remember(cacheKey, MISS, true);
      return MISS;
    })
    .finally(() => IN_FLIGHT.delete(cacheKey));

  IN_FLIGHT.set(cacheKey, run);
  return run;
}

export function useModelMemory(
  source: ModelMemorySource | undefined,
  gpuGb?: number | null,
): ModelMemorySegments {
  const [entry, setEntry] = useState<{
    key: string;
    estimate: Estimate;
  } | null>(null);
  const enabled = useChatRuntimeStore((state) => state.showMemoryBar);

  const watching = enabled && source != null;
  const epoch = useSyncExternalStore(
    watching ? subscribeToConfigChanges : subscribeNothing,
    watching ? readConfigEpoch : readZeroEpoch,
    () => 0,
  );

  const inferenceGpu = useInferenceGpuInfo();
  const budgetIsDedicatedVram =
    !inferenceGpu.sharedMemory &&
    !inferenceGpu.unifiedMemory &&
    inferenceGpu.backend !== "mlx";

  const [budgetFraction, setBudgetFraction] = useState<number | null>(null);

  const repoId = source?.repoId;
  const quant = source?.quant;
  const sizeBytes = source?.sizeBytes;
  const loadId = source?.loadId;
  const plan = useMemo(() => {
    const isDirectGgufFile = (loadId ?? "").toLowerCase().endsWith(".gguf");
    if (!enabled || !repoId || (!quant && !isDirectGgufFile)) return null;
    const quantLabel = quant ?? "";
    const config = configFor({ repoId, quant: quantLabel });
    const nCtx = pinnedContext(config);
    const cacheKey = estimateCacheKey({
      repoId: loadId || repoId,
      quant: quantLabel,
      sizeBytes,
      nCtx,
      kvCacheDtype: config?.kvCacheDtype,
      speculativeType: effectiveSpeculativeType(config),
      nParallel: config?.nParallel,
      specDraftNMax: config?.specDraftNMax,
      specDraftCacheType: config?.specDraftCacheDtype,
      ctxCheckpoints: config?.ctxCheckpoints,
      disableVision: config?.disableVision,
      nBatch: config?.nBatch,
      nUbatch: config?.nUbatch,
      tensorParallel: config?.tensorParallel,
    });
    return {
      source: { repoId: loadId || repoId, quant: quantLabel },
      config,
      nCtx,
      cacheKey,
      trustBudget: budgetIsMeaningful(config) && budgetIsDedicatedVram,
    };
    // `epoch` tracks localStorage; as a cache key, any save would evict.
    // biome-ignore lint/correctness/useExhaustiveDependencies: see above
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, repoId, loadId, quant, sizeBytes, epoch, budgetIsDedicatedVram]);

  useEffect(() => {
    if (!plan) return;
    let alive = true;
    const unsubscribe = subscribeVramBudgetSettings((s) => {
      if (alive) setBudgetFraction(s.fraction);
    });
    void loadVramBudgetSettings()
      .then((s) => {
        if (alive && s) setBudgetFraction(s.fraction);
      })
      .catch(() => {
        // Falls back to the headroom ratio the fit badge already uses.
      });
    return () => {
      alive = false;
      unsubscribe();
    };
  }, [plan]);

  useEffect(() => {
    if (!plan) return;
    let alive = true;
    void fetchEstimate(plan.cacheKey, plan.source, plan.nCtx, plan.config).then(
      (estimate) => {
        if (alive) setEntry({ key: plan.cacheKey, estimate });
      },
    );
    return () => {
      alive = false;
    };
  }, [plan]);

  const budgetGb =
    inferenceGpu.dedicatedMemoryTotalGb > 0 &&
    inferenceGpu.dedicatedMemoryTotalGb < inferenceGpu.memoryTotalGb
      ? inferenceGpu.dedicatedMemoryTotalGb
      : gpuGb;

  return useMemo(() => {
    if (!plan?.trustBudget) return computeModelMemory({});
    const estimate = entry?.key === plan.cacheKey ? entry.estimate : undefined;
    // An unpriced drafter can be the largest allocation, so draw nothing.
    if (estimate?.specUnpriced) return computeModelMemory({});
    if (estimate?.inheritedDevicePin) return computeModelMemory({});
    const weights = memoryBarWeightsBytes(estimate, source);
    return computeModelMemory({
      weightsBytes:
        weights == null ? weights : weights + (estimate?.projectorBytes ?? 0),
      kvBytes:
        estimate?.kvBytes == null
          ? estimate?.kvBytes
          : Math.max(0, estimate.kvBytes - (estimate.kvCheckpointBytes ?? 0)),
      specBytes: estimate?.specBytes,
      specFixedBytes: estimate?.specFixedBytes,
      computeBytes: estimate?.computeBytes,
      gpuTotalBytes: estimate?.gpuTotalBytes,
      gpuFloorBytes: estimate?.gpuFloorBytes,
      nCtx: estimate?.nCtx,
      // Dedicated VRAM only: the combined total adds the iGPU's free-RAM allowance, and mixed hosts reach here.
      gpuGb: budgetGb,
      budgetFraction,
      contextIsAutoFitted:
        estimate?.contextIsPinned == null
          ? plan.nCtx == null
          : !estimate.contextIsPinned,
    });
  }, [plan, entry, source?.sizeBytes, source?.lookupTableBytes, budgetGb, budgetFraction]);
}
