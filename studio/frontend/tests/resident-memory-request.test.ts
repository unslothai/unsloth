// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import {
  estimateBatchSettings,
  resolveResidentEstimateRequest,
  selectResidentEstimateSettings,
} from "../src/features/model-picker/model-config/resident-memory-request.ts";

const loaded: Parameters<typeof selectResidentEstimateSettings>[0] = {
  modelLoading: false,
  loadedKvCacheDtype: null,
  loadedEffectiveKvCacheDtype: "q8_0",
  loadedEngramPrecision: "IQ4_NL",
  loadedParallelSlots: null,
  loadedEffectiveNBatch: null,
  loadedEffectiveNUbatch: null,
  loadedNParallel: 2,
  loadedNBatch: 512,
  loadedNUbatch: 128,
  loadedCtxCheckpoints: 8,
  loadedSpeculativeType: "off",
  loadedSpecDraftNMax: 3,
  loadedSpecDraftCacheDtype: "q8_0",
  loadedTensorParallel: false,
  loadedDisableVision: true,
  loadedGpuMemoryMode: "auto",
  loadedGpuLayers: null,
  loadedNCpuMoe: null,
  loadedGpuIds: [1, 0],
  loadedSplitRatio: [3, 1],
  loadedLlamaExtraArgs: ["--no-kv-offload"],
  loadedLoadMode: "mmap",
  loadedCpuFallback: false,
  specFallbackReason: null,
  mmprojFallbackReason: null,
};

test("pending controls cannot change the loaded placement or memory requirements", () => {
  const pending = {
    modelPath: "model",
    ggufVariant: "Q4_K_M",
    nCtx: 262144,
    cacheTypeKv: "f16",
    nParallel: 8,
    nBatch: 4096,
    nUbatch: 2048,
    ctxCheckpoints: 64,
    speculativeType: "mtp",
    specDraftNMax: 16,
    specDraftCacheType: "f16",
    tensorParallel: true,
    disableVision: false,
    gpuMemoryMode: "manual",
    gpuLayers: 99,
    nCpuMoe: 0,
    selectedGpuIds: [0, 1],
    tensorSplit: [1, 2],
    llamaExtraArgs: ["--swa-full"],
    loadMode: "dio",
  };
  const request = resolveResidentEstimateRequest(
    pending,
    selectResidentEstimateSettings({ ...pending, ...loaded }),
    8192,
  );
  assert.deepEqual(request, {
    modelPath: "model",
    ggufVariant: "Q4_K_M",
    engramPrecision: "IQ4_NL",
    hfToken: undefined,
    nativePathToken: undefined,
    nCtx: 8192,
    cacheTypeKv: "q8_0",
    nParallel: 2,
    nBatch: 512,
    nUbatch: 128,
    ctxCheckpoints: 8,
    speculativeType: "off",
    specDraftNMax: 3,
    specDraftCacheType: "q8_0",
    tensorParallel: false,
    disableVision: true,
    gpuMemoryMode: "auto",
    gpuLayers: null,
    nCpuMoe: null,
    selectedGpuIds: [1, 0],
    tensorSplit: [3, 1],
    llamaExtraArgs: ["--no-kv-offload"],
    loadMode: "mmap",
  });
  const defaults = resolveResidentEstimateRequest(
    pending,
    selectResidentEstimateSettings({
      ...loaded,
      loadedNParallel: null,
      loadedLlamaExtraArgs: null,
    }),
    8192,
  );
  assert.equal(defaults?.nParallel, null);
  assert.equal(defaults?.llamaExtraArgs, null);
});

test("the panel uses served sizes only while showing the unchanged model", () => {
  const requested = { nParallel: 2, nBatch: null, nUbatch: 2048 };
  const running = {
    loadedParallelSlots: 1,
    loadedEffectiveNBatch: 1024,
    loadedEffectiveNUbatch: 512,
  };
  assert.deepEqual(estimateBatchSettings(requested, running), {
    nParallel: 1,
    nBatch: 1024,
    nUbatch: 512,
  });
  assert.deepEqual(estimateBatchSettings(requested, loaded), requested);
  assert.deepEqual(estimateBatchSettings(requested, null), requested);
});

test("a reduced slot count and batch sizes also reduce the resident estimate", () => {
  const settings = selectResidentEstimateSettings({
    ...loaded,
    loadedNParallel: 2,
    loadedNBatch: 4096,
    loadedNUbatch: 2048,
    loadedParallelSlots: 1,
    loadedEffectiveNBatch: 2048,
    loadedEffectiveNUbatch: 512,
  });
  const request = resolveResidentEstimateRequest({ modelPath: "model" }, settings, 131072);
  assert.equal(request?.nParallel, 1);
  assert.equal(request?.nBatch, 2048);
  assert.equal(request?.nUbatch, 512);
});

test("missing baselines and recorded fallbacks withhold resident credit", () => {
  for (const patch of [
    { modelLoading: true },
    { loadedGpuMemoryMode: null },
    { loadedSpeculativeType: null },
    { loadedTensorParallel: null },
    { loadedDisableVision: null },
    { loadedGpuMemoryMode: "manual" as const, loadedGpuLayers: null, loadedNCpuMoe: 0 },
    { loadedGpuMemoryMode: "manual" as const, loadedGpuLayers: 12, loadedNCpuMoe: null },
    { loadedCpuFallback: true },
    { specFallbackReason: "runtime_error" },
    { mmprojFallbackReason: "cpu_offload" as const },
    { mmprojFallbackReason: "projector_startup_failure" as const },
  ]) {
    assert.equal(selectResidentEstimateSettings({ ...loaded, ...patch }), null);
  }
  const settings = selectResidentEstimateSettings(loaded);
  for (const context of [null, 0, Number.NaN]) {
    assert.equal(
      resolveResidentEstimateRequest(
        { modelPath: "model", nCtx: 262144 },
        settings,
        context,
      ),
      null,
    );
  }
  assert.equal(resolveResidentEstimateRequest(null, settings, 8192), null);
});

test("fixed Manual layers and automatic layers retain their loaded meaning", () => {
  for (const layers of [12, -1]) {
    const settings = selectResidentEstimateSettings({
      ...loaded,
      loadedGpuMemoryMode: "manual",
      loadedGpuLayers: layers,
      loadedNCpuMoe: 4,
    });
    assert.equal(settings?.gpuMemoryMode, "manual");
    assert.equal(settings?.gpuLayers, layers < 0 ? null : layers);
    assert.equal(settings?.nCpuMoe, 4);
  }
});

test("an MLX resident is priced at its served window and loaded cache width", () => {
  const pending = {
    modelPath: "mlx-community/Qwen3-8B-4bit",
    ggufVariant: null,
  };
  const settings = selectResidentEstimateSettings({ ...loaded });
  const request = resolveResidentEstimateRequest(pending, settings, 8192, {
    kvQuant: "4",
  });
  assert.equal(request?.maxSeqLength, 8192);
  assert.equal(request?.mlxKvQuant, "4");
  assert.equal(request?.mlxPleOffload, "off");
  assert.equal(request?.mlxExpertOffload, "off");
  const offloaded = resolveResidentEstimateRequest(pending, settings, 8192, {
    kvQuant: null,
    pleOffload: 1,
    expertOffload: 0.5,
  });
  assert.equal(offloaded?.mlxPleOffload, 1);
  assert.equal(offloaded?.mlxExpertOffload, 0.5);
  const auto = resolveResidentEstimateRequest(pending, settings, 8192, {
    kvQuant: null,
  });
  assert.equal(auto?.maxSeqLength, 8192);
  assert.equal(auto?.mlxKvQuant, null);
  const gguf = resolveResidentEstimateRequest(pending, settings, 8192);
  assert.ok(gguf && !("maxSeqLength" in gguf) && !("mlxKvQuant" in gguf));
});

test("an MLX resident is credited without the llama.cpp settings it never records", () => {
  const pending = { modelPath: "mlx-community/Qwen3-8B-4bit", ggufVariant: null };
  const request = resolveResidentEstimateRequest(pending, null, 20736, {
    kvQuant: null,
  });
  assert.equal(request?.maxSeqLength, 20736);
  assert.equal(resolveResidentEstimateRequest(pending, null, 20736), null);
  // activeLoadedContext is GGUF-only, so MLX residents read loadedContextLength.
  const page = readFileSync(
    new URL(
      "../src/features/model-picker/components/model-config-page.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(
    page,
    /targetIsMlx && isActiveModel \? loadedContextLength : activeLoadedContext/,
  );
});
