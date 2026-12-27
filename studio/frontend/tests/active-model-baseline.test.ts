// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { ActiveModelConfigState } from "../src/features/model-picker/hooks/use-active-model-config.ts";
import type { PerModelConfig } from "../src/features/model-picker/model-config/per-model-config.ts";
import * as gpuTensorSplit from "../src/hooks/gpu-tensor-split.ts";
import * as managedEngine from "../src/lib/managed-engine.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function useActiveStateFor(patch: Record<string, unknown>, gguf = true) {
  const state = {
    params: { checkpoint: "unsloth/Qwen3-0.6B-GGUF", maxSeqLength: 2048 },
    loadedLlamaExtraArgs: null,
    ...patch,
  };
  const { useActiveModelConfig } = loadWithStubs<{
    useActiveModelConfig: () => ActiveModelConfigState;
  }>(
    new URL(
      "../src/features/model-picker/hooks/use-active-model-config.ts",
      import.meta.url,
    ),
    {
      "@/features/chat": {
        isExternalModelId: () => false,
        useChatRuntimeStore: (select: (value: typeof state) => unknown) =>
          select(state),
      },
      "@/config/env": { usePlatformStore: () => ({ deviceType: "cuda" }) },
      "@/lib/managed-engine": managedEngine,
      "@/features/npu": {
        isNpuModelId: (value: string | null | undefined) =>
          Boolean(value?.startsWith("lemonade:")),
      },
      react: { useMemo: (factory: () => unknown) => factory() },
      "@/lib/local-path": { looksLikeLocalPath: (path: string) => path.startsWith("/") },
      "../model-config/per-model-config": {
        isServedByLlamaCpp: () => gguf,
        residentIsServedByMlx: () => patch.loadedIsMlx === true,
      },
    },
  );
  return useActiveModelConfig();
}

const useActiveConfigFor = (patch: Record<string, unknown>, gguf = true) =>
  useActiveStateFor(patch, gguf).config!;

function configsEqual(persistedMode: string) {
  return loadWithStubs<{
    perModelConfigsEqual: (
      a: PerModelConfig,
      b: PerModelConfig,
      options?: { followGlobal?: boolean },
    ) => boolean;
  }>(
    new URL(
      "../src/features/model-picker/model-config/apply-per-model-config.ts",
      import.meta.url,
    ),
    {
      "@/features/chat/stores/chat-runtime-store": {
        normalizeSpeculativeType: (value: string | null | undefined) =>
          value == null || value === "" ? null : value.toLowerCase(),
        readPersistedSpeculativeType: () => persistedMode,
      },
      "@/features/chat/presets/preset-policy": {},
      "@/hooks/gpu-tensor-split": gpuTensorSplit,
      "./config-signature": { gpuFieldsSignature: () => "" },
      "./per-model-config": {
        normalizeMaxSeqLength: (value: number | null | undefined) =>
          value ?? null,
        sameEngramPrecision: (a: string | null | undefined, b: string | null | undefined) =>
          (a?.toUpperCase() ?? null) === (b?.toUpperCase() ?? null),
      },
    },
  ).perModelConfigsEqual;
}

const BASE: PerModelConfig = {
  customContextLength: null,
  maxSeqLength: null,
  kvCacheDtype: null,
  speculativeType: null,
  specDraftNMax: null,
  nParallel: null,
  reasoningBudget: -1,
  reasoningBudgetMessage: "",
  nBatch: null,
  nUbatch: null,
  tensorParallel: false,
  disableVision: false,
  chatTemplateOverride: null,
};

test("the active GGUF baseline carries the arguments the server runs with", () => {
  const config = useActiveConfigFor({ loadedLlamaExtraArgs: ["--no-warmup"] });
  assert.deepEqual(config.llamaExtraArgs, ["--no-warmup"]);
  assert.deepEqual(
    useActiveConfigFor({ loadedLlamaExtraArgs: [] }).llamaExtraArgs,
    [],
  );
});

test("local MLX run settings retain the loaded weight precision", () => {
  const params = { checkpoint: "/models/export", maxSeqLength: 4096, loadIn4bit: false };
  assert.equal(useActiveConfigFor({ params, loadedIsMlx: true }, false).loadIn4bit, false);
  assert.equal(
    useActiveConfigFor(
      { params: { ...params, checkpoint: "org/model" }, loadedIsMlx: true },
      false,
    ).loadIn4bit,
    undefined,
  );
});

test("a loaded NPU model's runtime length is not read back as a context pin", () => {
  const params = { checkpoint: "lemonade:qwen3-0.6b-FLM", maxSeqLength: 4096 };
  assert.equal(useActiveConfigFor({ params }, false).maxSeqLength, null);
  assert.equal(
    useActiveConfigFor({ params: { ...params, checkpoint: "unsloth/Qwen3-0.6B" } }, false)
      .maxSeqLength,
    4096,
  );
});

test("a freshly loaded NPU model under Auto is at the defaults, not an unsaved change", () => {
  // The store as an Auto NPU load's status leaves it: no pin, no speculative mode, settings unset.
  const config = useActiveConfigFor(
    {
      params: { checkpoint: "lemonade:qwen3.5-9b-FLM", maxSeqLength: 4096, loadIn4bit: true },
      customContextLength: null,
      speculativeType: null,
      reasoningBudget: -1,
      reasoningBudgetMessage: "",
      npuPowerMode: null,
      npuPrefillChunkLen: null,
      npuImgPreResize: null,
    },
    false,
  );
  assert.equal(config.speculativeType, null);
  assert.equal(config.customContextLength ?? config.maxSeqLength ?? null, null);
  assert.ok(configsEqual("auto")({ ...config, customContextLength: null }, BASE));
  const gguf = useActiveConfigFor({ speculativeType: null });
  assert.equal(gguf.speculativeType, "auto");
});

test("unreported or non-llama.cpp arguments stay absent so the stored row can hydrate", () => {
  assert.equal("llamaExtraArgs" in useActiveConfigFor({}), false);
  assert.equal(
    "llamaExtraArgs" in
      useActiveConfigFor({ loadedLlamaExtraArgs: ["--no-warmup"] }, false),
    false,
  );
});

test("following the global mode, a stored Auto (null) equals the mode it resolves to", () => {
  const runtime = { followGlobal: true };
  const autoEqual = configsEqual("auto");
  assert.ok(autoEqual(BASE, { ...BASE, speculativeType: "auto" }, runtime));
  assert.ok(!autoEqual(BASE, { ...BASE, speculativeType: "off" }, runtime));
  const offEqual = configsEqual("off");
  assert.ok(offEqual(BASE, { ...BASE, speculativeType: "off" }, runtime));
  assert.ok(!offEqual(BASE, { ...BASE, speculativeType: "auto" }, runtime));
});

test("between stored configs a null mode stays distinct from an explicit one", () => {
  const offEqual = configsEqual("off");
  assert.ok(!offEqual(BASE, { ...BASE, speculativeType: "off" }));
  assert.ok(offEqual({ ...BASE, speculativeType: "mtp" }, { ...BASE, speculativeType: "MTP" }));
});

test("a GPU model loaded after an NPU one does not carry the NPU settings", () => {
  const stale = { npuPowerMode: "turbo", npuPrefillChunkLen: 1024, npuImgPreResize: 448 };
  const gpu = useActiveConfigFor(stale);
  assert.equal(gpu.npuPowerMode, null);
  assert.equal(gpu.npuPrefillChunkLen, null);
  assert.equal(gpu.npuImgPreResize, null);
  const npu = useActiveConfigFor({
    ...stale,
    params: { checkpoint: "lemonade:qwen3-0.6b-FLM", maxSeqLength: 8192 },
  }, false);
  assert.equal(npu.npuPowerMode, "turbo");
  assert.equal(npu.npuPrefillChunkLen, 1024);
});

test("a GGUF loaded on Strata is a GGUF model with its context pin, though llama.cpp does not serve it", () => {
  const params = { checkpoint: "unsloth/Qwen4-35B-A3B-GGUF", engine: "strata", maxSeqLength: 262144 };
  const strata = useActiveStateFor(
    { params, loadedEngine: "strata", customContextLength: 262144 },
    false,
  );
  assert.equal(strata.isGguf, false);
  assert.equal(strata.isGgufModel, true);
  assert.equal(strata.config?.customContextLength, 262144);
  assert.equal(strata.config?.maxSeqLength, null);
  const vllm = useActiveStateFor({ params: { ...params, engine: "vllm" }, loadedEngine: "vllm" }, false);
  assert.equal(vllm.isGgufModel, false);
  assert.equal(vllm.config?.maxSeqLength, 262144);
});
