// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  gpuFieldsSignature,
  modelConfigInstanceKey,
} from "../src/features/model-picker/model-config/config-signature.ts";
import type { PerModelConfig } from "../src/features/model-picker/model-config/per-model-config.ts";

const MODEL = "unsloth/Qwen3-8B-GGUF";
const VARIANT = "Q4_K_M";

const LIVE: PerModelConfig = {
  customContextLength: 16384,
  maxSeqLength: null,
  kvCacheDtype: "q8_0",
  speculativeType: "ngram",
  specDraftNMax: 6,
  nParallel: 4,
  reasoningBudget: 2048,
  reasoningBudgetMessage: "Budget exhausted",
  nBatch: 4096,
  nUbatch: 1024,
  tensorParallel: true,
  disableVision: false,
  chatTemplateOverride: null,
  gpuMemoryMode: "manual",
  gpuLayers: 24,
  nCpuMoe: 3,
  selectedGpuIds: [0, 1],
};

const SAVED: PerModelConfig = {
  customContextLength: null,
  maxSeqLength: null,
  kvCacheDtype: null,
  speculativeType: "auto",
  specDraftNMax: null,
  nParallel: null,
  reasoningBudget: -1,
  reasoningBudgetMessage: "",
  nBatch: null,
  nUbatch: null,
  tensorParallel: false,
  disableVision: false,
  chatTemplateOverride: null,
  gpuMemoryMode: "auto",
  gpuLayers: -1,
  nCpuMoe: 0,
  selectedGpuIds: null,
};

/** ModelConfigPage seeds from loadedConfig once per mounted instance. */
function renderEditor(
  previous: { key: string; editing: PerModelConfig } | null,
  key: string,
  loadedConfig: PerModelConfig | null,
): { key: string; editing: PerModelConfig } {
  if (previous && previous.key === key) {
    return previous;
  }
  return { key, editing: loadedConfig ?? SAVED };
}

test("the settings editor re-seeds when the live config arrives after mount", () => {
  let editor = renderEditor(
    null,
    modelConfigInstanceKey(MODEL, VARIANT, null),
    null,
  );
  assert.deepEqual(editor.editing, SAVED);

  editor = renderEditor(
    editor,
    modelConfigInstanceKey(MODEL, VARIANT, LIVE),
    LIVE,
  );
  assert.deepEqual(editor.editing, LIVE);
});

test("a repeated status poll keeps the same editor instance", () => {
  const first = renderEditor(
    null,
    modelConfigInstanceKey(MODEL, VARIANT, LIVE),
    LIVE,
  );
  // An equal config from the next poll must not remount and discard what was typed.
  const again = renderEditor(
    first,
    modelConfigInstanceKey(MODEL, VARIANT, { ...LIVE }),
    LIVE,
  );
  assert.equal(again, first);
});

test("every mirrored setting moves the instance key", () => {
  const base = modelConfigInstanceKey(MODEL, VARIANT, LIVE);
  const changes: PerModelConfig[] = [
    { ...LIVE, customContextLength: 8192 },
    { ...LIVE, maxSeqLength: 4096 },
    { ...LIVE, kvCacheDtype: "f16" },
    { ...LIVE, mlxKvQuant: "4" },
    { ...LIVE, speculativeType: "off" },
    { ...LIVE, specDraftNMax: 4 },
    { ...LIVE, nParallel: 1 },
    { ...LIVE, reasoningBudget: 0 },
    { ...LIVE, reasoningBudgetMessage: "Done thinking" },
    { ...LIVE, tensorParallel: false },
    { ...LIVE, chatTemplateOverride: "{{ bos_token }}" },
    { ...LIVE, gpuMemoryMode: "auto" },
    { ...LIVE, gpuLayers: 20 },
    { ...LIVE, nCpuMoe: 0 },
    { ...LIVE, selectedGpuIds: [0] },
  ];
  for (const changed of changes) {
    assert.notEqual(modelConfigInstanceKey(MODEL, VARIANT, changed), base);
  }
  // GPU order is device order, so a reorder must change the key.
  assert.notEqual(
    modelConfigInstanceKey(MODEL, VARIANT, { ...LIVE, selectedGpuIds: [1, 0] }),
    base,
  );
  assert.equal(
    modelConfigInstanceKey(MODEL, VARIANT, { ...LIVE, selectedGpuIds: [...LIVE.selectedGpuIds!] }),
    base,
  );
});

test("the model and its quant still key the editor", () => {
  const base = modelConfigInstanceKey(MODEL, VARIANT, LIVE);
  assert.notEqual(modelConfigInstanceKey("unsloth/Other-GGUF", VARIANT, LIVE), base);
  assert.notEqual(modelConfigInstanceKey(MODEL, "Q8_0", LIVE), base);
  assert.equal(
    modelConfigInstanceKey(MODEL, null, LIVE),
    modelConfigInstanceKey(MODEL, undefined, LIVE),
  );
});

test("the arguments the model is running with key the editor", () => {
  const running = { ...LIVE, llamaExtraArgs: ["--numa", "distribute"] };
  const base = modelConfigInstanceKey(MODEL, VARIANT, running);
  assert.notEqual(
    modelConfigInstanceKey(MODEL, VARIANT, { ...LIVE, llamaExtraArgs: ["--numa", "isolate"] }),
    base,
  );
  assert.notEqual(modelConfigInstanceKey(MODEL, VARIANT, { ...LIVE, llamaExtraArgs: [] }), base);
  assert.notEqual(modelConfigInstanceKey(MODEL, VARIANT, LIVE), base);
  assert.equal(
    modelConfigInstanceKey(MODEL, VARIANT, { ...LIVE, llamaExtraArgs: [...running.llamaExtraArgs] }),
    base,
  );
});

test("on one GPU, Manual without a layer count is the same setting as Default", () => {
  const placed = (config: Partial<typeof LIVE>) =>
    gpuFieldsSignature({ ...LIVE, selectedGpuIds: null, ...config });
  const auto = placed({ gpuMemoryMode: "auto", gpuLayers: -1 });
  assert.equal(placed({ gpuMemoryMode: "manual", gpuLayers: -1 }), auto);
  assert.equal(
    placed({ gpuMemoryMode: "manual", gpuLayers: -1, llamaExtraArgs: ["-ngl", "auto"] }),
    auto,
  );
  const both = { selectedGpuIds: [0, 1], gpuLayers: -1 };
  assert.notEqual(
    placed({ ...both, gpuMemoryMode: "manual" }),
    placed({ ...both, gpuMemoryMode: "auto" }),
  );
  assert.notEqual(placed({ gpuMemoryMode: "manual", gpuLayers: 0 }), auto);
  assert.notEqual(
    placed({ gpuMemoryMode: "manual", gpuLayers: -1, llamaExtraArgs: ["-ngl", "20"] }),
    auto,
  );
});
