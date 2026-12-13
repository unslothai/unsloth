// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

registerBundlerResolver();
const { store } = installLocalStorageFake();

const { failedLoadInitialConfig, resolveInitialConfig, savePerModelConfig } =
  await import("../src/features/model-picker/model-config/per-model-config.ts");

const config = (nParallel: number) => ({
  customContextLength: null,
  maxSeqLength: null,
  kvCacheDtype: null,
  speculativeType: null,
  specDraftNMax: null,
  nParallel,
  reasoningBudget: -1,
  reasoningBudgetMessage: "",
  nBatch: null,
  nUbatch: null,
  tensorParallel: false,
  disableVision: false,
  chatTemplateOverride: null,
});

test("a failed standalone .gguf finds settings an older picker saved under its quant label", () => {
  store.clear();
  const path = "/models/qwen3-0.6b-Q4_K_M.gguf";
  savePerModelConfig(path, "Q4_K_M", config(3));
  // The handed-off target keys it by the bare path, which has no record.
  assert.equal(resolveInitialConfig(path, null).remembered, false);
  assert.equal(failedLoadInitialConfig(path, "Q4_K_M")?.nParallel, 3);
});

test("a failed bare snapshot path is left to its repo key", () => {
  store.clear();
  const snapshot =
    "/home/u/.cache/huggingface/hub/models--unsloth--Repo-GGUF/snapshots/2f1c9ab";
  savePerModelConfig("unsloth/Repo-GGUF", null, config(4));
  assert.equal(failedLoadInitialConfig(snapshot, null), null);
});

test("nothing saved seeds nothing", () => {
  store.clear();
  assert.equal(failedLoadInitialConfig("unsloth/Other-GGUF", "Q8_0"), null);
});
