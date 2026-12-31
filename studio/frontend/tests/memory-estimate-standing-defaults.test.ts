// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// GPU memory mode and VRAM budget are usually absent and must resolve as the launch does.
// A model without its own mode is in Default: Manual of another model must not reach it.

import assert from "node:assert/strict";
import test from "node:test";

import { DEFAULT_VRAM_FRACTION } from "../src/hooks/gpu-vram.ts";

import { DEFAULT_GPU_PLACEMENT } from "../src/features/chat/lib/gpu-placement.ts";
import { reconcileTensorSplit } from "../src/hooks/gpu-tensor-split.ts";
import { readSrc, readText } from "./helpers/kit.ts";

const CONFIG_PAGE = readSrc("features/model-picker/components/model-config-page.tsx");
const APPLY_CONFIG = readSrc("features/model-picker/model-config/apply-per-model-config.ts");
const NORMALIZE_CONFIG = readSrc("features/model-picker/model-config/per-model-config.ts");
const RUNTIME = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const COMPOSER = readSrc("features/chat/shared-composer.tsx");
const BUDGET_SETTINGS = readText("../../backend/utils/vram_budget_settings.py");

test("only Manual is stored for a model", () => {
  assert.match(NORMALIZE_CONFIG, /if \(partial\.gpuMemoryMode === "manual"\)/);
});

test("the load path resolves an absent mode to Default", () => {
  assert.match(
    APPLY_CONFIG,
    /gpuMemoryMode: options\.isDiffusion \? "auto" : \(config\.gpuMemoryMode \?\? "auto"\),/,
  );
});

test("the GPU Memory select shows the mode the load will use", () => {
  assert.match(CONFIG_PAGE, /const mode = config\.gpuMemoryMode \?\? "auto";/);
});

test("no GPU memory mode is stored for all models, and an old stored Manual is not read", () => {
  for (const source of [RUNTIME, ADAPTER, COMPOSER, CONFIG_PAGE, APPLY_CONFIG]) {
    assert.doesNotMatch(source, /[pP]ersist\w*GpuMemoryMode|gpu_memory_mode["']/);
  }
});

test("a compare pane without its own settings never inherits the loaded model's Manual", () => {
  const start = COMPOSER.indexOf("const compareLoadKnobs =");
  const block = COMPOSER.slice(start, COMPOSER.indexOf("};", start) + 2);
  const knobs = new Function(
    "store",
    "DEFAULT_GPU_PLACEMENT",
    `${block}\nreturn compareLoadKnobs;`,
  );
  const store = { gpuMemoryMode: "manual", gpuLayers: 12, nCpuMoe: 7, splitRatio: [3, 1] };
  const { gpuMemoryMode, gpuLayers, nCpuMoe, splitRatio } = knobs(store, DEFAULT_GPU_PLACEMENT);
  assert.deepEqual(
    { gpuMemoryMode, gpuLayers, nCpuMoe, splitRatio },
    { gpuMemoryMode: "auto", gpuLayers: -1, nCpuMoe: 0, splitRatio: null },
  );
});

test("a compare pane sends its own saved split, not the loaded model's", () => {
  const start = COMPOSER.indexOf("const effectiveTensorSplit =");
  const block = COMPOSER.slice(start, COMPOSER.indexOf("const effectiveCustomContextLength", start));
  const split = new Function(
    "ownConfig",
    "compareLoadKnobs",
    "reconcileTensorSplit",
    "effectiveSelectedGpuIds",
    `${block}\nreturn effectiveTensorSplit;`,
  );
  const own = { tensorSplit: [3, 1], selectedGpuIds: [0, 1] };
  assert.deepEqual(split(own, { splitRatio: null }, reconcileTensorSplit, [0, 1]), [3, 1]);
  assert.deepEqual(split(own, { splitRatio: [1, 1] }, reconcileTensorSplit, [0, 1]), [3, 1]);
  assert.equal(split(own, { splitRatio: [1, 1] }, reconcileTensorSplit, [0]), null);
  assert.equal(split({}, { splitRatio: null }, reconcileTensorSplit, null), null);
  assert.match(COMPOSER, /tensor_split: effectiveTensorSplit \?\? undefined,/);
});

test("the panel resolves the same absence the same way", () => {
  assert.match(
    CONFIG_PAGE,
    /const runtimeGpuMemoryMode = runtimeConfig\.gpuMemoryMode \?\? "auto";/,
  );
});

test("the estimate request sends the resolved mode, not the raw record", () => {
  assert.match(CONFIG_PAGE, /gpuMemoryMode: runtimeGpuMemoryMode,/);
  assert.doesNotMatch(
    CONFIG_PAGE,
    /gpuMemoryMode: runtimeConfig\.gpuMemoryMode \?\? null,/,
  );
});

test("the verdict drawn from the mode reads the resolved one too", () => {
  assert.match(CONFIG_PAGE, /runtimeGpuMemoryMode !== "manual" \|\|/);
});

test("the budget fraction starts at the loader's default, not a full card", () => {
  assert.match(
    CONFIG_PAGE,
    /const \[memoryVramBudgetFraction, setMemoryVramBudgetFraction\] =\s*\n?\s*useState\(DEFAULT_VRAM_FRACTION\);/,
  );
});

test("that default is the fraction the backend actually applies", () => {
  const declared = BUDGET_SETTINGS.match(/^VRAM_FRACTION_DEFAULT = ([0-9.]+)$/m);
  assert.ok(declared, "backend no longer declares VRAM_FRACTION_DEFAULT");
  assert.equal(Number(declared[1]), DEFAULT_VRAM_FRACTION);
});
