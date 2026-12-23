// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The training picker calls a model OOM only when the GPU and system RAM together cannot hold it:
// Offload layers (Auto by default) keeps the layers that do not fit in system RAM.

import assert from "node:assert/strict";
import test from "node:test";

import { buildModelVramMap } from "../src/lib/vram.ts";
import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const { isTextDiffusionLm } = await import("../src/features/hub/lib/model-capabilities.ts");
const { autoOffloads } = await import("../src/features/training/api/mappers.ts");

const GPU = { available: true, memoryTotalGb: 8 };
const statuses = (offloadRamGb?: number, gpu = GPU) =>
  [
    ...buildModelVramMap(
      [
        { id: "small", totalParams: 1e9, offloadRamGb },
        { id: "8b", totalParams: 8.2e9, offloadRamGb },
        { id: "70b", totalParams: 70e9, offloadRamGb },
      ],
      "qlora",
      gpu,
    ).values(),
  ].map((entry) => entry.status);

test("a model past the card reads as offloading while system RAM has room", () => {
  assert.deepEqual(statuses(32), ["fits", "offload", "exceeds"]);
  assert.deepEqual(statuses(64), ["fits", "offload", "offload"]);
});

test("without layer offloading it stays over the card", () => {
  assert.deepEqual(statuses(), ["fits", "exceeds", "exceeds"]);
  assert.deepEqual(statuses(0), ["fits", "exceeds", "exceeds"]);
});

test("no GPU keeps no verdict", () => {
  assert.deepEqual(statuses(32, { available: false, memoryTotalGb: 0 }), [null, null, null]);
});

test("each row is judged by its own model type", () => {
  const config = { trainingMethod: "qlora", gradientCheckpointing: "unsloth", offloadLayers: "auto" } as const;
  const host = (device_backend: string, unified_memory = false) =>
    ({ status: "ready", device_backend, gpu: { devices: [{ unified_memory }] } }) as never;
  const cuda = host("cuda");

  assert.equal(autoOffloads(config, {}, cuda), true);
  assert.equal(autoOffloads(config, { isVision: true }, cuda), true);
  assert.equal(autoOffloads(config, { isVision: true, isAudio: true }, cuda), true);
  assert.equal(autoOffloads(config, { isAudio: true }, cuda), false);
  assert.equal(autoOffloads(config, { isEmbedding: true }, cuda), false);
  assert.equal(autoOffloads(config, { isDecision: true }, cuda), false);

  for (const off of [{ offloadLayers: 0 }, { offloadLayers: 8 }, { trainingMethod: "full" }, { gradientCheckpointing: "none" }] as const) {
    assert.equal(autoOffloads({ ...config, ...off }, {}, cuda), false);
  }
  assert.equal(autoOffloads(config, {}, host("mlx")), false);
  assert.equal(autoOffloads(config, {}, host("rocm", true)), false);
});

test("text-diffusion models, whose loader cannot offload, are told apart by id or tag", () => {
  assert.equal(isTextDiffusionLm("GSAI-ML/LLaDA-8B-Instruct"), true);
  assert.equal(isTextDiffusionLm("me/finetune", ["Dream"]), true);
  assert.equal(isTextDiffusionLm("unsloth/gemma-4-E4B-it", ["gemma4"]), false);
  assert.equal(isTextDiffusionLm("unsloth/Qwen3.5-9B"), false);
});
