// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Optimizer state offload and background checkpoint saves reach /api/train/start only where the
// controls show: offload on a CUDA / ROCm card with its own VRAM, background saves when checkpoints
// are saved on a host that runs Unsloth's Trainer hooks.

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { DEFAULT_HYPERPARAMS } = await import("../src/config/training.ts");

const CONFIG: TrainingConfigState = {
  ...initialTrainingConfigState,
  modelType: "text",
  selectedModel: "unsloth/Qwen3-0.6B",
  trainingMethod: "full",
  saveSteps: 50,
  offloadOptimizerState: true,
  asyncCheckpoint: true,
};

type System = Parameters<typeof buildTrainingStartPayload>[2];

function system(device_backend: string, unified_memory = false): System {
  return {
    status: "ready",
    device_backend,
    gpu: { devices: device_backend === "cpu" ? [] : [{ index: 0, unified_memory }] },
  } as unknown as System;
}

function sent(config: Partial<TrainingConfigState>, sys: System = system("cuda"), cpuHost = false) {
  const payload = buildTrainingStartPayload({ ...CONFIG, ...config }, null, sys, cpuHost);
  return { offload: payload.offload_optimizer_state, async: payload.async_checkpoint };
}

test("both are off by default", () => {
  assert.equal(DEFAULT_HYPERPARAMS.offloadOptimizerState, false);
  assert.equal(DEFAULT_HYPERPARAMS.asyncCheckpoint, false);
  assert.deepEqual(
    sent({ offloadOptimizerState: false, asyncCheckpoint: false }),
    { offload: false, async: false },
  );
});

test("a CUDA or ROCm card sends both when on", () => {
  assert.deepEqual(sent({}), { offload: true, async: true });
  assert.deepEqual(sent({}, system("rocm")), { offload: true, async: true });
  assert.deepEqual(sent({}, null), { offload: true, async: true });
});

test("background saves are not sent when no checkpoints are saved", () => {
  assert.deepEqual(sent({ saveSteps: 0 }), { offload: true, async: false });
});

test("a LoRA on a GGUF file does not send background saves", () => {
  const trainingGguf = { model: CONFIG.selectedModel } as TrainingConfigState["trainingGguf"];
  assert.deepEqual(sent({ trainingGguf }), { offload: true, async: false });
  assert.deepEqual(
    sent({ trainingGguf: { ...trainingGguf, model: "other/repo-GGUF" } as TrainingConfigState["trainingGguf"] }),
    { offload: true, async: true },
  );
});

test("MLX and CPU hosts send neither; a unified-memory APU keeps only background saves", () => {
  assert.deepEqual(sent({}, system("mlx")), { offload: false, async: false });
  assert.deepEqual(sent({}, system("cpu")), { offload: false, async: false });
  assert.deepEqual(sent({}, system("cuda"), true), { offload: true, async: false });
  assert.deepEqual(sent({}, system("cuda", true)), { offload: false, async: true });
});
