// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The onboarding card read torch only, so a CPU-torch host chatting on a Vulkan llama.cpp said "No GPU found".

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  type InferenceGpu,
  type TorchHardware,
  onboardingAccelerator,
} from "../src/features/onboarding/lib/accelerator.ts";

const NO_TORCH_GPU: TorchHardware = { gpuName: null, vramTotalGb: null, gpus: [] };
const NO_INFERENCE_GPU: InferenceGpu = {
  available: false,
  name: "",
  dedicatedMemoryTotalGb: 0,
  deviceCount: 0,
  unifiedMemory: false,
};
const RADV_9060_XT: InferenceGpu = {
  available: true,
  name: "AMD Radeon Graphics (RADV GFX1200)",
  dedicatedMemoryTotalGb: 15.92,
  deviceCount: 1,
  unifiedMemory: false,
};

test("a CPU-torch host with a Vulkan GPU shows that GPU", () => {
  assert.deepEqual(onboardingAccelerator(NO_TORCH_GPU, RADV_9060_XT, false), {
    gpuName: "AMD Radeon Graphics (RADV GFX1200)",
    gpuCount: 1,
    vramGb: 15.92,
    unifiedMemory: false,
  });
});

test("torch's GPU wins when torch has one", () => {
  const cuda: TorchHardware = {
    gpuName: "NVIDIA L4",
    vramTotalGb: 22.5,
    gpus: [{ name: "NVIDIA L4", vramTotalGb: 22.5 }],
  };
  assert.deepEqual(onboardingAccelerator(cuda, RADV_9060_XT, false), {
    gpuName: "NVIDIA L4",
    gpuCount: 1,
    vramGb: 22.5,
    unifiedMemory: false,
  });
});

test("no GPU anywhere stays CPU only", () => {
  assert.equal(
    onboardingAccelerator(NO_TORCH_GPU, NO_INFERENCE_GPU, false).gpuName,
    null,
  );
});

test("a GPU llama.cpp cannot run on is not the accelerator", () => {
  const noKernels: InferenceGpu = { ...RADV_9060_XT, deviceCount: 0 };
  assert.equal(onboardingAccelerator(NO_TORCH_GPU, noKernels, false).gpuName, null);
});

test("Apple Silicon keeps the Metal label", () => {
  const summary = onboardingAccelerator(NO_TORCH_GPU, RADV_9060_XT, true);
  assert.equal(summary.gpuName, null);
  assert.equal(summary.unifiedMemory, true);
});

test("a Vulkan iGPU reports no VRAM, since its budget is system RAM", () => {
  const vega: InferenceGpu = {
    ...RADV_9060_XT,
    name: "AMD Radeon Graphics (RADV RENOIR)",
    dedicatedMemoryTotalGb: 0,
  };
  const summary = onboardingAccelerator(NO_TORCH_GPU, vega, false);
  assert.equal(summary.gpuName, "AMD Radeon Graphics (RADV RENOIR)");
  assert.equal(summary.vramGb, null);
});

test("the device summary hook reads the inference inventory", () => {
  const hook = readFileSync(
    new URL("../src/features/onboarding/use-device-summary.ts", import.meta.url),
    "utf8",
  );
  assert.match(hook, /useInferenceGpuInfo\(\)/);
  assert.match(hook, /onboardingAccelerator\(hardware, inference, appleSilicon\)/);
});
