// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { engineGpusPickable } from "../src/lib/managed-engine.ts";

test("GGUF engine GPU switches hide when llama.cpp is a Vulkan or CPU-only build", () => {
  // device_backend is torch's; the GGUF picks are checked against llama.cpp's inference_gpu.
  const rocmTorchVulkanLlama = { device_backend: "rocm", inference_gpu: { backend: "vulkan" } };
  const rocm = { device_backend: "rocm", inference_gpu: { backend: "rocm" } };
  assert.equal(engineGpusPickable(true, rocmTorchVulkanLlama), false);
  assert.equal(engineGpusPickable(true, rocm), true);
  assert.equal(engineGpusPickable(true, {}), true);
  // A CPU-only llama.cpp on a CUDA host pins no GGUF GPU, so a pick would be cleared.
  const cpuOnlyLlama = { gpu: { gguf_gpu_ids_supported: false }, inference_gpu: { backend: "cuda" } };
  assert.equal(engineGpusPickable(true, cpuOnlyLlama), false);
  assert.equal(engineGpusPickable(false, cpuOnlyLlama), true);
  assert.equal(engineGpusPickable(false, rocmTorchVulkanLlama), true);
});
