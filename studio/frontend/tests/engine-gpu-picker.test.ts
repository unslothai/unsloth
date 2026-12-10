// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { engineGpusPickable } from "../src/lib/managed-engine.ts";

test("GGUF engine GPU switches hide only when llama.cpp itself is a Vulkan build", () => {
  // device_backend is torch's; the GGUF picks are checked against llama.cpp's inference_gpu.
  const rocmTorchVulkanLlama = { device_backend: "rocm", inference_gpu: { backend: "vulkan" } };
  const rocm = { device_backend: "rocm", inference_gpu: { backend: "rocm" } };
  assert.equal(engineGpusPickable(true, rocmTorchVulkanLlama), false);
  assert.equal(engineGpusPickable(true, rocm), true);
  assert.equal(engineGpusPickable(true, {}), true);
  // A non-GGUF engine model is not checked against llama.cpp's cards.
  assert.equal(engineGpusPickable(false, rocmTorchVulkanLlama), true);
});
