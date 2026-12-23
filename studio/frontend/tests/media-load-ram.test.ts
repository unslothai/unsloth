// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { curatedPickerFit } from "../src/features/model-picker/components/model-selector/media-picker-fit.ts";
import { IMAGE_CATALOG } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import {
  loadScopedGpu,
  withMediaLoadRam,
} from "../src/features/model-picker/components/model-selector/recommended-fit.ts";

const gpu = (freed?: number) => ({
  available: true,
  memoryTotalGb: 12,
  maxDeviceMemoryGb: 12,
  loadDeviceMemoryGb: 12,
  systemRamAvailableGb: 10,
  systemRamAvailableHostGb: 10,
  mediaLoadFreesGb: freed,
});
const verdict = (info: ReturnType<typeof gpu>) => {
  const row = loadScopedGpu(withMediaLoadRam(info), true);
  return curatedPickerFit("unsloth/Z-Image-Turbo", IMAGE_CATALOG, {
    gpuGb: row.memoryTotalGb,
    systemRamGb: row.systemRamAvailableGb,
  })?.status;
};

test("an image row counts the RAM of the chat model its load unloads", () => {
  assert.equal(verdict(gpu(0)), "exceeds");
  assert.equal(verdict(gpu(20)), "offload");
});

test("an older backend that does not report it changes nothing", () => {
  const info = gpu(undefined);
  assert.equal(withMediaLoadRam(info), info);
});

test("asking twice adds it once", () => {
  const once = withMediaLoadRam(gpu(20));
  assert.equal(once.systemRamAvailableGb, 30);
  assert.equal(withMediaLoadRam(once).systemRamAvailableGb, 30);
});
