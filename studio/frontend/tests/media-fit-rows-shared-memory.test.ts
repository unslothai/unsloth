// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { curatedPickerFit } from "../src/features/model-picker/components/model-selector/media-picker-fit.ts";
import {
  IMAGE_CATALOG,
  VIDEO_CATALOG,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";

const H3 = "MiniMaxAI/MiniMax-H3";
// What /api/system reports on a Ryzen AI Max (media_fit_rows.py).
const EXTRA = normalizeReportedOffloadFitTiers({
  "minimaxai/minimax-h3": [
    { gpu_gb: 32, system_ram_gb: 48, requires_quantised_streaming: true },
    { gpu_gb: 76, system_ram_gb: 0, requires_quantised_streaming: false, shared_memory: true },
  ],
});
const budget = (gpuGb: number, more = {}) => ({
  gpuGb,
  systemRamGb: 10,
  denseQuantSchemes: [],
  quantisedStreaming: false,
  hostPooledMemory: true,
  extraOffloadFitTiers: EXTRA,
  ...more,
});
const status = (b: ReturnType<typeof budget>) => curatedPickerFit(H3, VIDEO_CATALOG, b)?.status;

test("a Ryzen AI Max with 128 GB is offered the MiniMax-H3 row it was run on", () => {
  assert.equal(status(budget(76.8)), null); // Windows
  assert.equal(status(budget(108)), null); // Linux
});

test("less shared memory, a card of its own or an unmeasured chip still says no", () => {
  assert.equal(status(budget(62)), "exceeds");
  assert.equal(status(budget(31)), "exceeds");
  assert.equal(status(budget(80, { hostPooledMemory: false })), "exceeds");
  assert.equal(status(budget(108, { extraOffloadFitTiers: {} })), "exceeds");
});

test("the other rows of that PC stay as they were", () => {
  for (const [id, catalog] of [
    ["MiniMaxAI/MiniMax-H3-Image", IMAGE_CATALOG],
    ["Lightricks/LTX-2.5-Diffusers", VIDEO_CATALOG],
  ] as const) {
    assert.equal(curatedPickerFit(id, catalog, budget(108))?.status, "exceeds", id);
  }
});
