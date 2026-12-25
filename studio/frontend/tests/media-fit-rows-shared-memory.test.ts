// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { curatedPickerFit } from "../src/features/model-picker/components/model-selector/media-picker-fit.ts";
import {
  IMAGE_CATALOG,
  VIDEO_CATALOG,
  curatedRowLabelFor,
  videoRecommendedTierFor,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";

const H3 = "MiniMaxAI/MiniMax-H3";
const H3_IMAGE = "MiniMaxAI/MiniMax-H3-Image";
// What /api/system reports on a Ryzen AI Max (media_fit_rows.py).
const EXTRA = normalizeReportedOffloadFitTiers({
  "minimaxai/minimax-h3": [
    { gpu_gb: 32, system_ram_gb: 48, requires_quantised_streaming: true },
    { gpu_gb: 72, system_ram_gb: 0, requires_quantised_streaming: false, shared_memory: true },
  ],
  "minimaxai/minimax-h3-image": [
    { gpu_gb: 72, system_ram_gb: 0, requires_quantised_streaming: false, shared_memory: true },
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
/** One verdict for the clip and the image model, which share their rows. */
const status = (b: ReturnType<typeof budget>) => {
  const video = curatedPickerFit(H3, VIDEO_CATALOG, b)?.status;
  assert.equal(curatedPickerFit(H3_IMAGE, IMAGE_CATALOG, b)?.status, video);
  return video;
};

test("a Ryzen AI Max with 128 GB is offered the MiniMax-H3 rows it was run on", () => {
  assert.equal(status(budget(76.8)), null); // Windows
  assert.equal(status(budget(76.1)), null); // Windows, 1.1 GB more kept by the firmware
  assert.equal(status(budget(108)), null); // Linux
});

test("the full rows are Fast and lead, the GGUF rows are Slow and trail", () => {
  const label = (id: string, catalog: typeof VIDEO_CATALOG) => curatedRowLabelFor(id, catalog, "accelerated")?.name;
  assert.equal(label(H3, VIDEO_CATALOG), "MiniMax H3 (Fast)");
  assert.equal(label("unsloth/MiniMax-H3-GGUF", VIDEO_CATALOG), "MiniMax-H3-GGUF (Slow)");
  assert.equal(label("unsloth/MiniMax-H3-Image-GGUF", IMAGE_CATALOG), "MiniMax-H3-Image-GGUF (Slow)");
  const tier = videoRecommendedTierFor(VIDEO_CATALOG, "accelerated");
  assert.equal(tier?.({ id: H3 }), "lead");
  assert.equal(tier?.({ id: "unsloth/MiniMax-H3-GGUF", isGguf: true }), "trail");
});

test("less shared memory, a card of its own or an unmeasured chip still says no", () => {
  assert.equal(status(budget(71.7)), "exceeds"); // the most Windows gives on a 96 GB PC
  assert.equal(status(budget(62)), "exceeds");
  assert.equal(status(budget(31)), "exceeds");
  assert.equal(status(budget(80, { hostPooledMemory: false })), "exceeds");
  assert.equal(status(budget(108, { extraOffloadFitTiers: {} })), "exceeds");
});

test("the other rows of that PC stay as they were", () => {
  const ltx = "Lightricks/LTX-2.5-Diffusers";
  assert.equal(curatedPickerFit(ltx, VIDEO_CATALOG, budget(108))?.status, "exceeds");
});
