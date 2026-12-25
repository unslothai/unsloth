// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { curatedPickerFit } from "../src/features/model-picker/components/model-selector/media-picker-fit.ts";
import {
  AUDIO_CATALOG,
  IMAGE_CATALOG,
  VIDEO_CATALOG,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";

const H3_IMAGE = "MiniMaxAI/MiniMax-H3-Image";
const LTX = "Lightricks/LTX-2.5-Diffusers";
const TURBO = "Qwen/Qwen-Image-2.1-Turbo";
const row = (gpu_gb: number, system_ram_gb: number, requires_quantised_streaming = false) => ({
  gpu_gb,
  system_ram_gb,
  requires_quantised_streaming,
  requires_dense_quant: true,
});
// What /api/system reports on NVIDIA under Linux (media_fit_rows.py).
const EXTRA = normalizeReportedOffloadFitTiers({
  "minimaxai/minimax-h3-image": [row(11.5, 28), row(15.5, 24)],
  "qwen/qwen-image-2.1-turbo": [row(11.5, 10)],
  "lightricks/ltx-2.5-diffusers": [row(22, 50, true)],
  "minimaxai/minimax-h3": [{ gpu_gb: 22, system_ram_gb: 26, requires_quantised_streaming: true }],
});
// GiB as nvidia-smi's MiB total becomes them.
const budget = (mib: number, systemRamGb: number, more = {}) => ({
  gpuGb: Math.round((mib / 1024) * 100) / 100,
  systemRamGb,
  denseQuantSchemes: ["int8", "fp8"],
  quantisedStreaming: true,
  extraOffloadFitTiers: EXTRA,
  ...more,
});

test("MiniMax-H3-Image is offered on the cards it was run on, with the RAM it needs", () => {
  for (const [name, mib, ram, needs] of [
    ["RTX 3060", 12288, 28, 28],
    ["RTX 5070", 12227, 40, 28],
    ["RTX 4060 Ti", 16380, 27, 24],
    ["RTX 5060 Ti", 16311, 24, 24],
    ["RTX 4090", 24564, 24, 24],
  ] as const) {
    const fit = curatedPickerFit(H3_IMAGE, IMAGE_CATALOG, budget(mib, ram));
    assert.equal(fit?.status, "offload", name);
    assert.equal(fit && "ramGb" in fit ? fit.ramGb : undefined, needs, name);
  }
});

test("MiniMax-H3-Image still says no where it was never run or is refused", () => {
  for (const [name, b] of [
    ["6 GB card", budget(6144, 64)],
    ["8 GB card", budget(8192, 64)],
    ["12 GB card, 27 GB of free RAM", budget(12288, 27)],
    ["16 GB card, 12 GB of free RAM", budget(16380, 12)],
    ["no int8", budget(16380, 64, { denseQuantSchemes: [] })],
    ["shared memory", budget(16380, 64, { hostPooledMemory: true })],
    ["no rows reported (Windows, WSL2)", budget(16380, 64, { extraOffloadFitTiers: {} })],
  ] as const) {
    assert.equal(curatedPickerFit(H3_IMAGE, IMAGE_CATALOG, b)?.status, "exceeds", name);
  }
});

test("a Radeon row does not ask for the NVIDIA scheme list", () => {
  const host = (repo: string, gpu_gb: number, system_ram_gb: number) => ({
    denseQuantSchemes: [],
    quantisedStreaming: false,
    extraOffloadFitTiers: normalizeReportedOffloadFitTiers({
      [repo.toLowerCase()]: [{ ...row(gpu_gb, system_ram_gb), requires_dense_quant: false }],
    }),
  });
  for (const [id, mib, ram, extra] of [
    [H3_IMAGE, 16304, 28, host(H3_IMAGE, 15.5, 27)],
    [TURBO, 16304, 28, host(TURBO, 15.5, 27)],
    [H3_IMAGE, 32624, 58, host(H3_IMAGE, 31, 29)],
  ] as const) {
    assert.equal(curatedPickerFit(id, IMAGE_CATALOG, budget(mib, ram, extra))?.status, "offload", id);
    assert.equal(curatedPickerFit(id, IMAGE_CATALOG, budget(mib, 12, extra))?.fits, false, id);
  }
  const ltx = host(LTX, 31, 110);
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(32624, 115, ltx))?.fits, true);
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(32624, 58, ltx))?.fits, false);
});

test("LTX-2.5 is offered on 24 GB cards in a 64 GB PC", () => {
  for (const mib of [24564, 24576, 23034]) {
    assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(mib, 54))?.fits, true);
  }
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(16380, 110))?.fits, false);
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(24564, 40))?.fits, false);
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(24564, 54, { quantisedStreaming: false }))?.fits, false);
});

test("a reported row also widens a model the catalog has no tiers for", () => {
  assert.equal(curatedPickerFit(TURBO, IMAGE_CATALOG, budget(12288, 11))?.status, "offload");
  assert.equal(curatedPickerFit(TURBO, IMAGE_CATALOG, budget(12288, 9))?.fits, false);
  assert.equal(curatedPickerFit(TURBO, IMAGE_CATALOG, budget(8192, 11))?.fits, false);
  assert.equal(curatedPickerFit(TURBO, IMAGE_CATALOG, budget(12288, 11, { hostPooledMemory: true }))?.fits, false);
});

test("a card a hair under its nominal size meets that size", () => {
  const none = { extraOffloadFitTiers: {} };
  assert.equal(curatedPickerFit("MiniMaxAI/MiniMax-Music3", AUDIO_CATALOG, budget(24564, 32))?.fits, true);
  assert.equal(curatedPickerFit("MiniMaxAI/MiniMax-Music3", AUDIO_CATALOG, budget(23034, 32))?.fits, false);
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(24564, 80, none))?.fits, true);
  assert.equal(curatedPickerFit(LTX, VIDEO_CATALOG, budget(49140, 50, none))?.fits, true);
});

test("no row is called too large before the backend has looked at the card", () => {
  const H3 = "MiniMaxAI/MiniMax-H3";
  const waiting = { denseQuantSchemes: [], quantisedStreaming: false, mediaCapabilitiesPending: true };
  for (const [id, catalog] of [
    [H3, VIDEO_CATALOG],
    [LTX, VIDEO_CATALOG],
    [H3_IMAGE, IMAGE_CATALOG],
  ] as const) {
    const rtx4090 = curatedPickerFit(id, catalog, budget(24564, 250, waiting));
    assert.equal(rtx4090?.status, null, id);
    assert.equal(rtx4090?.fits, true, id);
    // The answer decides, either way.
    assert.equal(curatedPickerFit(id, catalog, budget(24564, 250))?.status, "offload", id);
    const no = { ...waiting, mediaCapabilitiesPending: false };
    assert.equal(curatedPickerFit(id, catalog, budget(24564, 250, no))?.status, "exceeds", id);
    // No answer makes these fit, so they say so at once.
    assert.equal(curatedPickerFit(id, catalog, budget(6144, 250, waiting))?.status, "exceeds", id);
    assert.equal(curatedPickerFit(id, catalog, budget(24564, 12, waiting))?.status, "exceeds", id);
  }
  // Sized by its bf16 files until then, though the INT8 ones it loads fit the card.
  const klein = "black-forest-labs/flux-3-image-klein";
  assert.equal(curatedPickerFit(klein, IMAGE_CATALOG, budget(24564, 4, waiting))?.status, null);
  // A verdict that does not depend on the answer stays.
  assert.equal(curatedPickerFit("Lightricks/LTX-2.3", VIDEO_CATALOG, budget(24564, 250, waiting))?.status, "offload");
});
