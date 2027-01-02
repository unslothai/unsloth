// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as selection from "../src/hooks/gpu-selection.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { steadyGpuChoices } = loadWithStubs<{ steadyGpuChoices: (held: object[], devices: object[]) => object[] }>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  { react: {}, "@/lib/media-offers": {}, "@/lib/dense-quant-schemes": {}, "@/lib/offload-fit-tiers": {}, "./gpu-selection": selection, "./gpu-vram": {}, "./use-system": {}, "../components/monitor-cards": {} },
);
const card = (index: number, memoryFreeGb: number) => ({
  index,
  indexKind: "physical",
  name: `RTX ${index}`,
  memoryTotalGb: 16,
  memoryFreeGb,
  diffusionPinnable: true,
});

test("free memory that moves does not ask for every size in the open model list again", () => {
  const none: object[] = [];
  assert.equal(steadyGpuChoices(none, [card(0, 14)]), none, "one card is no choice");
  assert.equal(steadyGpuChoices(none, [card(0, 13)]), none);
  const two = steadyGpuChoices(none, [card(0, 14), card(1, 14)]);
  assert.equal(two.length, 2);
  assert.equal(steadyGpuChoices(two, [card(0, 9), card(1, 3)]), two);
  assert.notEqual(steadyGpuChoices(two, [card(0, 9), card(2, 3)]), two, "another card is another choice");
  assert.deepEqual(steadyGpuChoices(two, [card(0, 9)]), []);
});

test("the sizes of an open model stay while they are asked again", () => {
  const picker = readSrc("features/model-picker/components/model-selector/pickers.tsx");
  assert.match(picker, /if \(sizedRepo\.current !== repoId\) \{\s+sizedRepo\.current = repoId;\s+setCompanionBytesByKey\(new Map\(\)\);/);
  assert.match(picker, /\}, \[\s+checkpointIsLocal,\s+footprintFiles,\s+isLocalPath,/, "the same files are not asked for again");
});
