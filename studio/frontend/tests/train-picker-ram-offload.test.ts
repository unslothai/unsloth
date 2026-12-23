// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The training picker calls a model OOM only when the GPU and system RAM together cannot hold it:
// Offload layers (Auto by default) keeps the layers that do not fit in system RAM.

import assert from "node:assert/strict";
import test from "node:test";

import { buildModelVramMap } from "../src/lib/vram.ts";

const GPU = { available: true, memoryTotalGb: 8 };
const MODELS = [
  { id: "small", totalParams: 1e9 },
  { id: "8b", totalParams: 8.2e9 },
  { id: "70b", totalParams: 70e9 },
];
const statuses = (...args: Parameters<typeof buildModelVramMap> extends [unknown, ...infer R] ? R : never) =>
  [...buildModelVramMap(MODELS, ...args).values()].map((entry) => entry.status);

test("a model past the card reads as offloading while system RAM has room", () => {
  assert.deepEqual(statuses("qlora", GPU, 32), ["fits", "offload", "exceeds"]);
  assert.deepEqual(statuses("qlora", GPU, 64), ["fits", "offload", "offload"]);
});

test("without layer offloading it stays over the card", () => {
  assert.deepEqual(statuses("qlora", GPU), ["fits", "exceeds", "exceeds"]);
  assert.deepEqual(statuses("full", GPU, 0), ["fits", "exceeds", "exceeds"]);
});

test("no GPU keeps no verdict", () => {
  assert.deepEqual(statuses("qlora", { available: false, memoryTotalGb: 0 }, 32), [null, null, null]);
});
