// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { dropoutKey, dropoutTime, shownDropouts } from "../src/components/gpu-dropout-times.ts";

const drop = { name: "NVIDIA GeForce RTX 3060", pci_id: "00000000:0B:00.0", lost_at: 1_000, returned_at: null };

test("a dismissed drop stays hidden when the card returns, and the next drop shows", () => {
  const dismissed = [dropoutKey(drop)];
  assert.deepEqual(shownDropouts([drop], []), [drop]);
  assert.deepEqual(shownDropouts([{ ...drop, returned_at: 1_100 }], dismissed), []);
  assert.equal(shownDropouts([{ ...drop, lost_at: 2_000 }], dismissed).length, 1);
  assert.deepEqual(shownDropouts(undefined, dismissed), []);
});

test("a drop from another day carries its date", () => {
  const at = new Date(2026, 11, 26, 3, 12);
  const seconds = at.getTime() / 1000;
  assert.doesNotMatch(dropoutTime(seconds, "en", new Date(2026, 11, 26, 14, 0)), /26/);
  assert.match(dropoutTime(seconds, "ja", new Date(2026, 11, 27, 1, 0)), /12月26日/);
});

test("a lost card does not hide the ones PyTorch cannot use from the Monitor page", () => {
  const page = readFileSync(new URL("../src/features/monitor/monitor-page.tsx", import.meta.url), "utf8");
  assert.match(page, /dropouts\.length === 0 \|\| unusableGpuNames\(system\)\.length > 0/);
});
