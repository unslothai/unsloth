// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { DEFAULT_TILE_ORDER, arrangeTiles, useOpenTilesStore } = await import("../src/features/browser/open-tiles-store.ts");

test("tiles keep the default order until one is moved; new ones join at the end, missing ones leave no gap", () => {
  assert.deepEqual(arrangeTiles(["runSettings", "plan", "side"], null), ["runSettings", "plan", "side"]);
  assert.deepEqual(arrangeTiles(["runSettings", "plan", "side", "files"], ["side", "runSettings"]), ["side", "runSettings", "plan", "files"]);
  assert.deepEqual(arrangeTiles(["plan"], ["side", "plan"]), ["plan"]);
});

test("hiding, moving and resetting", () => {
  const tiles = useOpenTilesStore.getState;
  tiles().reset();
  for (let i = 0; i < 2; i++) tiles().setShown("plan", false);
  assert.deepEqual(tiles().hidden, ["plan"]);
  tiles().move("side", "runSettings");
  assert.deepEqual(tiles().order?.slice(0, 2), ["side", "runSettings"]);
  tiles().move("runSettings", null);
  assert.deepEqual([tiles().order?.at(-1), tiles().order?.length], ["runSettings", DEFAULT_TILE_ORDER.length]);
  tiles().reset();
  assert.deepEqual([tiles().order, tiles().hidden], [null, []]);
});
