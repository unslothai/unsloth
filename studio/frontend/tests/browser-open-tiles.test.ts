// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { readFileSync } from "node:fs";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { DEFAULT_TILE_ORDER, arrangeTiles, useOpenTilesStore } = await import("../src/features/browser/open-tiles-store.ts");

test("tiles keep the default order until the reader moves one; new tiles join at the end", () => {
  assert.deepEqual(arrangeTiles(["runSettings", "plan", "side"], null), ["runSettings", "plan", "side"]);
  assert.deepEqual(arrangeTiles(["runSettings", "plan", "side", "files"], ["side", "runSettings"]), ["side", "runSettings", "plan", "files"]);
  // A placed tile this chat cannot show is skipped, not left as a gap.
  assert.deepEqual(arrangeTiles(["plan"], ["side", "plan"]), ["plan"]);
});

test("pinning, moving and resetting", () => {
  const store = useOpenTilesStore.getState();
  store.reset();
  store.setShown("plan", false);
  store.setShown("plan", false);
  assert.deepEqual(useOpenTilesStore.getState().hidden, ["plan"]);
  store.move("side", "runSettings");
  assert.deepEqual(useOpenTilesStore.getState().order?.slice(0, 2), ["side", "runSettings"]);
  store.move("runSettings", null);
  assert.equal(useOpenTilesStore.getState().order?.at(-1), "runSettings");
  assert.equal(useOpenTilesStore.getState().order?.length, DEFAULT_TILE_ORDER.length);
  store.setShown("plan", true);
  store.reset();
  assert.deepEqual(useOpenTilesStore.getState(), { ...useOpenTilesStore.getState(), order: null, hidden: [] });
});

test("the Open menu lists every tile with a pin, then Customize and Reset to default", () => {
  const src = readFileSync(new URL("../src/features/browser/surface-tab.tsx", import.meta.url), "utf8");
  assert.match(src, /\{\(tile\) => <TileMenuRow tile=\{tile\} shown=\{isShown\(tile\.id\)\} \/>\}/);
  assert.match(src, /<DropdownMenuItem onSelect=\{\(\) => setEditing\(true\)\}>/);
  assert.match(src, /onSelect=\{\(\) => useOpenTilesStore\.getState\(\)\.reset\(\)\}/);
  // Hooks of each view run in their own component, so the registry filling later never reorders hooks.
  assert.match(src, /function ViewTarget\([\s\S]*?const target = view\.useTarget\(\);/);
});
