// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const { buildCachedInventoryRow } = await import("../src/features/hub/inventory/view-models.ts");
const { inventoryItemSize } = await import("../src/features/hub/catalog/inventory-sort.ts");

const row = (extra: object) =>
  buildCachedInventoryRow({ repo_id: "unsloth/Qwen-Image-2.1", size_bytes: 16e6, ...extra }, "safetensors");

test("a model is as large as all its files here, while Delete takes its own repository", () => {
  const elsewhere = row({ total_size_bytes: 17.3e9, elsewhere_size_bytes: 17.284e9 });
  assert.deepEqual([elsewhere.bytes, elsewhere.totalBytes, elsewhere.elsewhereBytes], [16e6, 17.3e9, 17.284e9]);
  assert.equal(inventoryItemSize({ variant: "cached", row: elsewhere }), 17.3e9);
  for (const plain of [row({}), row({ total_size_bytes: null })]) {
    assert.equal(inventoryItemSize({ variant: "cached", row: plain }), 16e6);
  }
});

test("the model lists get the total and ask for no download plan of a model on this PC", () => {
  const inventory = readSrc("features/model-picker/inventory/use-chat-picker-inventory.ts");
  assert.equal(inventory.match(/total_size_bytes: row\.totalBytes/g)?.length, 2);
  assert.match(
    readSrc("features/model-picker/components/model-selector/pickers.tsx"),
    /if \(!resolveDownloadFootprint \|\| !open\) return null;\s*if \(section !== "recommended"\) return null;/,
  );
});
