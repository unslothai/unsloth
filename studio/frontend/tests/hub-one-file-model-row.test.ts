// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { buildLocalInventoryRows } = await import("../src/features/hub/inventory/view-models.ts");
const { inventoryItemSize } = await import("../src/features/hub/catalog/inventory-sort.ts");
const { partialSetFromRows } = await import("../src/features/hub/inventory/inventory-dedupe.ts");
const { buildDiscoverRows, discoveryInventorySignature } = await import(
  "../src/features/hub/lib/view-models.ts"
);
const LTX = "Lightricks/LTX-2.3";
const single = (extra: object) => ({
  id: LTX,
  model_id: LTX,
  inventory_id: `hf_cache:unknown:${LTX}`,
  display_name: "LTX-2.3",
  path: "/hub/models--Lightricks--LTX-2.3",
  source: "hf_cache" as const,
  size_bytes: 46e9,
  model_format: "unknown" as const,
  partial: true,
  ...extra,
});
const ready = single({ total_size_bytes: 61.4e9, elsewhere_size_bytes: 15.3e9, one_file_ready: true });

test("a model that is one file is as large as all it loads, and is not marked as unfinished", () => {
  const marks = (model: ReturnType<typeof single>) => {
    const [found] = buildLocalInventoryRows([model]);
    const [shown] = buildDiscoverRows([{ id: LTX, isGguf: false } as never], [], [found]);
    return {
      size: inventoryItemSize({ variant: "local", row: found }),
      elsewhere: found.elsewhereBytes,
      partial: partialSetFromRows([found], (item) => item.repoId).size > 0,
      discover: shown.isPartialOnDevice,
      signature: discoveryInventorySignature([], [found]).at(-1),
    };
  };
  assert.deepEqual(marks(ready), { size: 61.4e9, elsewhere: 15.3e9, partial: false, discover: false, signature: "c" });
  assert.deepEqual(marks(single({})), { size: 46e9, elsewhere: undefined, partial: true, discover: true, signature: "p" });
});

test("a ready one-file model stands above an unfinished download", () => {
  const torn = { ...single({}), id: "org/A", model_id: "org/A", inventory_id: "a", display_name: "A" };
  assert.deepEqual(buildLocalInventoryRows([torn, ready]).map((item) => item.repoId), [LTX, "org/A"]);
});

test("the list and the card of such a model show its full size", () => {
  const rows = readSrc("features/hub/catalog/models-catalog-rows.tsx");
  assert.match(rows, /row\.kind === "cache" \|\| \(row\.totalBytes && row\.repoId\) \?/);
  const view = readSrc("features/hub/hooks/use-selected-model-view.ts");
  assert.match(view, /cachedTotalBytes: \(selectedCachedRow \?\? selectedLocalRow\)\?\.totalBytes/);
  assert.match(view, /cachedTotalBytes: selectedLocalRow\.totalBytes/);
});
