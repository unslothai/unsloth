// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { store: storage } = installLocalStorageFake();

const { pinKey, usePinnedModelsStore } = await import(
  "../src/features/model-picker/components/model-selector/pinned-models.ts"
);

const Q4 = "/exports/run/model.Q4_K_M.gguf";
const Q8 = "/exports/run/model.Q8_0.gguf";

let onDisk: string[] = [];
let listingFails = false;
const listLoras = async () => {
  if (listingFails) throw new Error("listing failed");
  return {
    loras: onDisk.map((adapter_path) => ({
      adapter_path,
      source: "exported",
      export_type: "gguf",
    })),
  };
};
const { repinExportedGgufAfterDelete } = loadWithStubs<
  typeof import("../src/features/model-picker/components/model-selector/repin-exported-gguf.ts")
>(
  new URL("../src/features/model-picker/components/model-selector/repin-exported-gguf.ts", import.meta.url),
  {
    "@/features/chat/api/chat-api": { listLoras },
    "./pinned-models": { pinKey, usePinnedModelsStore },
  },
);

const pinned = () => usePinnedModelsStore.getState().pinned;
const setPinned = (pins: string[]) => {
  storage.set("unsloth_pinned_models", JSON.stringify(pins));
  usePinnedModelsStore.setState({ pinned: pins });
};

test("deleting a favorited exported GGUF quant drops that quant's favorite", async () => {
  setPinned([`${Q4}::Q8_0`, "other/repo"]);
  onDisk = [Q4];
  await repinExportedGgufAfterDelete(Q4, "q8_0");
  assert.deepEqual(pinned(), ["other/repo"]);
});

test("the remaining favorites follow the export to its surviving file", async () => {
  setPinned([Q8, `${Q8}::Q4_K_M`, `${Q8}::Q8_0`, "other/repo"]);
  onDisk = [Q4];
  await repinExportedGgufAfterDelete(Q8, "Q8_0");
  assert.deepEqual(pinned(), [Q4, `${Q4}::Q4_K_M`, "other/repo"]);
});

test("deleting the last quant drops every favorite of the export", async () => {
  setPinned([Q4, `${Q4}::Q8_0`, "other/repo"]);
  onDisk = ["/exports/run/checkpoint-2/other.Q8_0.gguf"];
  await repinExportedGgufAfterDelete(Q4, "Q4_K_M");
  assert.deepEqual(pinned(), ["other/repo"]);
});

test("a Windows export keeps its surviving favorite", async () => {
  const old = String.raw`C:\exports\run\model.Q8_0.gguf`;
  const next = String.raw`C:\exports\run\model.Q4_K_M.gguf`;
  setPinned([pinKey(old, "Q4_K_M")]);
  onDisk = [next];
  await repinExportedGgufAfterDelete(old, "Q8_0");
  assert.deepEqual(pinned(), [pinKey(next, "Q4_K_M")]);
});

test("a failed listing drops the export's favorites instead of stranding them", async (t) => {
  setPinned([`${Q8}::Q4_K_M`, "other/repo"]);
  listingFails = true;
  t.after(() => {
    listingFails = false;
  });
  await repinExportedGgufAfterDelete(Q8, "Q8_0");
  assert.deepEqual(pinned(), ["other/repo"]);
});
