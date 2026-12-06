// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();

const { pinKey, usePinnedModelsStore } = await import(
  "../src/features/model-picker/components/model-selector/pinned-models.ts"
);

const Q4 = "/exports/run/model.Q4_K_M.gguf";
const Q8 = "/exports/run/model.Q8_0.gguf";

// The helper imports the chat API through the app alias, so run its body against a fake listing.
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
const source = readSrc(
  "features/model-picker/components/model-selector/repin-exported-gguf.ts",
);
const body = source.slice(source.indexOf("export async function"));
const repinExportedGgufAfterDelete: (
  oldId: string,
  quant?: string,
) => Promise<void> = new Function(
  "listLoras",
  "pinKey",
  "usePinnedModelsStore",
  `${
    ts.transpileModule(body.replace("export ", ""), {
      compilerOptions: { target: ts.ScriptTarget.ES2020 },
    }).outputText
  }; return repinExportedGgufAfterDelete;`,
)(listLoras, pinKey, usePinnedModelsStore);

const pinned = () => usePinnedModelsStore.getState().pinned;

test("deleting a favorited exported GGUF quant drops that quant's favorite", async () => {
  usePinnedModelsStore.setState({ pinned: [`${Q4}::Q8_0`, "other/repo"] });
  onDisk = [Q4];
  await repinExportedGgufAfterDelete(Q4, "q8_0");
  assert.deepEqual(pinned(), ["other/repo"]);
});

test("the remaining favorites follow the export to its surviving file", async () => {
  usePinnedModelsStore.setState({
    pinned: [Q8, `${Q8}::Q4_K_M`, `${Q8}::Q8_0`, "other/repo"],
  });
  onDisk = [Q4];
  await repinExportedGgufAfterDelete(Q8, "Q8_0");
  assert.deepEqual(pinned(), [Q4, `${Q4}::Q4_K_M`, "other/repo"]);
});

test("deleting the last quant drops every favorite of the export", async () => {
  usePinnedModelsStore.setState({ pinned: [Q4, `${Q4}::Q8_0`, "other/repo"] });
  onDisk = [];
  await repinExportedGgufAfterDelete(Q4, "Q4_K_M");
  assert.deepEqual(pinned(), ["other/repo"]);
});

test("a failed listing drops the export's favorites instead of stranding them", async (t) => {
  usePinnedModelsStore.setState({ pinned: [`${Q8}::Q4_K_M`, "other/repo"] });
  listingFails = true;
  t.after(() => {
    listingFails = false;
  });
  await repinExportedGgufAfterDelete(Q8, "Q8_0");
  assert.deepEqual(pinned(), ["other/repo"]);
});
