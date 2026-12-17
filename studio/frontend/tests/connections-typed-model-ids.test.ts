// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createServer, type ViteDevServer } from "vite";

import { readSrc } from "./helpers/kit.ts";

type Split = { selected: string[]; manual: string[] };
let vite: ViteDevServer;
let splitSavedModelIds: (models: string[], catalog: string[], typed: string[]) => Split;
let probeModelId: (selected: string[], manualText: string, catalog: string[]) => string | null;
let uncheckModelIds: (
  selected: string[],
  manualText: string,
  drop: ReadonlySet<string>,
) => { selected: string[]; manualText: string };
let mergeReloadedModels: (
  models: string[],
  previousCatalog: string[],
  catalog: string[],
  typed?: string[],
) => string[];

before(async () => {
  vite = await createServer({
    appType: "custom",
    server: { middlewareMode: true, hmr: false },
  });
  const dialog = await vite.ssrLoadModule("/src/features/chat/chat-providers-dialog.tsx");
  splitSavedModelIds = dialog.splitSavedModelIds;
  uncheckModelIds = dialog.uncheckModelIds;
  probeModelId = dialog.probeModelId;
  const reload = await vite.ssrLoadModule("/src/features/chat/llama-cpp-auto-reload.ts");
  mergeReloadedModels = reload.mergeReloadedModels;
});

after(async () => {
  await vite.close();
});

// An endpoint that lists only loaded models: "big" was typed by hand and happened to be loaded at save.
test("a typed id stays in the manual box while the endpoint lists it", () => {
  assert.deepEqual(splitSavedModelIds(["small", "big"], ["small", "big"], ["big"]), {
    selected: ["small", "big"],
    manual: ["big"],
  });
});

test("a typed id stays in the manual box once the endpoint drops it", () => {
  assert.deepEqual(splitSavedModelIds(["small", "big"], ["small"], ["big"]), {
    selected: ["small"],
    manual: ["big"],
  });
});

test("reopening keeps the saved order, not the listing's", () => {
  assert.deepEqual(splitSavedModelIds(["b", "a"], ["a", "b"], []), { selected: ["b", "a"], manual: [] });
  assert.deepEqual(splitSavedModelIds(["big", "small"], ["small", "big"], ["big"]), {
    selected: ["big", "small"],
    manual: ["big"],
  });
});

test("Test connection probes a loaded typed id before an unloaded one", () => {
  assert.equal(probeModelId([], "a\nb", ["b"]), "b");
  assert.equal(probeModelId(["c"], "a\nb", ["b", "c"]), "c");
  assert.equal(probeModelId([], "a\nb", []), "a");
  assert.equal(probeModelId([], "", []), null);
});

test("a listed id that was not saved opens unticked", () => {
  assert.deepEqual(splitSavedModelIds(["big"], ["small", "big"], ["big"]), {
    selected: ["big"],
    manual: ["big"],
  });
});

test("unticking a typed id the endpoint lists drops it from the manual box", () => {
  assert.deepEqual(uncheckModelIds(["small"], "big\nother", new Set(["big"])), {
    selected: ["small"],
    manualText: "other",
  });
  assert.deepEqual(uncheckModelIds(["small", "big"], "big", new Set(["big"])), {
    selected: ["small"],
    manualText: "",
  });
  assert.deepEqual(uncheckModelIds(["small", "x"], "big", new Set(["small", "big"])), {
    selected: ["x"],
    manualText: "",
  });
  assert.deepEqual(uncheckModelIds(["small"], "a, b", new Set(["small"])), {
    selected: [],
    manualText: "a, b",
  });
});

test("a connection saved before typed ids were kept splits by the listing", () => {
  assert.deepEqual(splitSavedModelIds(["small", "custom"], ["small"], []), {
    selected: ["small"],
    manual: ["custom"],
  });
});

test("only ids still saved count as typed", () => {
  assert.deepEqual(splitSavedModelIds(["small"], ["small", "big"], ["big"]), {
    selected: ["small"],
    manual: [],
  });
});

test("llama.cpp auto reload keeps a typed id the server unloaded", () => {
  assert.deepEqual(
    mergeReloadedModels(["small", "big"], ["small", "big"], ["small"], ["big"]),
    ["big", "small"],
  );
  assert.deepEqual(mergeReloadedModels(["small", "big"], ["small", "big"], ["small"]), ["small"]);
});

test("llama.cpp auto reload still enables the listing when only unloaded typed ids remain", () => {
  assert.deepEqual(mergeReloadedModels(["big"], ["big", "small"], ["small"], ["big"]), ["big", "small"]);
  assert.deepEqual(mergeReloadedModels(["big", "x"], ["big", "small"], ["small"], ["big"]), ["big", "x"]);
  assert.deepEqual(mergeReloadedModels(["big"], ["big", "small"], ["big", "small"], ["big"]), ["big"]);
});

test("llama.cpp auto reload does not bring back a deleted typed id", () => {
  assert.deepEqual(mergeReloadedModels(["small"], ["small", "big"], ["small"], ["big"]), ["small"]);
  assert.deepEqual(
    mergeReloadedModels(["small"], ["small", "big"], ["small", "big"], ["big"]),
    ["small"],
  );
});

test("both saves persist the typed ids, and the form opens from them", () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.equal(dialog.match(/manualModels: manualModelsToSave,/g)?.length, 2);
  assert.match(dialog, /manualModels: keepSavedModels \? undefined : manualModelsToSave,/);
  assert.match(dialog, /manualModels: updated\.manual_models \?\? manualModelsToSave,/);
  assert.equal(
    dialog.match(
      /manualModelsToSave = remoteAllowsManual\s*\?\s*manualIds\.filter\(\(id\) => modelsToSave\.includes\(id\)\)\s*:\s*\[\];/g,
    )?.length,
    2,
  );
  assert.match(
    dialog,
    /splitSavedModelIds\(\s*provider\.models,\s*catalogModels,\s*provider\.manualModels \?\? \[\],\s*\)/,
  );
  assert.match(dialog, /selectedIds=\{checkedModelIds\}/);
  assert.equal(dialog.match(/const selected = new Set\(checkedModelIds\);/g)?.length, 2);
  assert.match(dialog, /if \(checkedModelIds\.includes\(modelId\)\) \{\s*uncheckModels\(/);
  assert.match(dialog, /function clearModelSelection\(\) \{\s*uncheckModels\(new Set\(filteredAvailableModels\)\);/);
  assert.match(dialog, /\? probeModelId\(selectedModelIds, manualModelIds, availableModels\)/);
  const sync = readSrc("features/chat/sync-external-providers.ts");
  assert.match(sync, /manualModels: config\.manual_models \?\? \[\],/);
  const api = readSrc("features/chat/api/providers-api.ts");
  assert.equal(api.match(/manual_models: payload\.manualModels/g)?.length, 2);
});
