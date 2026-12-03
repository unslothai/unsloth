// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createServer, type ViteDevServer } from "vite";

import { readSrc } from "./helpers/kit.ts";

type Split = { selected: string[]; manual: string[] };
let vite: ViteDevServer;
let splitSavedModelIds: (models: string[], catalog: string[], typed: string[]) => Split;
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
  const reload = await vite.ssrLoadModule("/src/features/chat/llama-cpp-auto-reload.ts");
  mergeReloadedModels = reload.mergeReloadedModels;
});

after(async () => {
  await vite.close();
});

// An endpoint that lists only loaded models: "big" was typed by hand and happened to be loaded at save.
test("a typed id stays in the manual box while the endpoint lists it", () => {
  assert.deepEqual(splitSavedModelIds(["small", "big"], ["small", "big"], ["big"]), {
    selected: ["small"],
    manual: ["big"],
  });
});

test("a typed id stays in the manual box once the endpoint drops it", () => {
  assert.deepEqual(splitSavedModelIds(["small", "big"], ["small"], ["big"]), {
    selected: ["small"],
    manual: ["big"],
  });
});

test("an unticked listed id is not brought back", () => {
  assert.deepEqual(splitSavedModelIds(["big"], ["small", "big"], ["big"]), {
    selected: [],
    manual: ["big"],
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
  const sync = readSrc("features/chat/sync-external-providers.ts");
  assert.match(sync, /manualModels: config\.manual_models \?\? \[\],/);
  const api = readSrc("features/chat/api/providers-api.ts");
  assert.equal(api.match(/manual_models: payload\.manualModels/g)?.length, 2);
});
