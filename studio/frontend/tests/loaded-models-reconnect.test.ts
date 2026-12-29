// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/loaded-models-eject-resolver.mjs", import.meta.url);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { readLoadedModels } = await import("../src/features/loaded-models/loaded-models-api.ts");
const { loadedModelsCardState } = await import("../src/features/loaded-models/loaded-models-sources.ts");

test("a lost status reply distinguishes unknown from empty and keeps the last model", async (t) => {
  t.after(() => setAuthFetchHandler(null));
  let connected = false;
  setAuthFetchHandler((url) => {
    if (url !== "/api/inference/status") return Response.json({});
    if (!connected) throw Object.assign(new Error("lost reply"), { unslothTransportFailure: true });
    return Response.json({ active_model: "org/A", loaded: ["org/A"] });
  });
  const state = (read: Awaited<ReturnType<typeof readLoadedModels>>, justEnabled = false) =>
    loadedModelsCardState(read.entries.length, read.heldByOther, justEnabled, read.unreadable.includes("chat"));
  const first = await readLoadedModels();
  assert.equal(state(first), "reconnecting");
  assert.equal(state(first, true), "reconnecting");
  connected = true;
  const loaded = await readLoadedModels();
  assert.equal(state(loaded), "rows");
  connected = false;
  const stale = await readLoadedModels(loaded.entries);
  assert.equal(state(stale), "reconnecting");
  assert.equal(stale.entries[0].name, "org/A");
});
