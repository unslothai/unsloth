// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { deleteBlocker } from "../src/features/hub/lib/delete-blocker.ts";
import { readSrc } from "./helpers/kit.ts";

const idle = { inUse: false, downloading: false, loading: false };

test("a quant that cannot be deleted says why (#25508)", () => {
  assert.equal(deleteBlocker(idle), null);
  assert.equal(deleteBlocker({ ...idle, inUse: true }), "Unload the model first");
  assert.equal(deleteBlocker({ ...idle, loading: true }), "Wait for the model to load");
  assert.equal(deleteBlocker({ ...idle, downloading: true }), "Cancel the download first");
  // The step the user can take now comes first.
  assert.equal(deleteBlocker({ inUse: true, downloading: true, loading: true }), "Cancel the download first");
});

test("the Model hub menus always list Delete, greyed out while blocked", () => {
  const card = readSrc("features/hub/catalog/gguf-download-card.tsx");
  assert.match(card, /disabled=\{deleteBlocked !== null\}/);
  assert.doesNotMatch(card, /canDelete/);
  assert.doesNotMatch(readSrc("features/hub/catalog/safetensors-download-card.tsx"), /canDelete/);
});
