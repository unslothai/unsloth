// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const src = readSrc("features/images/images-page.tsx");
const start = src.indexOf("if (!downloadOnlyPick && machine !== getImagesMachine()) {");
const block = src.slice(start, src.indexOf("const meta: ModelSelectorChangeMeta", start));

test("a machine switch is refused while a load, generation or queued run is active", () => {
  assert.ok(start > 0);
  const guard = block.indexOf("if (busy !== null || queueWaiting || queueRunningId !== null) return;");
  assert.ok(guard > 0, "no busy guard in the machine switch");
  assert.ok(guard < block.indexOf("switchImagesMachine(machine);"));
});

test("a machine switch drops the old shelf, fences its listings and reloads", () => {
  const at = src.indexOf("const switchImagesMachine = useCallback(");
  assert.ok(at > 0);
  const helper = src.slice(at, src.indexOf("[loadGallery, refreshStatus]", at));
  for (const line of [
    "setImagesMachine(machine);",
    "stripEpoch.current += 1;",
    "galleryCache.images = [];",
    "setImages([]);",
    "void loadGallery();",
  ]) {
    assert.ok(helper.includes(line), line);
  }
});

test("a stored machine whose instance was removed falls back to this one", () => {
  assert.match(src, /if \(imagesMachine === null \|\| state\.loadedAt === 0\) return false;/);
  assert.match(src, /return !instance \|\| !hasLinkedConsent\(instance\);/);
  const effect = src.slice(src.indexOf("if (!imagesMachineGone) return;"));
  const body = effect.slice(0, effect.indexOf("switchImagesMachine(null);"));
  // A removed machine retires its tracking at once; a re-addressed one waits for running work.
  assert.match(body, /if \(imagesMachineRemoved\) \{\s+dropResidentState\(\);\s+setBusy\(null\);/);
  assert.match(body, /else if \(busy !== null \|\| queueWaiting \|\| queueRunningId !== null\) \{\s+return;/);
  assert.match(src, /if \(imagesMachine\) void refreshLinkedMachines\(true\);/);
});
