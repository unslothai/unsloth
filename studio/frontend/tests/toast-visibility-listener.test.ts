// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";

// Sonner 2.0.7 added this listener to `document` and removed it from `window`, so every toast ever
// shown stayed in memory with it.
test("a closed toast takes its visibility listener off the object it put it on", () => {
  const sonner = readFileSync(createRequire(import.meta.url).resolve("sonner"), "utf8");
  const targets = (method: string) =>
    [...sonner.matchAll(new RegExp(`(\\w+)\\.${method}\\(['"]visibilitychange['"]`, "g"))].map((m) => m[1]).sort();
  assert.notEqual(targets("addEventListener").length, 0);
  assert.deepEqual(targets("removeEventListener"), targets("addEventListener"));
});
