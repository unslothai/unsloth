// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const CSS = await readFile(
  new URL("../src/index.css", import.meta.url),
  "utf8",
);
const RULE =
  ':is([data-state="closed"], [data-closed]:not([data-closed="false"])):is([class*="animate-out"], [class*="animate-collapsible-up"], [class*="animate-accordion-up"]) {\n\tanimation-fill-mode: forwards;\n}';

test("a closing surface holds its last exit frame until it unmounts", () => {
  const at = CSS.indexOf(RULE);
  assert.ok(at >= 0, "the closed-state fill-mode rule is present");
  // Unlayered, so it outranks the animate-out utility's `none` in the utilities layer.
  const before = CSS.slice(0, at).replace(/\/\*[\s\S]*?\*\//g, "");
  assert.equal(before.split("{").length, before.split("}").length);
});
