// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const PASS_THROUGH = /(^|[\s"'`])disabled:pointer-events-none/m;
const HOVER_VARIANT =
  /@custom-variant hover \{\s*@media \(hover: hover\) \{\s*&:hover:where\(:not\(:disabled\)\)/;
const BTN_FILL_BARE_HOVER = /@utility btn-fill \{[^@]*&:hover \{/;
const CANCELS_WHEN_DISABLED =
  /props\.disabled\s*\?\s*\(event[^)]*\)\s*=>\s*\{\s*event\.preventDefault\(\);\s*onPointerDown\?\.\(event\);/;

test("shared controls stop a click on themselves when disabled instead of passing it to the text behind", () => {
  for (const file of [
    "components/ui/button.tsx",
    "components/ui/accordion.tsx",
    "components/ui/input.tsx",
    "components/ui/navigation-menu.tsx",
    "components/ui/tabs.tsx",
    "components/ui/toggle.tsx",
  ]) {
    assert.doesNotMatch(readSrc(file), PASS_THROUGH, file);
  }
});

test("hover styles skip disabled controls without raising hover specificity", () => {
  const css = readSrc("index.css");
  assert.match(css, HOVER_VARIANT);
  assert.doesNotMatch(css, BTN_FILL_BARE_HOVER);
});

test("a disabled Button cancels pointerdown before a wrapping Radix trigger's handler runs", () => {
  assert.match(readSrc("components/ui/button.tsx"), CANCELS_WHEN_DISABLED);
});
