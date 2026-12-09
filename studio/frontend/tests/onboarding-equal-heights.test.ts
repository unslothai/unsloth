// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const DIALOG = readSrc("features/onboarding/components/onboarding-dialog.tsx");
const SAME_CELL = "col-start-1 row-start-1";

test("every onboarding step shares one grid cell, so the card keeps the tallest step's height", () => {
  const live = DIALOG.indexOf("<motion.div");
  const sizers = DIALOG.indexOf("{pages.map((id) => (");
  assert.ok(
    live > 0 && sizers > live,
    "the hidden copies come after the live step, so its ids win",
  );
  assert.match(DIALOG.slice(live, live + 200), new RegExp(SAME_CELL));
  const sizer = DIALOG.slice(sizers, sizers + 400);
  assert.match(sizer, new RegExp(SAME_CELL));
  assert.match(sizer, /inert=\{true\}/);
  assert.match(sizer, /aria-hidden=\{true\}/);
  assert.match(sizer, /invisible/);
  assert.match(sizer, /renderStep\(id\)/);
});

test("the hidden copies get their own layout namespace, so a shared layoutId stays with the live step", () => {
  const sizers = DIALOG.indexOf("{pages.map((id) => (");
  assert.match(
    DIALOG.slice(sizers - 200, sizers),
    /<LayoutGroup id="onboarding-sizer">/,
  );
});
