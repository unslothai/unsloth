// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { asideStep } from "../src/features/video/aside-step.ts";

test("an input the model cannot use comes back with a model that can", () => {
  const away = asideStep(false, "refs", null, true);
  assert.deepEqual(away, { kept: "refs", put: null });
  assert.deepEqual(asideStep(null, null, away.kept, true), { kept: "refs" });
  assert.deepEqual(asideStep(false, null, away.kept, true), { kept: "refs" });
  assert.deepEqual(asideStep(true, null, away.kept, true), {
    kept: null,
    put: "refs",
  });
});

test("it never replaces what was added since, nor returns after it is removed", () => {
  assert.deepEqual(asideStep(true, "new", "old", true), { kept: null });
  assert.deepEqual(asideStep(true, null, "old", false), { kept: null });
  assert.deepEqual(asideStep(true, null, null, true), { kept: null });
});
