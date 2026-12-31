// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

// Dialogs portal to body; Audio stays mounted.
test("the Clear all confirmation closes when the Audio page is hidden", () => {
  assert.match(
    readSrc("features/audio/transcript-gallery.tsx"),
    /<AlertDialog open=\{active && clearing !== null\}/,
  );
});
