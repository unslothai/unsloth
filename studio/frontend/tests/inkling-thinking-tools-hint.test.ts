// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  isThinkingOffLevel,
  mayThinkWithTools,
  sliderValue,
} from "../src/components/assistant-ui/composer-model-picker/picker-model.ts";

test("only Inkling 2 Mini gets the tools hint, from the Hub or a local file", () => {
  for (const id of [
    "unsloth/Inkling-2-Mini-GGUF",
    "/models/Inkling-2-Mini-UD-Q4_K_XL.gguf",
  ]) {
    assert.equal(mayThinkWithTools(id), true, id);
  }
  for (const id of ["unsloth/Inkling-2-Small-GGUF", "unsloth/gemma-4-E2B-it-GGUF", ""]) {
    assert.equal(mayThinkWithTools(id), false, id);
  }
});

test("the hint counts both off stops: Off, and None on a local effort model", () => {
  assert.equal(isThinkingOffLevel(sliderValue(true, "none", false)), true);
  assert.equal(isThinkingOffLevel(sliderValue(false, "high", true)), true);
  assert.equal(isThinkingOffLevel(sliderValue(true, "minimal", false)), false);
});
