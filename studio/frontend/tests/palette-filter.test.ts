// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { paletteFilter } from "../src/lib/palette-filter.ts";

const AUDIO_ALIASES = ["speech", "tts", "voice", "music", "transcribe"];

test("words match in any order across the name and its aliases", () => {
  assert.ok(paletteFilter("New chat", "chat new") > 0);
  assert.ok(paletteFilter("Audio", "voice audio", AUDIO_ALIASES) > 0);
});

test("a typo of a short alias still finds the item", () => {
  assert.ok(paletteFilter("Audio", "transcrbe", AUDIO_ALIASES) > 0);
  assert.ok(paletteFilter("New chat", "nwcht") > 0);
});

test("a long keyword list is not fuzzy matched letter by letter", () => {
  const labels = Array.from(
    { length: 30 },
    (_, i) => `setting label ${i} with many words`,
  );
  assert.equal(paletteFilter("Appearance", "smw", labels), 0);
});
