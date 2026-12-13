// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the reply stats card shows the absolute finish clock (#23269)", () => {
  const timing = readSrc("components/assistant-ui/message-timing.tsx");
  // Durations alone cannot say when a background reply landed; the card names it.
  assert.match(timing, /replyFinishedTimestamp\(message\)/);
  assert.match(timing, /generationStats\.timing\.finished/);
  assert.match(timing, /finishedText !== null/);
});

test("the reply stats card stays open while the pointer moves onto it", () => {
  // The stats card opts back into hoverable content so its figures can be selected and copied.
  const timing = readSrc("components/assistant-ui/message-timing.tsx");
  const root = timing.match(/<Tooltip\b[^>]*>/);
  assert.ok(root, "message timing renders a Tooltip");
  assert.match(root[0], /disableHoverableContent=\{false\}/);
});
