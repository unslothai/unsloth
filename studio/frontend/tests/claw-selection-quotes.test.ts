// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("a claw thread offers no Add to chat: the claw's send never stages selection quotes", () => {
  const thread = read("components/assistant-ui/thread.tsx");
  assert.match(thread, /!hideComposer && !inCharacterChat && !inClawThread && \(\s*<SelectionQuoteLayer/);
});
