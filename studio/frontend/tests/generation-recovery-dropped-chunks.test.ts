// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readText, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { generationChunksWereDropped } = await import(
  "../src/features/chat/utils/chat-generation-recovery.ts"
);

test("only a jump past the next event means chunks were dropped", () => {
  assert.equal(generationChunksWereDropped(0, 1), false);
  assert.equal(generationChunksWereDropped(41, 42), false);
  // Tool recovery replays events the message already holds.
  assert.equal(generationChunksWereDropped(41, 7), false);
  assert.equal(generationChunksWereDropped(41, 4007), true);
});

test("a tab that comes back after the chunks were dropped takes the saved reply", () => {
  // Applying the final event first would mark the cut text it holds as the finished reply.
  const provider = readText("../src/features/chat/runtime-provider.tsx");
  const check = provider.indexOf("generationChunksWereDropped(cursor, update.event.seq)");
  const saved = provider.indexOf("await commit(saved.metadata, false, false, saved.content);");
  const applied = provider.indexOf("cursor = update.event.seq;");
  assert.ok(check > 0 && saved > check && applied > saved);
});
