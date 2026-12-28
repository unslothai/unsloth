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
  assert.equal(generationChunksWereDropped(41, 7), false);
  assert.equal(generationChunksWereDropped(41, 4007), true);
});

// Applying the final event first would mark the tab's cut text as the finished reply.
test("a tab recovering a reply takes the saved one after the chunks were dropped", () => {
  const provider = readText("../src/features/chat/runtime-provider.tsx");
  const check = provider.indexOf("generationChunksWereDropped(cursor, update.event.seq)");
  const saved = provider.indexOf("await commit(saved.metadata ?? {}, false, false, saved.content);");
  const applied = provider.indexOf("cursor = update.event.seq;");
  assert.ok(check > 0 && saved > check && applied > saved);
});

test("a recovered reply shows its time without opening the chat again", () => {
  const provider = readText("../src/features/chat/runtime-provider.tsx");
  const commit = provider.slice(provider.indexOf("const commit = async ("), provider.indexOf("view.thread().import({ ...exported, messages });"));
  assert.match(commit, /nextMetadata\.timing && nextMetadata\.generationStatus !== "cancelled"\s+\? \{ timing: nextMetadata\.timing \}/);
});

test("so does the tab that sent the message, after its computer slept", () => {
  const adapter = readText("../src/features/chat/api/chat-adapter.ts");
  const check = adapter.indexOf("generationChunksWereDropped(generationSeq, update.event.seq)");
  const applied = adapter.indexOf("generationSeq = Math.max(generationSeq, update.event.seq);");
  const shown = adapter.indexOf("content: savedReply.content");
  const handoff = adapter.indexOf("// Deep Research card replaces this reply");
  assert.ok(check > 0 && applied > check && shown > applied && handoff > shown);
  // Without it the reply shows no time until the chat is opened again.
  assert.match(adapter.slice(shown, handoff), /timing: savedReply\.metadata\?\.timing/);
});
