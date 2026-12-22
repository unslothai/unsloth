// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { recallMessage, sentMessageTexts } from "../src/features/chat/utils/message-recall.ts";

const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
const reply = { role: "assistant", content: [{ type: "text", text: "ok" }] };

test("messages come newest first; one sent twice running, or without text, counts once or not at all", () => {
  assert.deepEqual(sentMessageTexts([user("a"), reply, user("b"), reply, user("b"), { role: "user", content: [{ type: "image" }] }]), ["b", "a"]);
});

test("Up goes back from an empty box and stops at the first message; Down comes forward to an empty box", () => {
  const texts = ["newest", "older"];
  const first = recallMessage("ArrowUp", "", null, texts);
  assert.deepEqual(first, { at: 0, text: "newest" });
  const second = recallMessage("ArrowUp", "newest", first, texts);
  assert.deepEqual(second, { at: 1, text: "older" });
  assert.equal(recallMessage("ArrowUp", "older", second, texts), null);
  assert.deepEqual(recallMessage("ArrowDown", "older", second, texts), first);
  assert.deepEqual(recallMessage("ArrowDown", "newest", first, texts), { at: -1, text: "" });
  assert.equal(recallMessage("ArrowDown", "", null, texts), null);
  assert.equal(recallMessage("ArrowUp", "", null, []), null);
});

test("a typed draft, or a recalled message since edited, is never replaced", () => {
  const texts = ["newest", "older"];
  for (const key of ["ArrowUp", "ArrowDown"]) {
    assert.equal(recallMessage(key, "draft", null, texts), null);
    assert.equal(recallMessage(key, "newest!", { at: 0, text: "newest" }, texts), null);
  }
  // Cleared by hand, the box starts over.
  assert.deepEqual(recallMessage("ArrowUp", "", { at: 1, text: "older" }, texts), { at: 0, text: "newest" });
});
