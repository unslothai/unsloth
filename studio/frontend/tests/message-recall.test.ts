// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { recallMessage, sentMessageTexts } from "../src/features/chat/utils/message-recall.ts";

test("messages come newest first, without repeats or ones with no text", () => {
  const sent = ["a", "b", "b"].map((text) => ({ role: "user", content: [{ type: "text", text }] }));
  assert.deepEqual(sentMessageTexts([...sent, { role: "assistant", content: [{ type: "text", text: "ok" }] }, { role: "user", content: [{ type: "image" }] }]), ["b", "a"]);
});

test("arrows walk sent messages, and never replace a draft or an edited one", () => {
  const [first, second] = [{ at: 0, text: "new" }, { at: 1, text: "old" }];
  for (const [key, text, shown, expected] of [
    ["ArrowUp", "", null, first],
    ["ArrowUp", "new", first, second],
    ["ArrowUp", "old", second, null],
    ["ArrowDown", "old", second, first],
    ["ArrowDown", "new", first, { at: -1, text: "" }],
    ["ArrowDown", "", null, null],
    ["ArrowUp", "draft", null, null],
    ["ArrowUp", "new!", first, null],
    ["ArrowDown", "new!", first, null],
    ["ArrowUp", "", second, first],
  ] as const) assert.deepEqual(recallMessage(key, text, shown, ["new", "old"]), expected, `${key} ${text}`);
});
