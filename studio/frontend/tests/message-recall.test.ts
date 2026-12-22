// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { recallMessage } from "../src/features/chat/utils/message-recall.ts";

test("arrows walk sent messages, and never replace a draft or an edited one", () => {
  const [first, second] = [{ at: 0, text: "new" }, { at: 1, text: "old" }];
  for (const [key, text, shown, expected] of [
    ["ArrowUp", "", null, first],
    ["ArrowUp", "new", first, second],
    ["ArrowDown", "new", first, { at: -1, text: "" }],
    ["ArrowUp", "draft", null, null],
    ["ArrowUp", "new!", first, null],
  ] as const) assert.deepEqual(recallMessage(key, text, shown, ["new", "old"]), expected);
});
