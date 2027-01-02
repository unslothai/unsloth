// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { repoCopy } from "../src/features/chat/lib/side-chat.ts";
import {
  bindSideChatTab,
  saveSideChat,
  tabSideChatCopy,
} from "../src/features/chat/stores/side-chat-history.ts";

const main = {
  headId: "c",
  messages: [
    { parentId: null, message: { id: "a", role: "user", content: ["Hi"] } },
    { parentId: "a", message: { id: "b", role: "assistant", content: ["Old"] } },
    {
      parentId: "a",
      message: { id: "c", role: "assistant", content: ["New"], status: { type: "running" } },
    },
  ],
};

test("Split view copies every branch under new ids, and an answer still being written as far as it got", () => {
  assert.deepEqual(repoCopy<unknown>(main, "side"), {
    headId: "side-2",
    messages: [
      { parentId: null, message: { id: "side-0", role: "user", content: ["Hi"] } },
      { parentId: "side-0", message: { id: "side-1", role: "assistant", content: ["Old"] } },
      {
        parentId: "side-0",
        message: {
          id: "side-2",
          role: "assistant",
          content: ["New"],
          status: { type: "incomplete", reason: "cancelled" },
        },
      },
    ],
  });
  assert.equal(main.messages[2].message.id, "c");
});

test("a copied side chat is still known as one after its next save", () => {
  const session = { id: "copy", chat: "single:a", title: "Hi", updatedAt: 1, repo: main };
  saveSideChat({ ...session, copyOf: "c" });
  bindSideChatTab("tab", "copy");
  saveSideChat({ ...session, updatedAt: 2 });
  assert.equal(tabSideChatCopy("tab")?.updatedAt, 2);
  bindSideChatTab("tab", null);
  assert.equal(tabSideChatCopy("tab"), undefined);
});
