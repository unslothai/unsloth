// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { useSelectionQuotes } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
const { queueSideChatQuote, sendToMainChat, setMainChat, takeSideChatQuotes } = await import("../src/features/chat/side-chat-return.ts");

test("a side chat reply joins its own chat's next message as a quote, never another chat's", () => {
  const quotes = () => useSelectionQuotes.getState().byThread["item-a"]?.map((quote) => quote.text);
  let shown = "chat-a";
  setMainChat({ chat: () => shown, composerKey: () => "item-a" });
  try {
    assert.equal(sendToMainChat("chat-a", "  The answer is 42.  "), true);
    shown = "chat-b";
    assert.equal(sendToMainChat("chat-a", "Late reply"), false);
    assert.equal(sendToMainChat("chat-b", "   "), false);
    assert.deepEqual(quotes(), ["The answer is 42."]);
  } finally {
    setMainChat(null);
    useSelectionQuotes.getState().clear("item-a");
  }
  assert.equal(sendToMainChat("chat-a", "No main chat"), false);
});

test("Ask in side chat hands a selection to that chat's side chat once", () => {
  queueSideChatQuote("chat-a", "  grew 12%  ");
  queueSideChatQuote("chat-b", "other chat");
  assert.deepEqual(["chat-a", "chat-a", "chat-b"].map(takeSideChatQuotes), [["grew 12%"], [], ["other chat"]]);
});
