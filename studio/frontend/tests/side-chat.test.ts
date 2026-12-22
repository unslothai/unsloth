// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { useSelectionQuotes } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");
const { askInSideChat, sendToMainChat, setMainChat, takeSideChatQuotes } = await import("../src/features/chat/side-chat-return.ts");

test("context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const all = ["question 1", "answer 1", "question 2", "answer 2"].map((content, index) => ({ role: index % 2 ? "assistant" : "user", content }));
  const messages: unknown[] = all.map(({ role, content }) => ({ role, content: [{ type: "text", text: content }] }));
  messages.splice(2, 0, { role: "assistant", content: [{ type: "tool-call", toolName: "python", args: {} }] });
  const history = (budget?: number) => sideChatHistory(messages as Parameters<typeof sideChatHistory>[0], budget);
  assert.deepEqual([history(), history(20), history(8)], [all, all.slice(2), []]);
});

test("a side chat reads only its own chat, once, and is never saved or published as the chat on screen", () => {
  const panel = readSrc("features/chat/components/side-chat.tsx");
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const run = readSrc("features/chat/api/chat-adapter.ts").split("export function createOpenAIStreamAdapter")[1];
  const snapshot = run.indexOf("const sideContext = options.side?.context() ?? [];");
  assert.ok(snapshot > 0 && snapshot < run.indexOf("await "));
  assert.match(panel, /\.chat === chatRef\.current\s*\? sideChatHistory\(mainThreadMessages\(\)\)\s*: \[\]/);
  assert.match(panel, /detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}/);
  assert.match(provider, /const incognitoAtInit =\s*detached \|\|/);
  assert.match(provider, /const incognito = this\.alwaysTemporary \|\|/);
});

test("a side chat reply joins its own chat's next message as a quote, never another chat's", () => {
  let shown = "a";
  setMainChat({ chat: () => shown, composerKey: () => "item-a" });
  assert.equal(sendToMainChat("a", "  The answer is 42.  "), true);
  shown = "b";
  assert.deepEqual([sendToMainChat("a", "Late reply"), sendToMainChat("b", "   ")], [false, false]);
  assert.deepEqual(useSelectionQuotes.getState().byThread["item-a"]?.map((quote) => quote.text), ["The answer is 42."]);
});

test("a quote asked in a side chat goes to the tab it opens, not to a copy of one", () => {
  const browser = () => useBrowserStore.getState();
  askInSideChat("first");
  const original = browser().activeTabId as string;
  browser().duplicateTab(original);
  const copy = browser().activeTabId as string;
  askInSideChat("second");
  assert.equal(browser().activeTabId, original);
  assert.deepEqual([takeSideChatQuotes(copy), takeSideChatQuotes(original)], [[], ["first", "second"]]);
  browser().closeTab(original);
  askInSideChat("  third  ");
  const opened = browser().activeTabId as string;
  assert.ok(opened !== copy && opened !== original);
  assert.deepEqual([takeSideChatQuotes(copy), takeSideChatQuotes(opened), takeSideChatQuotes(opened)], [[], ["third"], []]);
});
