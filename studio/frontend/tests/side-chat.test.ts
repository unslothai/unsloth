// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { useSelectionQuotes } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
const { queueSideChatQuote, sendToMainChat, setMainChat, takeSideChatQuotes } = await import("../src/features/chat/side-chat-return.ts");

const PANEL = readSrc("features/chat/components/side-chat.tsx");
const PROVIDER = readSrc("features/chat/runtime-provider.tsx");
const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const THREAD = readSrc("components/assistant-ui/thread.tsx");

test("context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const say = (role: string, content: string) => ({ role, content });
  const second = [say("user", "second question"), say("assistant", "second answer")];
  const all = [say("user", "first question"), say("assistant", "first answer"), ...second];
  const messages: unknown[] = all.map(({ role, content }) => ({ role, content: [{ type: "text", text: content }] }));
  messages.splice(2, 0, { role: "assistant", content: [{ type: "tool-call", toolName: "python", args: {} }] });
  const history = (budget?: number) => sideChatHistory(messages as Parameters<typeof sideChatHistory>[0], budget);
  assert.deepEqual(history(), all);
  assert.deepEqual(history("second question".length + "second answer".length + 5), second);
  assert.deepEqual(history("second answer".length), []);
});

test("context comes only from the owning chat, read once before the run awaits anything", () => {
  assert.match(PANEL, /useBrowserStore\.getState\(\)\.chat === chatRef\.current\s*\? sideChatHistory\(mainThreadMessages\(\)\)\s*: \[\]/);
  const run = ADAPTER.slice(ADAPTER.indexOf("export function createOpenAIStreamAdapter"));
  const snapshot = run.indexOf("const sideContext = options.side?.context() ?? [];");
  assert.ok(snapshot > 0 && snapshot < run.indexOf("await "));
});

test("the side chat is never saved, never takes over the chat on screen and scopes its tools apart", () => {
  assert.match(PANEL, /<ChatRuntimeProvider\s+modelType="base"\s+detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}\s*>/);
  for (const pattern of [
    /const ownsActiveChat = modelType === "base" && !pairId && !backgrounded && !detached;/,
    /const incognitoAtInit =\s*detached \|\|/,
    /const incognito = this\.alwaysTemporary \|\|/,
    /new ToolOnlyAttachmentAdapter\(detached\)/,
    /value=\{detached \? SIDE_CHAT_TOOL_SCOPE : toolPaneScope\(modelType, pairId\)\}/,
  ])
    assert.match(PROVIDER, pattern);
  assert.match(THREAD, /if \(!detached\) composer\.setText\(temporaryQueryDraft\(draftKey\)\);/);
  assert.match(ADAPTER, /let deepResearchArmed =\s*runtime\.deepResearchEnabled &&\s*!options\.pairId &&\s*!options\.side &&/);
});

test("deleting a chat takes its side chats along even when none is open", () => {
  assert.match(PANEL.slice(PANEL.indexOf("export function MainThreadBridge")), /^[^}]*useEffect\(followMainChats, \[\]\);/);
});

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
