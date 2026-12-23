// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { repoWhileRunning, sideChatFileSessions, sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { useSelectionQuotes } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");
const { askInSideChat, sendToMainChat, setMainChat, takeSideChatQuotes } = await import("../src/features/chat/side-chat-return.ts");

test("context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const long = "x".repeat(300);
  const all = [`question 1 ${long}`, `answer 1 ${long}`, `question 2 ${long}`, `answer 2 ${long}`].map((content, index) => ({ role: index % 2 ? "assistant" : "user", content }));
  const messages: unknown[] = all.map(({ role, content }) => ({ role, content: [{ type: "text", text: content }] }));
  messages.splice(2, 0, { role: "assistant", content: [{ type: "reasoning", text: "thinking" }] });
  const history = (budget?: number) => sideChatHistory(messages as Parameters<typeof sideChatHistory>[0], budget);
  assert.deepEqual([history(), history(700)], [all, all.slice(2)]);
});

test("one long message is shortened, never the reason the side chat knows nothing", () => {
  const say = (role: string, text: string) => ({ role, content: [{ type: "text", text }] });
  const pasted = sideChatHistory([say("user", `code word PINE ${"x".repeat(60_000)} the end`), say("assistant", "Noted.")]);
  assert.deepEqual(pasted.map(({ role }) => role), ["user", "assistant"]);
  assert.match(pasted[0].content, /^code word PINE [\s\S]*\[…\][\s\S]* the end$/);
  assert.ok(pasted[0].content.length <= 24_000);
  const report = sideChatHistory([say("user", `Write a report ${"r".repeat(30_000)}`), say("assistant", "y".repeat(49_000)), say("assistant", "z".repeat(49_000))]);
  assert.deepEqual(report.map(({ role }) => role), ["user", "assistant"]);
  assert.match(report[0].content, /^Write a report/);
});

test("a side chat also knows the attached files and what the tools returned", () => {
  const [asked, answered] = sideChatHistory([
    { role: "user", content: [{ type: "text", text: "Check this" }], attachments: [{ name: "plan.md", content: [{ type: "text", text: "Launch on Friday." }] }] },
    { role: "assistant", content: [{ type: "tool-call", toolName: "terminal", args: { command: "pytest" }, result: { text: "Exit code 1:\nKeyError: 'date'" } }, { type: "text", text: "It fails." }] },
  ]);
  assert.equal(asked.content, "(Attached file plan.md:\nLaunch on Friday.)\n\nCheck this");
  assert.equal(answered.content, "(Used terminal: pytest\nOutput: Exit code 1:\nKeyError: 'date')\n\nIt fails.");
});

test("a side chat still answering is saved as its question, and on leaving with the answer so far", () => {
  const user = { parentId: null, message: { id: "u", role: "user", content: [] } };
  const reply = { parentId: "u", message: { id: "a", role: "assistant", content: [{ type: "text", text: "So far" }], status: { type: "running" } } };
  const repo = { headId: "a", messages: [user, reply] };
  assert.deepEqual(repoWhileRunning(repo), { headId: "u", messages: [user] });
  const left = repoWhileRunning(repo, true);
  assert.equal(left.headId, "a");
  assert.deepEqual((left.messages[1].message as { status?: unknown }).status, { type: "incomplete", reason: "cancelled" });
  const done = { headId: "u", messages: [user] };
  assert.equal(repoWhileRunning(done), done);
});

test("the folders a side chat wrote to are read from its results", () => {
  const call = (sessionId?: string) => ({ type: "tool-call", result: sessionId ? { text: "", sessionId } : "ok" });
  assert.deepEqual(sideChatFileSessions({ messages: [{ message: { content: [call("s1"), call(), call("s1")] } }, { message: { content: [call("s2")] } }] }), ["s1", "s2"]);
  assert.deepEqual(sideChatFileSessions(null), []);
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
