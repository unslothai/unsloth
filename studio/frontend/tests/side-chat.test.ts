// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { repoWhileRunning, repoWithDates, sideChatFileSessions, sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { useSelectionQuotes } = await import("../src/features/chat/quotes/selection-quotes-store.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");
const { askInSideChat, sendToMainChat, setMainChat, takeSideChatQuotes } = await import("../src/features/chat/side-chat-return.ts");

test("context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const all = ["question 1", "answer 1", "question 2", "answer 2"].map((text, index) => ({ role: index % 2 ? "assistant" : "user", content: text.padEnd(300, ".") }));
  const messages: unknown[] = all.map(({ role, content }) => ({ role, content: [{ type: "text", text: content }] }));
  messages.splice(2, 0, { role: "assistant", content: [{ type: "reasoning", text: "thinking" }] });
  const history = (budget?: number) => sideChatHistory(messages as Parameters<typeof sideChatHistory>[0], budget);
  assert.deepEqual([history(), history(700)], [all, all.slice(2)]);
});

const say = (role: string, text: string, extra = {}) => ({ role, content: [{ type: "text", text }], ...extra });

test("a long message is shortened, and keeps the question before it", () => {
  for (const [asked, answer] of [[60_000, 10], [30_000, 98_000]]) {
    const history = sideChatHistory([say("user", `PINE ${"x".repeat(asked)}`), say("assistant", "y".repeat(answer))]);
    assert.deepEqual(history.map(({ role }) => role), ["user", "assistant"]);
    assert.match(history[0].content, /^PINE x+\n\[…\]\nx+$/);
  }
});

test("a side chat knows attached files and tool results, and which folders tools wrote to", () => {
  const tool = { type: "tool-call", toolName: "terminal", args: { command: "pytest" }, result: { text: "KeyError", sessionId: "s1" } };
  const messages = [say("user", "Check", { attachments: [{ name: "plan.md", content: [{ type: "text", text: "Friday" }] }] }), { role: "assistant", content: [tool, tool] }];
  const ran = "(Used terminal: pytest\nOutput: KeyError)";
  assert.deepEqual(sideChatHistory(messages).map(({ content }) => content), ["(Attached file plan.md:\nFriday)\n\nCheck", `${ran}\n\n${ran}`]);
  assert.deepEqual(sideChatFileSessions({ messages: messages.map((message) => ({ message })) }), ["s1"]);
  const inProject = { message: { content: [{ ...tool, result: { text: "", sessionId: "project-p1" } }] } };
  assert.deepEqual(sideChatFileSessions({ messages: [inProject] }), []);
  assert.match(readSrc("features/chat/components/chat-files-menu.tsx"), /\[sessionKey, leftKey, running, uploads, sideSessions\]/);
});

const photo = (name: string, extra = {}) => ({ name, content: [{ type: "image", image: `data:image/jpeg;base64,${name}`, ...extra }], ...extra });
const { sideChatTurns } = await import("../src/features/chat/lib/side-chat.ts");
const shown = (name: string) => ({ type: "image_url", image_url: { url: `data:image/jpeg;base64,${name}` } });

test("a side chat sees the user's pictures, and only their names when the model sees none", () => {
  const generated = { type: "image", image: "data:image/png;base64,chart" };
  const history = sideChatHistory([
    say("user", "Which shop?", { attachments: [photo("receipt.jpg"), { name: "plan.md", content: [{ type: "text", text: "Friday" }] }] }),
    { role: "assistant", content: [{ type: "text", text: "Aldi" }, generated] },
    say("user", "", { attachments: [photo("a.jpg")] }),
    say("user", "And these?", { attachments: [photo("b.jpg"), photo("private.jpg", { mcpToolOnly: true })] }),
    { role: "assistant", content: [{ type: "text", text: "Two cats" }] },
    { role: "user", content: [{ type: "image", image: "https://example.com/dog.jpg" }] },
  ]);
  assert.match(JSON.stringify(history[0]), /data:image\/jpeg;base64,receipt\.jpg/);
  assert.doesNotMatch(JSON.stringify(history), /base64,(?:private|chart)/);
  const plan = "(Attached file plan.md:\nFriday)\n\nWhich shop?";
  const these = "(Attached file private.jpg)\n\nAnd these?";
  assert.deepEqual(sideChatTurns(history, true), [
    { role: "user", content: [{ type: "text", text: plan }, shown("receipt.jpg")] },
    { role: "assistant", content: "Aldi" },
    { role: "user", content: [{ type: "text", text: these }, shown("a.jpg"), shown("b.jpg")] },
    { role: "assistant", content: "Two cats" },
    { role: "user", content: [{ type: "image_url", image_url: { url: "https://example.com/dog.jpg" } }] },
  ]);
  assert.deepEqual(sideChatTurns(history, false).map(({ content }) => content), [
    `(Attached file receipt.jpg)\n\n${plan}`,
    "Aldi",
    `(Attached file a.jpg)\n\n(Attached file b.jpg)\n\n${these}`,
    "Two cats",
    "(Attached file image)",
  ]);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /\/gemma-\?4\/i\.test\(params\.checkpoint\);\s*outboundMessages = \[\s*\.\.\.sideChatTurns\(sideContext, imageGateReason === null, firstPictureLeads\)/);
  assert.match(adapter, /const lonePicture = sideContext\.some\(\(\{ pictures \}\) => pictures\)\s*\? undefined/);
});

test("a side chat gets the newest eight pictures, and the picture behind a long answer", () => {
  const names = Array.from({ length: 10 }, (_, index) => `${index}.jpg`);
  const history = sideChatHistory([
    say("user", "First", { attachments: names.slice(0, 4).map((name) => photo(name)) }),
    say("assistant", "ok"),
    say("user", "Then", { attachments: names.slice(4).map((name) => photo(name)) }),
  ]);
  assert.equal(JSON.stringify(history).match(/base64,/g)?.length, 10);
  const [first, , then] = sideChatTurns(history, true).map(({ content }) => content);
  assert.deepEqual(first, [{ type: "text", text: "(Attached file 0.jpg)\n\n(Attached file 1.jpg)\n\nFirst" }, shown("2.jpg"), shown("3.jpg")]);
  assert.deepEqual(then, [{ type: "text", text: "Then" }, ...names.slice(4).map(shown)]);
  const album = Array.from({ length: 900 }, (_, index) => say(index % 2 ? "assistant" : "user", "ok", index % 2 ? {} : { attachments: [photo(`${index} ${"n".repeat(100)}.jpg`)] }));
  const named = sideChatTurns(sideChatHistory(album), false).map(({ content }) => content).join("");
  assert.ok(named.length > 40_000 && named.length < 49_000, String(named.length));
  const long = sideChatHistory([say("user", "", { attachments: [photo("page.jpg")] }), say("assistant", "a".repeat(500)), say("user", "b".repeat(500))], 1000);
  assert.deepEqual(sideChatTurns(long, true)[0], { role: "user", content: [shown("page.jpg")] });
});

test("Gemma 4 gets the first picture of the main chat before its question, unless another file came with it", () => {
  const order = (...first: unknown[]) =>
    sideChatTurns(
      sideChatHistory([
        say("user", "What is this?", { attachments: first }),
        say("assistant", "A cat"),
        say("user", "And this?", { attachments: [photo("b.jpg")] }),
      ]),
      true,
      true,
    ).flatMap(({ content }) => (typeof content === "string" ? [] : [content.map(({ type }) => type)]));
  assert.deepEqual(order(photo("a.jpg")), [["image_url", "text"], ["text", "image_url"]]);
  const paper = { name: "plan.md", content: [{ type: "text", text: "Friday" }] };
  for (const other of [paper, photo("c.jpg")]) assert.deepEqual(order(photo("a.jpg"), other)[0][0], "text");
});

test("a side chat still answering saves its question, and on leaving the answer so far", () => {
  const user = { message: { id: "u" } };
  const reply = (type: string, reason?: string) => ({ parentId: "u", message: { id: "a", status: { type, ...(reason ? { reason } : {}) } } });
  const repo = { headId: "a", messages: [user, reply("running")] };
  assert.deepEqual(repoWhileRunning(repo), { headId: "u", messages: [user] });
  assert.deepEqual(repoWhileRunning(repo, true), { headId: "a", messages: [user, reply("incomplete", "cancelled")] });
});

test("a side chat read back from storage has real dates again", () => {
  const createdAt = new Date(1);
  const repo = { headId: "u", messages: [{ parentId: null, message: { id: "u", createdAt } }] };
  assert.deepEqual(repoWithDates(JSON.parse(JSON.stringify(repo))), repo);
  assert.deepEqual(repoWithDates(repo), repo);
});

test("a side chat reads only its own chat, once, and is never saved or published as the chat on screen", () => {
  const panel = readSrc("features/chat/components/side-chat.tsx");
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const run = readSrc("features/chat/api/chat-adapter.ts").split("export function createOpenAIStreamAdapter")[1];
  const snapshot = run.indexOf("const sideContext = options.side?.context() ?? [];");
  assert.ok(snapshot > 0 && snapshot < run.indexOf("await "));
  assert.match(panel, /\.chat === chatRef\.current\s*\? sideChatHistory\(mainThreadMessages\(\)\)\s*: \[\]/);
  assert.match(run, /await rememberSideChatProject\(\s*resolvedThreadId,\s*options\.side\.chat\(\),\s*besideProjectIdAtSend,\s*creationClaim\?\.projectId,\s*\)[\s\S]*const readThreadRecord = /);
  assert.match(panel, /detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}/);
  assert.match(panel, /if \(tab\) titled = tab\.customTitle;/);
  assert.match(panel, /shareLevelWithSideChat\(\(\) =>\s*shown\(\) \? aui\.threadListItem\(\)\.getState\(\)\.remoteId : undefined,?\s*\)/);
  assert.match(panel, /if \(threadId\) forgetChatPermissions\(threadId\);/);
  assert.equal(panel.match(/switchSideChat\(tabId, aui\.threadListItem\(\)\.getState\(\)\.remoteId, /g)?.length, 2);
  assert.match(provider, /\{detached \? null : <ThreadScopedSettingsSync enabled=\{ownsActiveChat\} \/>\}/);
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
