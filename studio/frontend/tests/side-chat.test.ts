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
const { askInSideChat, followMainThread, sendToMainChat, setMainChat, takeSideChatQuotes, threadOfChat } = await import("../src/features/chat/side-chat-return.ts");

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

const { sentTokens, tokensAtMost, withLongerFiles } = await import("../src/features/chat/lib/side-chat.ts");

test("only a file that was cut gets longer, nothing else changes, and the room is never exceeded", () => {
  let seed = 1;
  const pick = <T,>(items: T[]) => items[(seed = (seed * 48_271) % 2_147_483_647) % items.length];
  let words = 0;
  const text = (size: number, letter = "w") => Array.from({ length: Math.ceil(size / 40) }, () => `<${words++}>`.padEnd(40, letter)).join("");
  const marks = (content: string) => content.match(/<\d+>/g) ?? [];
  let longer = 0;
  for (let chat = 0; chat < 150; chat++) {
    const files: string[][] = [];
    const messages = Array.from({ length: pick([2, 7, 40]) }, (_, index) => {
      files.push(Array.from({ length: index % 2 ? 0 : pick([0, 0, 1, 1, 3]) }, () => text(pick([400, 11_960, 30_000, 200_000]), pick(["w", "7", "字", "я"]))));
      return say(index % 2 ? "assistant" : "user", text(pick([40, 800, 4_000, 30_000])), {
        attachments: files[index].map((file) => ({ name: "a.txt", content: [{ type: "text", text: file }] })),
      });
    });
    const usual = sideChatHistory(messages);
    const had = new Set(usual.flatMap(({ content }) => marks(content)));
    const cuts = files.some((sent) => {
      const inFiles = marks(sent.join(""));
      return inFiles.some((mark) => had.has(mark)) && !inFiles.every((mark) => had.has(mark));
    });
    for (const tokens of [0, 4_000, 16_000, 60_000, 200_000]) {
      const context = withLongerFiles(usual, messages, tokens);
      const kept = context.flatMap(({ content }) => marks(content));
      assert.equal(new Set(kept).size, kept.length);
      assert.deepEqual([...had].filter((mark) => !kept.includes(mark)), []);
      const inFiles = new Set(marks(files.flat().join("")));
      assert.deepEqual(kept.filter((mark) => !had.has(mark) && !inFiles.has(mark)), []);
      if (!cuts) assert.deepEqual(context, usual);
      if (JSON.stringify(context) === JSON.stringify(usual)) continue;
      longer++;
      assert.deepEqual(context.map(({ role }) => role), usual.map(({ role }) => role));
      assert.ok(tokensAtMost(context.map(({ content }) => content).join("")) <= tokens);
    }
  }
  assert.ok(longer > 100, String(longer));
});

test("tables, sequences and codes never cost over half more than the room they are given", () => {
  const counted: [string, number][] = [
    ["p,x,s,n,t,p,f,c,n,k\n", 20],
    ["y\tn\ty\tn\tn\ty\n", 12],
    ["1 0 0 7 3 0 2\n", 14],
    ["        1 gatcctccat atacaacggt atctccacct caggtttaga\n", 25],
    ["gatcctccatatacaacggtatctccacctcaggtttagatctcaacaacggaaccattg\n", 31],
    ["qzjxkvbwyp ", 7.1],
    ["gct ", 2],
    ["gctgctgct ", 6],
    [" \t \t \t \t1\n", 10],
    ["900\t\t\t\t\t\t\t\t\n", 12],
    [`900${" ".repeat(128)}\n`, 12],
    ["ይህ የኪራይ ውል ነው። ", 33],
    ["ຜູ້ເຊົ່າຈ່າຍຄ່າເຊົ່າ ", 53],
    ["🏠💶📅✅🔑🧾 ", 22],
    ["user_k3v9qz7tm2xw,ok\n", 15],
    ["⣿⡇⢸⣀⠤⠒\n", 19],
    ["▂▅▃▇▁▆▄▂▅▁\n", 20],
  ];
  for (const [text, tokens] of counted) assert.ok(tokensAtMost(text.repeat(50)) * 1.5 >= tokens * 50, text);
  assert.ok(tokensAtMost("The tenant pays a late fee of 47 euros. ".repeat(50)) < 12 * 50 * 1.5);
});

test("a file far too long for the room is never read to its end", () => {
  const text = "The rent is due. ".repeat(60_000);
  const file = { name: "lease.txt", content: [{ type: "text", text }] };
  const messages = [say("user", "See", { attachments: [file] }), say("assistant", "A lease.")];
  const usual = sideChatHistory(messages);
  let longest = 0;
  const { matchAll } = String.prototype;
  String.prototype.matchAll = function (this: string, pattern: RegExp) {
    longest = Math.max(longest, this.length);
    return matchAll.call(this, pattern);
  };
  try {
    for (const tokens of [-Infinity, 0]) assert.equal(withLongerFiles(usual, messages, tokens), usual);
    assert.equal(longest, 0);
    assert.ok(withLongerFiles(usual, messages, 8_000)[0].content.length > 15_000);
    assert.ok(longest < 100_000, String(longest));
  } finally {
    String.prototype.matchAll = matchAll;
  }
});

test("a file whose message the history only just reaches is lengthened too", () => {
  const file = "The rent is due. ".repeat(2_800);
  const typed = `${"cut away ".repeat(100)}What is the late fee?`;
  const messages = [
    say("user", typed, { attachments: [{ name: "lease.txt", content: [{ type: "text", text: file }] }] }),
    say("assistant", "a".repeat(30_000)),
    say("user", "And then?"),
    say("assistant", "b".repeat(30_000)),
  ];
  const usual = sideChatHistory(messages);
  assert.equal(usual[0].content.length, 200);
  const [asked, ...rest] = withLongerFiles(usual, messages, 60_000);
  assert.ok(asked.content.includes(file));
  assert.equal(asked.content.split("cut away").length, usual[0].content.split("cut away").length);
  assert.ok(asked.content.endsWith("What is the late fee?"));
  assert.deepEqual(rest, usual.slice(1));
  assert.deepEqual(withLongerFiles(usual, messages, 20_000), usual);
  const room = tokensAtMost(usual.map(({ content }) => content).join("")) + 1_000;
  const [some] = withLongerFiles(usual, messages, room);
  assert.ok(some.content.length > 1_500 && some.content.length < 6_000, String(some.content.length));
});

test("a longer file does not bring back typed text that was cut", () => {
  const typed = Array.from({ length: 2_500 }, (_, index) => `w${index}`.padEnd(8)).join("");
  const file = "The rent is due. ".repeat(3_000);
  const messages = [say("user", typed, { attachments: [{ name: "lease.txt", content: [{ type: "text", text: file }] }] })];
  const usual = sideChatHistory(messages);
  const words = ([{ content }]: { content: string }[]) => content.match(/w\d+/g);
  const longer = withLongerFiles(usual, messages, 60_000);
  assert.ok(longer[0].content.includes(file));
  assert.deepEqual(words(longer), words(usual));
});

test("a longer file keeps the typed text that is there, also around a mark like the one for a cut", () => {
  const typed = `${Array.from({ length: 2_500 }, (_, index) => `w${index}`.padEnd(8)).join("")}\n[…]\nConclusion.`;
  const attachments = ["a.txt", "b.txt"].map((name) => ({ name, content: [{ type: "text", text: "The rent is due. ".repeat(1_800) }] }));
  const messages = [say("user", typed, { attachments })];
  const usual = sideChatHistory(messages);
  const words = ([{ content }]: { content: string }[]) => content.match(/w\d+/g)!;
  const longer = withLongerFiles(usual, messages, 60_000);
  assert.notEqual(longer, usual);
  assert.ok(words(usual).length > 100);
  assert.deepEqual(words(longer), words(usual));
  assert.ok(longer[0].content.endsWith("\n[…]\nConclusion."));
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
  assert.match(adapter, /\/gemma-\?4\/i\.test\(params\.checkpoint\);\s*outboundMessages = \[\s*\.\.\.sideChatTurns\(history, seesPictures, firstPictureLeads\)/);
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
  assert.match(panel, /\.chat === chatRef\.current && !tabSideChatCopy\(tabId\)\s*\? mainThreadMessages\(\)\s*: \[\]/);
  assert.match(panel, /sideChatHistory\(readMessages\(\)\)/);
  assert.match(run, /await rememberSideChatProject\(\s*resolvedThreadId,\s*options\.side\.chat\(\),\s*besideProjectIdAtSend,\s*creationClaim\?\.projectId,\s*\)[\s\S]*const readThreadRecord = /);
  assert.match(panel, /detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}/);
  assert.match(panel, /if \(tab\) titled = tab\.customTitle;/);
  assert.match(panel, /shareLevelWithSideChat\(\(\) =>\s*shown\(\) \? aui\.threadListItem\(\)\.getState\(\)\.remoteId : undefined,?\s*\)/);
  assert.match(panel, /if \(threadId\) forgetChatPermissions\(threadId\);/);
  assert.equal(panel.match(/switchSideChat\(tabId, aui\.threadListItem\(\)\.getState\(\)\.remoteId, /g)?.length, 3);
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

test("the chat beside a side chat is known by the id its files are stored under", () => {
  const known = () => ["single:new", "single:nonce", "single:saved", "single:other"].map((chat) => threadOfChat(chat));
  followMainThread("single:new", "item-1", null);
  assert.deepEqual(known(), [null, "nonce", "saved", "other"]);
  followMainThread("single:new", "item-1", "first");
  assert.deepEqual(known(), ["first", "nonce", "saved", "other"]);
  followMainThread("single:nonce", "item-1", "first");
  followMainThread("single:nonce", "item-2", null);
  followMainThread("single:nonce", "item-2", "second");
  followMainThread("single:other", "item-2", "second");
  assert.deepEqual(known(), ["first", "second", "saved", "other"]);
  followMainThread("single:other", "other", "other");
  assert.deepEqual(known(), ["first", "second", "saved", "other"]);
  followMainThread("single:saved", "item-3", null);
  followMainThread("single:saved", "item-3", "saved");
  followMainThread("single:new", "item-4", null);
  assert.deepEqual(known(), [null, "second", "saved", "other"]);
});

test("longer results use only the room left by retained turns and pictures", () => {
  const output = "1, 23, 45, 67, 89\n".repeat(220);
  const second = output.replaceAll("89", "98");
  const [tool, other] = [output, second].map((text) => ({ type: "tool-call", toolName: "python", result: { text } }));
  const messages = [
    say("user", "Check my figures", { attachments: [{ name: "chart.jpg", content: [{ type: "image", image: "data:image/jpeg;base64,A" }] }] }),
    { role: "assistant", content: [tool, other, { type: "text", text: "Amounts in euros." }] },
    say("user", "And last year?"),
  ];
  const usual = sideChatHistory(messages);
  const cost = (history: typeof usual) => sentTokens(sideChatTurns(history, true));
  for (const limit of [0, cost(usual)]) assert.deepEqual(withLongerFiles(usual, messages, limit, true), usual);
  const room = cost(usual) + 1500;
  const more = withLongerFiles(usual, messages, room, true);
  assert.ok(cost(more) > cost(usual) && cost(more) <= room);
  assert.deepEqual(more[0], usual[0]);
  assert.deepEqual(more[2], usual[2]);
  assert.ok(more[1].content.endsWith("Amounts in euros."));
  assert.equal(more[1].content.split("\n[…]\n").length, 3);
  const { content } = withLongerFiles(usual, messages, 32000, true)[1];
  assert.ok(content.includes(output.trim()) && content.indexOf(second.trim()) > content.indexOf(output.trim()));
});

test("many long results add no more than the history may hold, and a cut stays put as the room shrinks a little", () => {
  const result = (text: string) => say("assistant", "", { content: [{ type: "tool-call", toolName: "python", result: { text } }] });
  const rows = (count: number) => Array.from({ length: count }, (_, i) => `| ${i} | flat ${i} | ${i * 7} |\n`).join("");
  const size = (history: ReturnType<typeof sideChatHistory>) => history.reduce((sum, { content }) => sum + content.length, 0);
  const many = Array.from({ length: 25 }, () => [say("user", "And now?"), result(rows(900))]).flat();
  const usual = sideChatHistory(many);
  const grown = size(withLongerFiles(usual, many, 1e6)) - size(usual);
  assert.ok(grown > 20_000 && grown <= 48_000, String(grown));
  const one = [say("user", "And now?"), result(rows(900))];
  const cuts = Array.from({ length: 20 }, (_, i) => withLongerFiles(sideChatHistory(one), one, 9_000 - i * 150)[1].content);
  assert.ok(cuts[0].length > 7_000 && cuts[0].includes("[…]"));
  assert.ok(new Set(cuts).size <= 3, String(new Set(cuts).size));
});

test("a turn that was cut as a whole gets no longer results", () => {
  const long = { type: "tool-call", toolName: "python", result: { text: "1, 23, 45\n".repeat(900) } };
  for (const before of [[], [say("user", "word ".repeat(4_600)), say("assistant", "word ".repeat(4_600))]]) {
    const turn = say("assistant", "", { content: [long, { type: "text", text: "word ".repeat(before.length ? 300 : 5_000) }] });
    const messages = [say("user", "Check"), turn, ...before];
    const usual = sideChatHistory(messages);
    assert.deepEqual(withLongerFiles(usual, messages, 1e6), usual);
  }
});
