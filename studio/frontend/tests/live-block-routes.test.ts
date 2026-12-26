// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";

import { readSrc } from "./helpers/kit.ts";

const execFileAsync = promisify(execFile);

const RENDER_TIMEOUT_MS = 120_000;

// Vite's Markdown plugins keep close hooks alive, so a child process renders every case and exits.
const RENDER_REPLIES = String.raw`
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  ThreadPrimitive,
  useExternalStoreRuntime,
} from "@assistant-ui/react";
import { DOMParser, XMLSerializer } from "@xmldom/xmldom";
import { createSsrServer } from "./tests/helpers/vite-ssr.ts";

const vite = await createSsrServer();
const { MarkdownText } = await vite.ssrLoadModule("/src/components/assistant-ui/markdown-text.tsx");
const { LiveReplyProvider } = await vite.ssrLoadModule("/src/features/chat/live/live-reply.tsx");
const { DetachedChatContext } = await vite.ssrLoadModule("/src/features/chat/runtime-provider.tsx");
// Node has neither. Set last: other modules take them as a sign of a browser.
Object.assign(globalThis, { DOMParser, XMLSerializer });

const ReplyText = () => createElement(LiveReplyProvider, null, createElement(MarkdownText));
const Assistant = () =>
  createElement(MessagePrimitive.Parts, { components: { Text: ReplyText, Reasoning: MarkdownText } });
function Harness({ message, sideChat }) {
  const runtime = useExternalStoreRuntime({
    messages: [message],
    convertMessage: (m) => m,
    isRunning: message.status.type === "running",
    onNew: async () => {},
  });
  const thread = createElement(ThreadPrimitive.Messages, { components: { AssistantMessage: Assistant } });
  return createElement(
    DetachedChatContext.Provider,
    { value: sideChat },
    createElement(AssistantRuntimeProvider, { runtime }, thread),
  );
}
const html = {};
for (const [name, reply] of Object.entries(JSON.parse(process.env.REPLIES))) {
  html[name] = renderToStaticMarkup(createElement(Harness, reply));
}
process.stdout.write(JSON.stringify(html), () => process.exit(0));
`;

type Part = { type: string; [key: string]: unknown };
type Reply = { message: object; sideChat: boolean };

const COMPLETE = { type: "complete", reason: "stop" };
const STOPPED = { type: "incomplete", reason: "cancelled" };
const RUNNING = { type: "running" };

const text = (value: string): Part => ({ type: "text", text: value });
const TOOL: Part = { type: "tool-call", toolCallId: "t1", toolName: "python", args: {}, argsText: "{}" };

function reply(
  content: Part[],
  { status = COMPLETE as object, mark = true, sideChat = false } = {},
): Reply {
  const custom = {
    ...(mark ? { liveReplies: "drawings" } : {}),
    ...(status === STOPPED ? { incomplete: { reason: "cancelled" } } : {}),
  };
  return { message: { id: "m1", role: "assistant", content, status, metadata: { custom } }, sideChat };
}

const SVG = '<svg viewBox="0 0 100 60"><title>Way</title><circle cx="50" cy="30" r="20"/></svg>';
const HIDDEN = '<svg viewBox="0 0 9 9"><rect width="9" height="9"><text>Hi</text></rect></svg>';
const fence = (source: string, info = "svg live", run = "```") => `${run}${info}\n${source}\n${run}`;
const open = (source: string) => `\`\`\`svg live\n${source}`;

const WAYS: Record<string, string> = {
  "a space": fence(SVG),
  "a dash": fence(SVG, "svg-live"),
  "a colon": fence(SVG, "svg:live"),
  "capitals and later words": fence(SVG, "SVG Live big"),
  "html for a drawing": fence(SVG, "html live"),
  "xml for a drawing": fence(SVG, "xml live"),
  "four backticks": fence(SVG, "svg live", "````"),
  tildes: fence(SVG, "svg live", "~~~"),
  "an indent": `  ${fence(SVG).replaceAll("\n", "\n  ")}`,
  "a list": `1. Look:\n\n   ${fence(SVG).replaceAll("\n", "\n   ")}\n\n2. Next`,
  "a list, joined": `- ${fence(SVG, "svg-live").replaceAll("\n", "\n  ")}`,
  "a quote": `> ${fence(SVG).replaceAll("\n", "\n> ")}`,
  "a reply handled as one piece": `See [the docs][d].\n\n${fence(SVG)}\n\n[d]: https://example.com`,
  "no closing line": open(SVG),
};
const MIXED = [fence("print(1)", "python"), fence(SVG), WAYS["a list"], fence(HIDDEN), fence("", "svg live")].join("\n\n");

const CASES: Record<string, Reply> = {
  thinking: reply([{ type: "reasoning", text: fence(SVG) }, text("Done.")]),
  "stopped inside": reply([text(`${fence(SVG)}\n\n${open(SVG.slice(0, 60))}`)], { status: STOPPED }),
  "stopped inside a list": reply([text(`- Look:\n\n  ${open(SVG.slice(0, 60)).replaceAll("\n", "\n  ")}`)], { status: STOPPED }),
  "stopped inside a broken one": reply([text(open(HIDDEN))], { status: STOPPED }),
  "before a tool call": reply([text(WAYS["a list"]), TOOL], { status: RUNNING }),
  "still written": reply([text(WAYS["a list"])], { status: RUNNING }),
  unreadable: reply([text(fence("not a drawing"))]),
  "hidden part": reply([text(fence(HIDDEN))]),
  "hidden part in a side chat": reply([text(fence(HIDDEN))], { sideChat: true }),
  mixed: reply([text(MIXED)]),
  "mixed without the mark": reply([text(MIXED)], { mark: false }),
};
for (const [name, source] of Object.entries(WAYS)) {
  CASES[`way: ${name}`] = reply([text(source)]);
  CASES[`unmarked: ${name}`] = reply([text(source)], { mark: false });
}

const rendered: Promise<Record<string, string>> = execFileAsync(
  process.execPath,
  ["--experimental-strip-types", "--input-type=module", "--eval", RENDER_REPLIES],
  {
    cwd: process.cwd(),
    env: { ...process.env, REPLIES: JSON.stringify(CASES) },
    maxBuffer: 20_000_000,
    timeout: RENDER_TIMEOUT_MS,
  },
).then(({ stdout }) => JSON.parse(stdout));
// Each test awaits it and reports the failure itself.
rendered.catch(() => undefined);

const count = (html: string, pattern: RegExp) => html.match(pattern)?.length ?? 0;
const pictures = (html: string) => count(html, /<img[^>]* src="data:image\/svg\+xml/g);
const code = (html: string) => count(html, /data-streamdown="code-block"/g);
const snippets = (html: string) => count(html, /data-chat-snippet=/g);
const FIX = /Fix with the model/;

test("every way to write a live block gives one picture and no code", async () => {
  const html = await rendered;
  for (const name of Object.keys(WAYS)) {
    const seen = html[`way: ${name}`];
    assert.deepEqual([pictures(seen), code(seen)], [1, 0], name);
    assert.match(seen, /alt="Way"/, name);
  }
});

test("without the mark, and in thinking, the same text stays code", async () => {
  const html = await rendered;
  for (const name of [...Object.keys(WAYS).map((way) => `unmarked: ${way}`), "thinking"]) {
    assert.equal(count(html[name], /class="aui-live/g), 0, name);
    assert.equal(code(html[name]), 1, name);
  }
});

test("the block a stopped reply was cut off in shows its code, the others their drawing", async () => {
  const html = await rendered;
  assert.deepEqual([pictures(html["stopped inside"]), code(html["stopped inside"])], [1, 1]);
  assert.equal(pictures(html["stopped inside a list"]), 0);
  for (const name of ["stopped inside", "stopped inside a list", "stopped inside a broken one"]) {
    assert.equal(count(html[name], /The reply ended before this was finished\./g), 1, name);
    assert.doesNotMatch(html[name], FIX, name);
  }
});

test("a finished part before a tool call shows its drawing, and one that is still written doesn't yet", async () => {
  const html = await rendered;
  assert.equal(pictures(html["before a tool call"]), 1);
  assert.equal(pictures(html["still written"]), 0);
  assert.match(html["still written"], /Generating…/);
});

test("a drawing that can't be shown gives its reason, its code and Fix, in side chats too", async () => {
  const html = await rendered;
  assert.match(html.unreadable, /This drawing can&#x27;t be read/);
  assert.match(html["hidden part"], /Part of this drawing wouldn&#x27;t show/);
  assert.match(html["hidden part in a side chat"], /Part of this drawing/);
  for (const name of ["unreadable", "hidden part", "hidden part in a side chat"]) {
    assert.deepEqual([pictures(html[name]), code(html[name])], [0, 1], name);
    assert.match(html[name], FIX, name);
  }
});

test("\"Show in chat\" counts as many blocks as without live replies", async () => {
  const html = await rendered;
  assert.equal(pictures(html.mixed), 2);
  assert.equal(snippets(html.mixed), snippets(html["mixed without the mark"]));
  for (const name of Object.keys(WAYS)) {
    assert.equal(snippets(html[`way: ${name}`]), snippets(html[`unmarked: ${name}`]), name);
  }
});

test("only the text parts of a reply can hold live blocks", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.equal(count(thread, /<LiveReplyProvider>/g), 1);
  assert.match(thread, /const ReplyText: FC = \(\) => \(\s*<LiveReplyProvider>\s*<MarkdownText \/>/);
  assert.equal(count(thread, /Text: ReplyText,/g), 1);
});
