// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

const RENDER_TIMEOUT_MS = 120_000;

const RENDER_MESSAGES = String.raw`
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  ThreadPrimitive,
  useExternalStoreRuntime,
} from "@assistant-ui/react";
import { createSsrServer } from "./tests/helpers/vite-ssr.ts";

const vite = await createSsrServer();
const { MarkdownText } = await vite.ssrLoadModule(
  "/src/components/assistant-ui/markdown-text.tsx",
);
const Assistant = () =>
  createElement(MessagePrimitive.Parts, {
    components: { Text: MarkdownText, Reasoning: MarkdownText },
  });
function Harness({ message }) {
  const runtime = useExternalStoreRuntime({
    messages: [message],
    convertMessage: (m) => m,
    isRunning: false,
    onNew: async () => {},
  });
  return createElement(
    AssistantRuntimeProvider,
    { runtime },
    createElement(ThreadPrimitive.Messages, {
      components: { AssistantMessage: Assistant },
    }),
  );
}
const messages = JSON.parse(process.env.MESSAGES);
const html = messages.map((message) =>
  renderToStaticMarkup(createElement(Harness, { message })),
);
process.stdout.write(JSON.stringify(html), () => process.exit(0));
`;

type Part = { type: string; [key: string]: unknown };

const COMPLETE = { type: "complete", reason: "stop" };
const SOURCE: Part = {
  type: "source",
  sourceType: "url",
  id: "s1",
  url: "https://example.com",
  title: "Example",
};

function message(content: Part[], status: object, incomplete?: string): object {
  return {
    id: "m1",
    role: "assistant",
    content,
    status,
    metadata: incomplete
      ? { custom: { incomplete: { reason: incomplete } } }
      : {},
  };
}

async function render(messages: object[]): Promise<string[]> {
  const { stdout } = await execFileAsync(
    process.execPath,
    ["--experimental-strip-types", "--input-type=module", "--eval", RENDER_MESSAGES],
    {
      cwd: process.cwd(),
      env: { ...process.env, MESSAGES: JSON.stringify(messages) },
      maxBuffer: 10_000_000,
      timeout: RENDER_TIMEOUT_MS,
    },
  );
  return JSON.parse(stdout) as string[];
}

test("finished replies render as written; cut replies are still repaired", async () => {
  const text = (value: string): Part => ({ type: "text", text: value });
  const reasoning = (value: string): Part => ({
    type: "reasoning",
    text: value,
  });
  const [
    finished,
    finishedBackTick,
    finishedThinking,
    lengthLive,
    lengthReloaded,
    lengthWithSource,
    stopped,
    stoppedThinking,
    finishedComparison,
    finishedRanges,
    finishedLessThan,
    finishedThinkingLessThan,
    stoppedTag,
    stoppedLessThan,
    finishedJapanese,
    cutJapanese,
  ] = await render([
    message(
      [text("Fields marked with an asterisk (*) are required.")],
      COMPLETE,
    ),
    message([text("Press the ` key to open the console.")], COMPLETE),
    message([reasoning("Match *.pyc files."), text("Done.")], COMPLETE),
    message([text("Then **bol")], COMPLETE, "length"),
    message(
      [text("Then **bol")],
      { type: "incomplete", reason: "length" },
      "length",
    ),
    message([text("Then **bol"), SOURCE], COMPLETE, "length"),
    message(
      [text("call `foo(")],
      { type: "incomplete", reason: "cancelled" },
      "cancelled",
    ),
    message(
      [reasoning("so **maybe")],
      { type: "incomplete", reason: "cancelled" },
      "cancelled",
    ),
    message([text("- >= 16 GB of RAM")], COMPLETE),
    message([text("It takes 5~10 minutes and uses 20~30 GB.")], COMPLETE),
    message(
      [
        text(
          "Since a<b and b<c, it follows that a<c.\n\nThe answer is **42**.\n\n<div cla\n\nPress <kbd>x</kbd><br>to continue.\nUse <your name and press Enter.",
        ),
      ],
      COMPLETE,
    ),
    message(
      [
        reasoning("The loop runs while i<n, so it takes n steps."),
        text("Done."),
      ],
      COMPLETE,
    ),
    message(
      [text("See the box <div cla")],
      { type: "incomplete", reason: "cancelled" },
      "cancelled",
    ),
    message(
      [text("Since a<b and b<c, it follows that a<c. Therefore the answer")],
      { type: "incomplete", reason: "cancelled" },
      "cancelled",
    ),
    message([text("睡眠には**「休息」**が大切です。")], COMPLETE),
    message([text("睡眠には**「休")], COMPLETE, "length"),
  ]);

  assert.match(finished, /asterisk \(\*\) are required\./);
  assert.doesNotMatch(finished, /<em/);
  assert.match(finishedBackTick, /Press the ` key to open the console\./);
  assert.doesNotMatch(finishedBackTick, /inline-code/);
  assert.match(finishedThinking, /Match \*\.pyc files\./);
  assert.doesNotMatch(finishedThinking, /<em/);

  for (const cut of [lengthLive, lengthReloaded, lengthWithSource]) {
    assert.match(cut, /data-streamdown="strong"[^>]*>bol</);
  }
  assert.match(stopped, /data-streamdown="inline-code"/);
  assert.match(stoppedThinking, /data-streamdown="strong"[^>]*>maybe</);
  assert.match(finishedComparison, /&gt;= 16 GB of RAM/);
  assert.doesNotMatch(finishedComparison, /blockquote/);
  assert.match(finishedRanges, /5~10 minutes and uses 20~30 GB\./);
  assert.doesNotMatch(finishedRanges, /<del|strikethrough/);
  assert.match(
    finishedLessThan,
    /Since a&lt;b and b&lt;c, it follows that a&lt;c\./,
  );
  assert.match(finishedLessThan, /The answer is <span[^>]*>42</);
  assert.match(finishedLessThan, /&lt;div cla/);
  assert.match(finishedLessThan, /<kbd>x<\/kbd><br\/>to continue/);
  assert.match(finishedLessThan, /Use &lt;your name and press Enter\./);
  assert.match(finishedThinkingLessThan, /while i&lt;n, so it takes n steps\./);
  assert.match(stoppedTag, /See the box/);
  assert.doesNotMatch(stoppedTag, /&lt;div/);
  assert.match(stoppedLessThan, /it follows that a&lt;c\./);
  assert.match(stoppedLessThan, /Therefore the answer/);
  assert.match(finishedJapanese, /data-streamdown="strong"[^>]*>「休息」<\/span>が大切です。/);
  assert.match(cutJapanese, /data-streamdown="strong"[^>]*>「休</);
});
