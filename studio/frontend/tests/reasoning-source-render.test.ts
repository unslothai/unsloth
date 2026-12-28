// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

// 120 s: a 30 s cap failed unrelated Windows PRs; the cap only stops a hung child.
const RENDER_TIMEOUT_MS = 120_000;

// Vite's Markdown plugins keep close hooks alive after SSR, so render in a child process that exits: one process serves all cases.
const RENDER_CASES = String.raw`
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  AssistantRuntimeProvider,
  useLocalRuntime,
} from "@assistant-ui/react";
import { createSsrServer } from "./tests/helpers/vite-ssr.ts";

const vite = await createSsrServer();
const { MarkdownTextSource } = await vite.ssrLoadModule(
  "/src/components/assistant-ui/markdown-text.tsx",
);
const { ReasoningTranscriptIndex } = await vite.ssrLoadModule(
  "/src/components/assistant-ui/reasoning-transcript-index.ts",
);
const { ReasoningTranscript } = await vite.ssrLoadModule(
  "/src/components/assistant-ui/reasoning-transcript.tsx",
);
const { useChatRuntimeStore } = await vite.ssrLoadModule(
  "/src/features/chat/index.ts",
);
const adapter = { async *run() {} };
function Harness({ component, ...props }) {
  const runtime = useLocalRuntime(adapter);
  return createElement(
    AssistantRuntimeProvider,
    { runtime },
    createElement(component, props),
  );
}
const render = (component, props) =>
  renderToStaticMarkup(createElement(Harness, { component, ...props }));
const NEWLINE = String.fromCharCode(10);

const cases = {
  withoutPartScope: () => [
    render(MarkdownTextSource, {
      messageId: "reasoning-group-message",
      sourceText: "Group-scoped **reasoning page**",
      streaming: false,
    }),
  ],
  lineBreaks: () => [true, false].map((streaming) =>
    render(MarkdownTextSource, {
      messageId: "line-breaks",
      sourceText: ["Kind regards,", "**Anna Miller**", "12 Hill Street"].join(NEWLINE),
      streaming,
    }),
  ),
  boundedBoldTrace: () => {
    const text = "**" + "first ".repeat(950) + "<your name [optional " + "last ".repeat(5500) + "done**";
    return new ReasoningTranscriptIndex().update([text]).map((row) =>
      render(MarkdownTextSource, {
        messageId: "bounded-trace",
        sourceText: row.renderText ?? row.text,
        streaming: false,
      }),
    );
  },
  reasoningTail: () => {
    const documents = [[
      "The loop runs while i<n, so it takes n steps.",
      "Use <your name [optional",
      "So the **answer** is 42.",
      "See the box <div cla [optional",
    ].join(NEWLINE + NEWLINE)];
    return [true, false].map((streaming) =>
      render(ReasoningTranscript, {
        documents,
        indexKey: "trace",
        messageId: "trace",
        messageHasRenderableRenderHtmlTool: false,
        streaming,
      }),
    );
  },
  // Last: it changes the store's initial state, which static renders read.
  withRenderHtmlSibling: () => {
    Object.assign(useChatRuntimeStore.getInitialState(), {
      artifactsEnabled: true,
      collapseHtmlArtifacts: true,
      loadedIsDiffusion: false,
    });
    return [
      render(MarkdownTextSource, {
        messageHasRenderableRenderHtmlTool: true,
        messageId: "reasoning-group-message",
        sourceText: [
          "\`\`\`html",
          "<!DOCTYPE html>",
          "<html><body>reasoning HTML fence</body></html>",
          "\`\`\`",
        ].join(NEWLINE),
        streaming: false,
      }),
    ];
  },
};
const results = {};
for (const [name, run] of Object.entries(cases)) {
  try {
    results[name] = { html: run() };
  } catch (error) {
    results[name] = { error: String(error?.stack ?? error) };
  }
}
process.stdout.write(JSON.stringify(results), () => process.exit(0));
`;

type Results = Record<string, { html?: string[]; error?: string }>;

const rendered: Promise<Results> = execFileAsync(
  process.execPath,
  ["--experimental-strip-types", "--input-type=module", "--eval", RENDER_CASES],
  {
    cwd: process.cwd(),
    maxBuffer: 10_000_000,
    timeout: RENDER_TIMEOUT_MS,
  },
).then(({ stdout }) => JSON.parse(stdout));
// Each test awaits it and reports the failure itself.
rendered.catch(() => undefined);

async function htmlOf(name: string): Promise<string[]> {
  const { html, error } = (await rendered)[name];
  assert.equal(error, undefined);
  assert.ok(html);
  return html;
}

test("source Markdown renders in an assistant root scope without a message part", async () => {
  const [html] = await htmlOf("withoutPartScope");

  assert.match(html, /Group-scoped/);
  assert.match(
    html,
    /<span[^>]+data-streamdown="strong"[^>]*>reasoning page<\/span>/,
  );
});

test("each line of a reply starts a new line, also while it is written", async () => {
  for (const html of await htmlOf("lineBreaks")) {
    assert.match(
      html,
      /Kind regards,<br\/>\s*<span[^>]*>Anna Miller<\/span><br\/>\s*12 Hill Street/,
    );
  }
});

test("source Markdown suppresses a duplicate HTML card when render_html is present", async () => {
  const [html] = await htmlOf("withRenderHtmlSibling");

  assert.match(html, /data-streamdown="code-block"/);
  assert.match(html, /reasoning HTML fence/);
  assert.doesNotMatch(html, /Open HTML preview preview/);
});

test("a finished long trace keeps bold across its bounded fragments", async () => {
  const fragments = await htmlOf("boundedBoldTrace");
  assert.ok(fragments.length >= 4);
  assert.match(fragments[0], /&lt;your name/);
  for (const html of fragments) {
    assert.match(html, /data-streamdown="strong"/);
    assert.doesNotMatch(html, /\*\*/);
  }
});

test("reasoning keeps settled prose and repairs only its live tail", async () => {
  const [live, finished] = await htmlOf("reasoningTail");
  for (const html of [live, finished]) {
    assert.match(html, /while i&lt;n, so it takes n steps\./);
    assert.match(html, /Use &lt;your name \[optional/);
    assert.match(html, /data-streamdown="strong"[^>]*>answer<\/span>/);
    assert.match(html, /See the box/);
  }
  assert.doesNotMatch(live, /&lt;div cla/);
  assert.match(finished, /&lt;div cla \[optional<\/p>/);
});
