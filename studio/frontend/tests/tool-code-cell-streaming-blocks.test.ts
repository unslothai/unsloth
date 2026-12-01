// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// #20376: while a model writes a long script into a tool call, the card pins its box to the bottom on
// every publish. With the script as one text node that re-laid out every line each time and froze
// WebKitGTK for seconds. The streaming card now renders the whole script in line-aligned blocks, so a
// new token changes one block; nothing is hidden or shortened.
import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import type * as ToolCodeCellModule from "../src/components/assistant-ui/tool-code-cell.tsx";
import * as escapeBidi from "../src/lib/escape-bidi-controls.ts";
import * as markdownPlugins from "../src/lib/markdown-plugins.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { ToolCodeCell, streamingBlocks, STREAMING_BLOCK_LINES } = loadWithStubs<typeof ToolCodeCellModule>(
  new URL("../src/components/assistant-ui/tool-code-cell.tsx", import.meta.url),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/lib/copy-to-clipboard": { copyToClipboard: async () => false },
    "@/lib/escape-bidi-controls": escapeBidi,
    "@/lib/markdown-plugins": markdownPlugins,
    "@/lib/native-files": { downloadFile: async () => {}, isDownloadCancelled: () => false },
    "@/lib/tick-icon": { Tick02Icon: {} },
    "@/lib/copy-icon": { Copy01Icon: {} },
    "@/lib/toast": { toast: { error() {} } },
    "@hugeicons/core-free-icons": { Copy01Icon: {}, Download01Icon: {} },
    "@hugeicons/react": { HugeiconsIcon: () => null },
    "./icon-action-button": { IconActionButton: () => null },
    streamdown: {
      Streamdown: ({ children }: { children: string }) => React.createElement("pre", null, children),
    },
    "./shared-code-plugin": { codePlugin: {} },
  },
);

const rows = (n: number) => Array.from({ length: n }, (_, i) => `row ${i}`).join("\n");

test("blocks read back as the script, line-aligned", () => {
  for (const n of [1, 2, STREAMING_BLOCK_LINES - 1, STREAMING_BLOCK_LINES, STREAMING_BLOCK_LINES + 1, 1500]) {
    const src = rows(n);
    const blocks = streamingBlocks(src);
    assert.equal(blocks.map((b) => b.text).join("\n"), src, `n=${n}`);
    assert.equal(blocks.length, Math.ceil(n / STREAMING_BLOCK_LINES));
    blocks.forEach((b, i) => {
      assert.equal(b.key, i);
      assert.ok(b.text.startsWith(`row ${i * STREAMING_BLOCK_LINES}`));
    });
  }
  assert.deepEqual(streamingBlocks(""), [{ key: 0, text: "" }]);
  assert.deepEqual(streamingBlocks("a\n"), [{ key: 0, text: "a\n" }]);
});

test("a new token or line changes only the last block", () => {
  const src = rows(100);
  const before = streamingBlocks(src);
  const token = streamingBlocks(src + "x");
  assert.deepEqual(token.slice(0, -1), before.slice(0, -1));
  const line = streamingBlocks(src + "\nrow 100");
  assert.deepEqual(line.slice(0, before.length - 1), before.slice(0, -1));
});

test("streaming shows the whole script, with no marker; the written script renders whole too", () => {
  const code = rows(1500);
  const render = (streaming: boolean) =>
    renderToStaticMarkup(
      React.createElement(ToolCodeCell, { label: "script", code, language: "python", downloadName: "s.py", streaming }),
    );
  for (const html of [render(true), render(false)]) {
    assert.ok(html.includes("row 0\n"));
    assert.ok(html.includes("row 777\n"));
    assert.ok(html.includes("row 1499"));
    assert.ok(!html.includes("earlier line"));
  }
});

test("a blank line at a block edge keeps its row while streaming, with no placeholder text", () => {
  const render = (code: string) =>
    renderToStaticMarkup(
      React.createElement(ToolCodeCell, { label: "script", code, language: "python", downloadName: "s.py", streaming: true }),
    );
  const lines = Array.from({ length: STREAMING_BLOCK_LINES - 1 }, (_, i) => `row ${i}`);
  const html = render([...lines, "", "after"].join("\n"));
  assert.ok(html.includes(`row ${STREAMING_BLOCK_LINES - 2}\n<br/></div><div>after</div>`), html.slice(-200));
  assert.ok(!html.includes("\u200b"));
  // A script ending in a newline at a block edge: the empty last block draws no row, like one text node.
  const ending = render([...lines, "x", ""].join("\n"));
  assert.ok(ending.endsWith("<div></div></div></div></div>") || ending.includes("x\n</div><div></div>"), ending.slice(-120));
});
