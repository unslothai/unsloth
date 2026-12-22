// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import * as diffChunks from "../src/lib/diff-chunks.ts";
import * as diffRows from "../src/lib/diff-rows.ts";
import * as wordDiff from "../src/lib/word-diff.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const near = { now: false };
const { DiffView } = loadWithStubs(new URL("../src/components/diff-view.tsx", import.meta.url), {
  // Layout effects do not run here, so the watcher's first report is read while drawing.
  react: { ...React, useLayoutEffect: () => undefined, useState: (first: unknown) => React.useState(first === false ? near.now : first) },
  "react/jsx-runtime": jsxRuntime,
  "@hugeicons/react": { HugeiconsIcon: () => null },
  "@hugeicons/core-free-icons": {},
  "@/i18n/en/surfaces": {},
  "@/i18n": { useT: () => (key: string) => key },
  "@/lib/chevron-icons": {},
  "@/lib/utils": { cn: (...values: unknown[]) => values.filter(Boolean).join(" ") },
  "@/hooks/watch-near": { watchNear: () => () => undefined },
  "@/components/assistant-ui/code-fence-defer": { lineForeground: () => ({}) },
  "@/components/assistant-ui/code-fence-foreground": { fenceLineForeground: () => null },
  "@/components/assistant-ui/use-reasoning-highlight": { requestFullHighlight: () => null },
  "@/components/code-source-view": {},
  "@/features/chat/attachment-content": { attachmentTextLanguage: () => "python" },
  "@/lib/diff-chunks": diffChunks,
  "@/lib/diff-rows": diffRows,
  "@/lib/word-diff": wordDiff,
}) as { DiffView: (props: Record<string, unknown>) => React.ReactElement };

const diff = ["@@ -1,60 +1,60 @@", ...Array.from({ length: 30 }, (_, at) => `-value_${at} = compute(${at})\n+value_${at} = resolve(${at})`)].join("\n");
const draw = (isNear: boolean, props = {}) => {
  near.now = isNear;
  return renderToStaticMarkup(React.createElement(DiffView, { diff, name: "a.py", ...props }));
};
const rowsOf = (html: string) => html.match(/<div data-diff-row=.*?(?=<div data-diff-row=|<\/div><\/div>)/gs) ?? [];
const text = (html: string) => html.replace(/<[^>]+>/g, "");

test("a row out of view is one element holding its text, with both its numbers", () => {
  for (const props of [{}, { wrap: true }]) {
    const rows = rowsOf(draw(false, props));
    assert.equal(rows.length, 60);
    for (const row of rows) assert.equal(row.match(/<\w/g)?.length, 1, row);
    assert.match(rows[0] ?? "", /data-before="\u00a0\u00a01\u00a0\u00a0"/);
    assert.match(rows[1] ?? "", /data-after="\u00a0\u00a01\u00a0\u00a0"/);
  }
});

test("coming into view marks the changed words and changes no text", () => {
  const [far, seen] = [draw(false), draw(true)];
  assert.ok(!far.includes("data-changed-words"));
  assert.equal(seen.match(/data-changed-words/g)?.length, 60);
  assert.equal(text(seen), text(far));
});
