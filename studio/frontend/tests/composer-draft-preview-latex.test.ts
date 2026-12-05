// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import * as streamdown from "streamdown";
import * as streamdownMath from "@streamdown/math";

import type * as ComposerDraftPreviewModule from "../src/components/assistant-ui/composer-draft-preview.tsx";
import * as escapedInlineMath from "../src/lib/escaped-inline-math.ts";
import * as latex from "../src/lib/latex.ts";
import * as markdownDataImages from "../src/lib/markdown-data-images.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

let plainTextComposer = false;

const plainTable = ({ children }: { children?: React.ReactNode }) =>
  React.createElement("table", null, children);

const { ComposerDraftPreview } = loadWithStubs<
  typeof ComposerDraftPreviewModule
>(
  new URL(
    "../src/components/assistant-ui/composer-draft-preview.tsx",
    import.meta.url,
  ),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    streamdown,
    "@streamdown/math": streamdownMath,
    "katex/dist/katex.min.css": {},
    "@/features/chat": {
      useChatPreferencesStore: (select: (state: object) => unknown) =>
        select({ plainTextComposer }),
    },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/escaped-inline-math": escapedInlineMath,
    "@/lib/latex": latex,
    "@/lib/markdown-data-images": markdownDataImages,
    "./markdown-table": {
      StaticMarkdownTable: plainTable,
    },
  },
);

function renderPreview(text: string): string {
  plainTextComposer = false;
  return renderToStaticMarkup(
    React.createElement(ComposerDraftPreview, { text }),
  );
}

test("ComposerDraftPreview renders inline and display dollar LaTeX", () => {
  const inlineHtml = renderPreview("Energy is $E = mc^2$ in physics.");
  assert.match(inlineHtml, /class="katex"/);
  assert.doesNotMatch(inlineHtml, /\$E = mc\^2\$/);

  const displayHtml = renderPreview("$$\n\\int_0^1 x^2 \\, dx = \\frac{1}{3}\n$$");
  assert.match(displayHtml, /class="katex-display"/);
  assert.match(displayHtml, /class="katex"/);
});

test("ComposerDraftPreview renders bracketed LaTeX delimiters \\(...\\) and \\[...\\]", () => {
  const inlineHtml = renderPreview("Solve \\(x^2 + y^2 = r^2\\) for y.");
  assert.match(inlineHtml, /class="katex"/);
  assert.doesNotMatch(inlineHtml, /\\\(x\^2/);

  const displayHtml = renderPreview("\\[\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\\]");
  assert.match(displayHtml, /class="katex-display"/);
  assert.doesNotMatch(displayHtml, /\\\[\\sum/);
});

test("ComposerDraftPreview renders escaped inline math and keeps currency/shell text literal", () => {
  const escapedMath = renderPreview("Value \\$a_i + b_i\\$ here.");
  assert.match(escapedMath, /class="katex"/);

  const currency = renderPreview("Costs $5 today and $10 tomorrow.");
  assert.doesNotMatch(currency, /class="katex"/);
  assert.match(currency, /\$5 today and \$10 tomorrow\./);

  const shellVars = renderPreview("Run echo $HOME and $PATH in bash.");
  assert.doesNotMatch(shellVars, /class="katex"/);
  assert.match(shellVars, /\$HOME/);
  assert.match(shellVars, /\$PATH/);
});

test("ComposerDraftPreview does not render LaTeX inside inline code or fenced blocks", () => {
  const html = renderPreview(
    "Inline `$E = mc^2$` and block:\n\n```tex\n$$x^2 + y^2$$\n```",
  );
  assert.doesNotMatch(html, /class="katex"/);
  assert.match(html, /\$E = mc\^2\$/);
  assert.match(html, /\$\$x\^2 \+ y\^2\$\$/);
});

test("ComposerDraftPreview preserves literal unknown tags alongside LaTeX", () => {
  const html = renderPreview(
    "For $x_{<i}$ and $n > 0$, use Vec<T> with <placeholder>.",
  );
  assert.match(html, /class="katex"/);
  assert.match(html, /Vec&lt;T&gt;/);
  assert.match(html, /&lt;placeholder&gt;/);
});

test("ComposerDraftPreview hides when plainTextComposer is true or draft is empty", () => {
  plainTextComposer = true;
  assert.equal(
    renderToStaticMarkup(
      React.createElement(ComposerDraftPreview, { text: "$x^2$" }),
    ),
    "",
  );
  plainTextComposer = false;
  assert.equal(
    renderToStaticMarkup(
      React.createElement(ComposerDraftPreview, { text: "   " }),
    ),
    "",
  );
});
