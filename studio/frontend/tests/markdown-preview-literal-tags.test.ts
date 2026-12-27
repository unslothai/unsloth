// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import * as streamdown from "streamdown";
import * as streamdownMath from "@streamdown/math";
import ts from "./helpers/typescript.mjs";

import type * as ComposerDraftPreviewModule from "../src/components/assistant-ui/composer-draft-preview.tsx";
import { createCodePlugin } from "../src/components/assistant-ui/code-plugin.ts";
import * as mermaidPlugin from "../src/components/assistant-ui/mermaid-plugin.ts";
import * as inertComponents from "../src/components/markdown/inert-components.ts";
import type * as MarkdownPreviewModule from "../src/components/markdown/markdown-preview.tsx";
import * as cjkEmphasis from "../src/lib/cjk-emphasis.ts";
import * as escapedInlineMath from "../src/lib/escaped-inline-math.ts";
import * as latex from "../src/lib/latex.ts";
import * as markdownDataImages from "../src/lib/markdown-data-images.ts";
import * as markdownPlugins from "../src/lib/markdown-plugins.ts";
import * as safeMarkdownUrl from "../src/lib/safe-markdown-url.ts";
import * as scheduleIdleTask from "../src/lib/schedule-idle-task.ts";
import * as utils from "../src/lib/utils.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { openingTag } from "./helpers/tsx-ast.ts";

// The real tables pull in the app's dialog; these surfaces only need the <table> through.
const plainTable = ({
  children,
  node: _node,
  ...props
}: { children?: React.ReactNode; node?: unknown }) =>
  React.createElement("table", props, children);
const markdownTable = {
  MARKDOWN_TABLE_ICONS: {},
  MarkdownTable: plainTable,
  StaticMarkdownTable: plainTable,
};
const shared = {
  react: React,
  "react/jsx-runtime": jsxRuntime,
  streamdown,
  "@/lib/cjk-emphasis": cjkEmphasis,
  "@/lib/markdown-data-images": markdownDataImages,
};
const { MarkdownPreview } = loadWithStubs<typeof MarkdownPreviewModule>(
  new URL("../src/components/markdown/markdown-preview.tsx", import.meta.url),
  {
    ...shared,
    "@/components/assistant-ui/shared-code-plugin": {
      codePlugin: createCodePlugin(),
    },
    "@streamdown/math": streamdownMath,
    "@/lib/escaped-inline-math": escapedInlineMath,
    "./dollar-math": {
      dollarMath: streamdownMath.createMathPlugin({ singleDollarTextMath: true }),
      withDollarMath: latex.preprocessLaTeX,
    },
    "@/components/assistant-ui/mermaid-plugin": mermaidPlugin,
    "@/lib/markdown-plugins": markdownPlugins,
    "@/lib/open-link": { openLink: () => false },
    "@/lib/safe-markdown-url": safeMarkdownUrl,
    "@/lib/schedule-idle-task": scheduleIdleTask,
    "@/lib/utils": utils,
    "./inert-components": inertComponents,
    "@/components/assistant-ui/markdown-table": markdownTable,
    "katex/dist/katex.min.css": {},
  },
);
const { ComposerDraftPreview } = loadWithStubs<
  typeof ComposerDraftPreviewModule
>(
  new URL(
    "../src/components/assistant-ui/composer-draft-preview.tsx",
    import.meta.url,
  ),
  {
    ...shared,
    "@streamdown/math": streamdownMath,
    "katex/dist/katex.min.css": {},
    "@/features/chat": {
      useChatPreferencesStore: (select: (state: object) => unknown) =>
        select({ plainTextComposer: false }),
    },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/escaped-inline-math": escapedInlineMath,
    "@/lib/latex": latex,
    "./markdown-table": markdownTable,
  },
);

const SURFACES = {
  preview: (markdown: string) =>
    renderToStaticMarkup(React.createElement(MarkdownPreview, { markdown })),
  inertPreview: (markdown: string) =>
    renderToStaticMarkup(
      React.createElement(MarkdownPreview, { markdown, inert: true }),
    ),
  composerDraft: (markdown: string) =>
    renderToStaticMarkup(
      React.createElement(ComposerDraftPreview, { text: markdown }),
    ),
};

test("markdown previews keep placeholders and generic types as text", () => {
  for (const [name, render] of Object.entries(SURFACES)) {
    const html = render(
      "Replace <placeholder> with your key.\n\nVec<T> holds values of type T. Option<Box<T>> too.\n\n<your-api-key>",
    );
    assert.match(html, /Replace &lt;placeholder&gt; with your key\./, name);
    assert.match(
      html,
      /Vec&lt;T&gt; holds values of type T\. Option&lt;Box&lt;T&gt;&gt; too\./,
      name,
    );
    assert.match(html, /<p>&lt;your-api-key&gt;<\/p>/, name);
  }
});

test("markdown previews show bold next to Japanese and Korean", () => {
  for (const [name, render] of Object.entries(SURFACES)) {
    const html = render("睡眠には**「休息」**が大切です。이는 **대체율(MRTS)**과 같다.");
    assert.match(html, /data-streamdown="strong"[^>]*>「休息」</, name);
    assert.match(html, /data-streamdown="strong"[^>]*>대체율\(MRTS\)</, name);
    assert.doesNotMatch(html, /\*\*/, name);
  }
});

test("markdown previews still render rich markdown", () => {
  const html = SURFACES.preview(
    "Press <kbd>Ctrl</kbd>, see [the docs](https://unsloth.ai).\n\n| a |\n| - |\n| x<br>y |\n\n```rust\nlet v: Vec<T> = vec![];\n```\n\n$$x^2$$",
  );
  assert.match(html, /<kbd[^>]*>Ctrl<\/kbd>/);
  assert.match(html, /<a href="https:\/\/unsloth\.ai\/"[^>]*>the docs<\/a>/);
  assert.match(html, /<table[\s\S]*x<br\/>y/);
  assert.match(html, /let v: Vec&lt;T&gt; = vec!\[\];/);
  assert.match(html, /class="katex/);
  const inert = SURFACES.inertPreview("See [the docs](https://unsloth.ai).");
  assert.doesNotMatch(inert, /<a[\s>]/);
  assert.match(inert, /the docs/);
  assert.match(
    SURFACES.composerDraft("Press <kbd>Ctrl</kbd>."),
    /<kbd[^>]*>Ctrl<\/kbd>/,
  );
});

test("composer draft preview renders LaTeX like assistant replies", () => {
  const draft = SURFACES.composerDraft;
  for (const md of [
    "Energy is $E = mc^2$.",
    "$$\n\\frac{1}{3}\n$$",
    "Solve \\(x^2 = r^2\\).",
    "\\[\\sum_i i\\]",
    "Value \\$a_i\\$ here.",
  ]) {
    assert.match(draft(md), /class="katex"/, md);
  }
  for (const md of [
    "Costs $5 today and $10 tomorrow.",
    "Run echo $HOME and $PATH.",
    "Inline `$E = mc^2$` and:\n\n```tex\n$$x^2$$\n```",
  ]) {
    assert.doesNotMatch(draft(md), /class="katex"/, md);
  }
  const mixed = draft("For $x_{<i}$ use Vec<T> with <placeholder>.");
  assert.match(mixed, /class="katex"/);
  assert.match(mixed, /Vec&lt;T&gt; with &lt;placeholder&gt;/);
});

test("research reports draw every formula that chat replies draw", () => {
  const report = (markdown: string) =>
    renderToStaticMarkup(
      React.createElement(MarkdownPreview, { markdown, inlineMath: "tex" }),
    );
  const formulas = (html: string) => html.match(/class="katex"/g)?.length ?? 0;
  for (const suffix of ["($V$)", "**$V$**", "$V$"]) {
    assert.equal(formulas(report(`Mass $2 \\pi $kg ${suffix}.`)), 2, suffix);
  }
  for (const text of [
    "**$2 + 3 $**", "_$2 x_i $_", "$2 \\pi $[Source](https://example.com)",
    "$2 + 3 $kg.", "$2 + 3 $个", "$2 + 3 $-fold",
    "Mass $2 \\pi $kg, fee \\$5.", "Mass $2 \\pi $kg, see `$WEIGHT`.",
    "Mass $2 \\pi $kg, see [units](https://example.com/$unit).",
  ]) {
    assert.equal(formulas(report(text)), 1, text);
  }
  assert.equal(
    formulas(report("Pay \\( P \\) monthly:\n\n\\[ M = P \\cdot r \\]")),
    2,
  );
  assert.equal(
    formulas(report("The rate is $r/12$ and:\n\n$$\nM = P r\n$$")),
    2,
  );
  const prices = "Homes cost $5,000 to $10,000 more, see [1].";
  assert.equal(formulas(report(prices)), 0);
  assert.match(report(prices), /\$5,000 to \$10,000 more/);
  for (const source of ["[Pricing](https://example.com/price_list)", "<https://example.com/price_list>", "`price_list`", '`{"plan":"basic"}`']) {
    const cited = report(`The fee is $5 (${source}) and the rate is $r$.`);
    assert.equal(formulas(cited), 1, source);
    assert.match(cited, /The fee is \$5 \(<(?:a|code)[\s\S]*and the rate is/);
  }
  for (const source of ["[Document: price_list.pdf, p. 2]", "[MCP: price_list]"]) {
    const cited = report(`The fee is $5 ${source} and the rate is $r$.`);
    assert.equal(formulas(cited), 1, source);
    assert.ok(cited.includes(`The fee is $5 ${source} and the rate is`), source);
  }
  for (const [words, value] of [
    ["_per request_", "$p$"], ["for user_id 7", "$0.5$"], ["each (max_tokens), then", "$-r$"],
    ["for user_id", "**$r$**"],
  ]) {
    const priced = report(`The fee is $5 ${words}, with probability ${value}.`);
    assert.equal(formulas(priced), 1, words);
    assert.match(priced, /The fee is \$5 /, words);
  }
  for (const formula of [
    "2 x_1 + 3", "30 \\text{ days}^2", "3 AB^2", "3 AB_1",
    "10 kg \\cdot m/s^2", "9 mol/dm^3", "2 log_2 x", "2 mol_{A}", "3 kg m_1",
  ]) {
    assert.equal(formulas(report(`So $${formula}$ it is.`)), 1, formula);
  }
  const script = report("The fee is $5, use `price_usd=$AMOUNT` in the script.");
  assert.match(script, /The fee is \$5, use <code[^>]*>price_usd=\$AMOUNT<\/code> in the script\./);
  for (const words of ["calls to https://example.com", "tries to run `GET`"]) {
    assert.equal(formulas(report(`$2 \\text{ ${words}}$`)), 1, words);
  }
  for (const inlineMath of [undefined, true] as const) {
    const html = renderToStaticMarkup(
      React.createElement(MarkdownPreview, {
        markdown: "See \\[1\\] and \\(a\\).",
        inlineMath,
      }),
    );
    assert.match(html, /See \[1\] and \(a\)\./);
  }
});

test("only research previews normalize escaped dollar math like chat", () => {
  for (const inlineMath of [undefined, true, "tex"] as const) {
    const html = renderToStaticMarkup(
      React.createElement(MarkdownPreview, { markdown: "Value \\$a_i\\$ here.", inlineMath }),
    );
    assert.equal(html.includes('class="katex"'), inlineMath === "tex");
  }
});

test("a research report asks for formulas in both of its previews", () => {
  const source = readSrc("features/chat/components/research-message.tsx");
  const previews = source.match(/<MarkdownPreview[\s\S]*?\/>/g) ?? [];
  assert.equal(previews.length, 2);
  for (const preview of previews) assert.match(preview, /inlineMath="tex"/);
});

test("markdown previews keep blocking data: images", () => {
  for (const [name, render] of Object.entries({
    preview: SURFACES.preview,
    inertPreview: SURFACES.inertPreview,
  })) {
    const html = render("![x](data:image/png;base64,iVBORw0KGgo=)");
    assert.doesNotMatch(html, /src="data:/, name);
  }
});

test("hostile markup stays inert in markdown previews", () => {
  for (const [name, render] of Object.entries(SURFACES)) {
    for (const markdown of [
      "a <ScRiPt>alert(1)</ScRiPt> b",
      "<script\nalert(1)",
      "x <IMG SRC=x OnError=alert(1)> y",
      "<svg onload=alert(1)>",
      '<iframe src="https://example.com"></iframe>',
      "<style>*{display:none}</style>",
      '[x](javascript:alert(1)) <a href="jav&#x09;ascript:alert(1)">y</a>',
      "<div><svg onload=alert(1)></svg><img src=x onerror=alert(1)></div>",
      "&lt;script&gt;alert(1)&lt;/script&gt;",
    ]) {
      const html = render(markdown);
      assert.doesNotMatch(
        html,
        /<(script|iframe|svg|style|object|embed|form|math)\b/i,
        `${name}: ${html}`,
      );
      assert.doesNotMatch(
        html,
        /<[a-z][^>]*\s(on[a-z]+|srcdoc|style)=|<[a-z][^>]*="\s*javascript:/i,
        `${name}: ${html}`,
      );
    }
  }
});

test("Hub model cards are wired to the literal-tag pipeline", () => {
  const path = "features/hub/catalog/model-readme.tsx";
  const source = ts.createSourceFile(
    path,
    readSrc(path),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  const initializers = new Map<string, string>();
  let rehypePlugins: string | undefined;
  (function visit(node: ts.Node) {
    if (ts.isVariableDeclaration(node) && node.initializer) {
      initializers.set(
        node.name.getText(source),
        node.initializer.getText(source),
      );
    }
    const tag = openingTag(node);
    if (tag?.tagName.getText(source) === "Streamdown") {
      for (const attr of tag.attributes.properties) {
        if (
          ts.isJsxAttribute(attr) &&
          attr.name.getText(source) === "rehypePlugins"
        ) {
          rehypePlugins = attr.initializer
            ?.getText(source)
            .replace(/^\{|\}$/g, "");
        }
      }
    }
    ts.forEachChild(node, visit);
  })(source);
  assert.ok(rehypePlugins, `${path}: Streamdown has no rehypePlugins`);
  assert.match(
    initializers.get(rehypePlugins) ?? rehypePlugins,
    /withLiteralUnknownTags\(\s*README_ALLOWED_TAGS,[\s\S]*\{\s*dataImages:\s*true\s*\}/,
  );
});
