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

import type * as TypedMarkdownModule from "../src/components/assistant-ui/typed-markdown.tsx";
import type * as SentMessageModule from "../src/components/assistant-ui/sent-message-text.tsx";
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
import * as typedMarkdown from "../src/lib/typed-markdown.ts";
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
const typedMarkdownModule = loadWithStubs<typeof TypedMarkdownModule>(
  new URL("../src/components/assistant-ui/typed-markdown.tsx", import.meta.url),
  {
    ...shared,
    "@streamdown/math": streamdownMath,
    "katex/dist/katex.min.css": {},
    "@/lib/escaped-inline-math": escapedInlineMath,
    "@/lib/latex": latex,
    "@/lib/open-link": { openLink: () => false },
    "@/lib/typed-markdown": typedMarkdown,
    "@/lib/utils": utils,
    "./markdown-table": markdownTable,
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
    "@/features/chat": {
      useChatPreferencesStore: (select: (state: object) => unknown) =>
        select({ plainTextComposer: false }),
    },
    "@/i18n": { useT: () => (key: string) => key },
    "./typed-markdown": typedMarkdownModule,
  },
);

function sentMessage(text: string) {
  const { SentMessageText } = loadWithStubs<typeof SentMessageModule>(
    new URL("../src/components/assistant-ui/sent-message-text.tsx", import.meta.url),
    {
      "react/jsx-runtime": jsxRuntime,
      "./stale-safe-scopes": { useMessagePartTextSafe: () => ({ text }) },
      "./typed-markdown": typedMarkdownModule,
    },
  );
  return renderToStaticMarkup(React.createElement(SentMessageText));
}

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
  sentMessage,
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

test("a sent message renders the Markdown its preview showed (#25419)", () => {
  const html = SURFACES.sentMessage(
    "**This Text Should Be Bold**\n\n| a | b |\n| - | - |\n| 1 | 2 |\n\nSee [docs](https://unsloth.ai).",
  );
  assert.match(html, /data-streamdown="strong"[^>]*>This Text Should Be Bold</);
  assert.match(html, /<table[\s\S]*<td[^>]*>1<\/td>/);
  assert.match(html, /<a href="https:\/\/unsloth\.ai\/"[^>]*>docs<\/a>/);
  // A picture's address is never fetched, sent or not.
  assert.doesNotMatch(SURFACES.sentMessage("![x](https://example.com/a.png)"), /<img|<a /);
});

test("large pastes fall back to plain text only above the formatting limit", () => {
  const text = "**bold**".padEnd(50_000, "a");
  assert.match(sentMessage(text), /data-streamdown="strong"/);
  assert.equal(sentMessage(text + "b"), '<p class="whitespace-pre-wrap">' + text + "b</p>");
});

test("typed line breaks stay, also inside lists and quotes", () => {
  for (const render of [SURFACES.composerDraft, SURFACES.sentMessage]) {
    assert.match(render("First line\nSecond line"), /First line<br\/>\s*Second line/);
    assert.match(render("- item\n  more"), /item<br\/>\s*more/);
    assert.match(render("> one\n> two"), /one<br\/>\s*two/);
    // A hard break is one break, and code keeps its own lines.
    assert.equal(render("one  \ntwo").match(/<br\/>/g)?.length, 1);
    assert.doesNotMatch(render("```\na\nb\n```"), /<br\/>/);
  }
});

test("a table does not collapse the sent bubble, which fits its content", () => {
  // The chat table is a size container, and one inside a fit-content box measures zero wide.
  assert.match(
    readSrc("index.css"),
    /\.aui-user-message-content \.aui-md-table:not\(\.aui-md-table-dialog\) \{\s*container-type: normal;/,
  );
});

test("HTML typed into a sent message stays readable", () => {
  assert.match(
    SURFACES.sentMessage("Why does <b>this</b> break?"),
    /Why does &lt;b&gt;this&lt;\/b&gt; break\?/,
  );
  assert.match(SURFACES.sentMessage("<div>hello</div>"), /<p>&lt;div&gt;hello&lt;\/div&gt;<\/p>/);
  const snippet = SURFACES.sentMessage('Fix it:\n\n<div class="x">\n  <p>hi</p>\n</div>').replace(/<[^>]*>/g, "");
  assert.match(snippet, /&lt;div class=(&quot;|")x(&quot;|")&gt;/);
  assert.match(snippet, / {2}&lt;p&gt;hi&lt;\/p&gt;/);
});

test("a formula with a tag-like body still ends where it was closed once sent", () => {
  for (const formula of ["$$\n<p> = 0\n$$", "\\[\n<p> = 0\n\\]", "> $$\n> <p> = 0\n> $$"]) {
    const html = SURFACES.sentMessage(`${formula}\n\nExplain <b>this</b> for $5.`);
    assert.match(html, /class="katex/, formula);
    assert.doesNotMatch(html, /qz|katex-error/, formula);
    const prose = html.slice(html.lastIndexOf("<p"));
    assert.match(prose, /Explain &lt;b&gt;this&lt;\/b&gt; for \$5\./, formula);
  }
  // HTML around a formula is still kept as it was typed.
  const block = SURFACES.sentMessage("<div>\n\\[ a < b \\]\n</div>");
  assert.match(block.replace(/<[^>]*>/g, ""), /&lt;div&gt;\s*\\\[ a &lt; b \\\]\s*&lt;\/div&gt;/);
});

test("the LaTeX pass leaves HTML typed into a sent message as it was", () => {
  const text = (markdown: string) =>
    SURFACES.sentMessage(markdown).replace(/<br\/>/g, "\n").replace(/<[^>]*>/g, "").replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
  for (const typed of [
    "<div>Cost $5</div>",
    'See <a title="\\(x\\) costs $5">this</a> now',
    "<b>bold</b> starts the line, $5",
    "above\n<div>$5 each</div>",
    "<i>\ud83d\ude00 $5</i> \u00e9 & more",
  ]) {
    assert.ok(text(typed).includes(typed), `${typed} -> ${text(typed)}`);
  }
  const snippet = text('> Fix:\n>\n> <p data-x="\\(y\\)">\n>   $5 \\$a\\$\n> </p>');
  for (const line of ['<p data-x="\\(y\\)">', "  $5 \\$a\\$", "</p>"]) assert.ok(snippet.includes(line), snippet);
  // Prose around the HTML still gets its formulas and prices.
  const mixed = SURFACES.sentMessage("<u>Note</u> \\(x^2\\) costs $5 or $6");
  assert.equal(mixed.match(/class="katex"/g)?.length, 1);
  assert.match(mixed, /costs \$5 or \$6/);
  assert.match(mixed, /&lt;u&gt;Note&lt;\/u&gt;/);
  const formula = SURFACES.sentMessage("Let $a <b> c$ hold.");
  assert.match(formula, /class="katex"/);
  assert.doesNotMatch(formula, /qz/);
});

test("HTML that ends up as code after a formula is shown as typed", () => {
  for (const typed of ["Equation: \\[x\\]    <b>answer</b>", "Equation: \\[x\\]    Vec<T> is `a<b>` for $5"]) {
    const html = SURFACES.sentMessage(typed);
    assert.match(html, /class="katex/, typed);
    assert.doesNotMatch(html, /qz/, typed);
    assert.ok(html.replace(/<[^>]*>/g, "").includes(typed.includes("answer") ? "&lt;b&gt;answer&lt;/b&gt;" : "Vec&lt;T&gt;"), html);
  }
});

test("tag names and HTML comments survive alongside prices", () => {
  for (const typed of ["<qz>", "<!--qz-->", "<qza>", "`<QZa>`", "<qzza>", "<qrqa> <qza>", "<code qza>"]) {
    for (const rest of ["", " costs $5 or <b>$6</b>"]) {
      const text = SURFACES.sentMessage(`Tag ${typed}${rest}`).replace(/<[^>]*>/g, "");
      const shown = `Tag ${typed.replaceAll("`", "")}${rest}`.replaceAll("<", "&lt;").replaceAll(">", "&gt;");
      assert.ok(text.includes(shown), `${typed}${rest} -> ${text}`);
    }
  }
  assert.match(SURFACES.sentMessage("<!--qza-->"), /&lt;!--qza--&gt;/);
});

test("sent HTML keeps literal prices and delimiters after other math edits", () => {
  const tag = '<span title="\\(y\\) $5">a</span>';
  const link = '<a title="$5">price</a>';
  assert.equal(
    typedMarkdown.preprocessSentLaTeX('Compare \\(x\\) with ' + tag + ' and ' + link),
    'Compare $x$ with ' + tag + ' and ' + link,
  );
  const mixed = 'A <span title="\\(x">foo\\)</span> B for $5.';
  assert.equal(typedMarkdown.preprocessSentLaTeX(mixed), latex.preprocessLaTeX(mixed));
});

test("many tags in a long message only change where a price needs escaping", () => {
  const text = `q${"z".repeat(49_000)} $5 ${"<b>x</b>".repeat(100)}`;
  assert.equal(typedMarkdown.preprocessSentLaTeX(text), text.replace("$5", "\\$5"));
});

test("HTML between a price and a formula does not join them once sent", () => {
  for (const tag of ["span", "b", 'a title="x_1"']) {
    const html = SURFACES.sentMessage(`Price $5 for <${tag}>coffee</${tag[0]}>, where $x$ is unknown.`);
    assert.equal(html.match(/class="katex"/g)?.length, 1, tag);
    assert.match(html, /Price \$5 for &lt;/, tag);
    assert.match(html, /<annotation encoding="application\/x-tex">x<\/annotation>/, tag);
  }
});

test("a comparison that reads as a tag stays part of its formula once sent", () => {
  for (const typed of [
    "Evaluate $2 <x> + 1$.",
    "Evaluate $2<b> + 1$.",
    "Evaluate $2 <X> + 1$ for Vec<T>.",
    "Evaluate $2 <x> + 1$. Example: <x>1</x>.",
  ]) {
    const html = SURFACES.sentMessage(typed);
    assert.equal(html.match(/class="katex"/g)?.length, 1, typed);
    assert.doesNotMatch(html, /qz/, typed);
  }
  for (const typed of ["Price $5 for <b>coffee</b>, where $x$ is unknown.", "Price $5 for Vec<T>, where $x$ is unknown."]) {
    assert.match(SURFACES.sentMessage(typed), /<annotation encoding="application\/x-tex">x<\/annotation>/, typed);
  }
});

test("dollars around typed HTML mean the same once sent as in the draft", () => {
  const formulas = (html: string) =>
    [...html.matchAll(/<annotation encoding="application\/x-tex">([^<]*)</g)].map((match) => match[1]);
  for (const [typed, expected] of [
    ['$HOME <span title="home directory">and</span> $USER', []],
    ["$HOME <b>and</b> <i>also</i> <u>then</u> $USER", []],
    ["Use <code>\\$x_1\\$</code> after \\$y_2\\$", ["y_2"]],
    ['Use <code class="a_b">\\$x_1\\$</code> after \\$y_2\\$', ["y_2"]],
    ['<PRE title="$5">\\$x_1\\$</PRE> after \\$y_2\\$', []],
    ['Use <Code title="$5">\\$x_1\\$</Code> after \\$y_2\\$', ["y_2"]],
  ] as const) {
    const html = SURFACES.sentMessage(typed);
    assert.deepEqual(formulas(html), expected, typed);
    assert.deepEqual(formulas(SURFACES.composerDraft(typed)), expected, typed);
    const text = html.replace(/<annotation[\s\S]*?<\/annotation>/g, "").replace(/<[^>]*>/g, "").replace(/&quot;/g, '"');
    for (const [tag] of typed.matchAll(/<[^>]+>/g)) {
      assert.ok(text.includes(tag.replace("<", "&lt;").replace(">", "&gt;")), `${tag} in ${text}`);
    }
  }
});

test("a reference link with a tag-like label still finds its address once sent", () => {
  for (const reference of ["[Vec<T>]", "[Vec<T>][]", "[Vec<T>][vec]"]) {
    const key = reference.endsWith("[vec]") ? "vec" : "Vec<T>";
    const html = SURFACES.sentMessage(`See ${reference}. It costs $5 or <b>$6</b>.\n\n[${key}]: https://example.com/`);
    assert.match(html, /<a href="https:\/\/example\.com\/"[^>]*>Vec&lt;T&gt;<\/a>/, reference);
    assert.match(html, /It costs \$5 or &lt;b&gt;\$6&lt;\/b&gt;/, reference);
  }
});

test("a footnote in a sent message links both ways, inside that message", () => {
  for (const name of ["1", "caf\u00e9"]) {
    const html = SURFACES.sentMessage(`Claim[^${name}]\n\n[^${name}]: Source`);
    assert.doesNotMatch(html, /node="/);
    const hrefs = [...html.matchAll(/href="(#[^"]+)"/g)].map((match) => match[1]);
    assert.equal(hrefs.length, 2, html);
    const scrolled: string[] = [];
    const focused: string[] = [];
    const elements = [...html.matchAll(/<(\w+)[^>]* id="([^"]+)"/g)].map(([, tag, id]) => ({
      id,
      tabIndex: tag === "a" ? 0 : -1,
      focus: () => { focused.push(id); },
      scrollIntoView: () => { scrolled.push(id); },
    }));
    const root = html.match(/^<div class="([^"]+)"/)?.[1].split(" ") ?? [];
    const link = {
      closest: (selector: string) =>
        root.includes(selector.slice(1)) ? { querySelectorAll: () => elements } : null,
    } as unknown as Element;
    for (const href of hrefs) assert.equal(typedMarkdown.scrollToFootnote(link, href), true, `${href} in ${html}`);
    assert.match(scrolled[0], /-fn-/);
    assert.match(scrolled[1], /-fnref-/);
    assert.deepEqual(focused, scrolled);
    // Anything else opens as a link.
    assert.equal(typedMarkdown.scrollToFootnote(link, "#elsewhere"), false);
    assert.equal(typedMarkdown.scrollToFootnote(link, "https://example.com/#user-content-fn-1"), false);
  }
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
  for (const [name, render] of Object.entries(SURFACES)) {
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
      // Streamdown styles its own code blocks, which is where a sent HTML snippet lands.
      const rendered = render(markdown);
      const html = name === "sentMessage"
        ? rendered.replace(/ style="(?:content-visibility|--sdm-)[^"]*"/g, "")
        : rendered;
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
