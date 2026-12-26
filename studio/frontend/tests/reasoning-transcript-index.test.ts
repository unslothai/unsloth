// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { fromMarkdown } from "mdast-util-from-markdown";
import remend from "remend";
import { gfm } from "micromark-extension-gfm";
import { gfmFromMarkdown } from "mdast-util-gfm";
import {
  ReasoningTranscriptIndex,
  cachedReasoningTranscriptIndex,
  findReasoningAnchor,
  REASONING_FRAGMENT_CHARACTERS,
} from "../src/components/assistant-ui/reasoning-transcript-index.ts";

test("reading anchors resolve rendered Markdown, not formatting delimiters", () => {
  const fragments = new ReasoningTranscriptIndex().update([
    "Before\n\nA **bold** thought.\n\nAfter",
  ]);
  assert.equal(findReasoningAnchor(fragments, "A bold thought."), 1);
  assert.equal(findReasoningAnchor(fragments, "Missing"), -1);
  const japanese = new ReasoningTranscriptIndex().update(["前\n\n次は**「休息」**が大切\n\n後"]);
  assert.equal(findReasoningAnchor(japanese, "次は「休息」が大切"), 1);
});

test("long prose remains lossless and completed fragments keep their identity", () => {
  const index = new ReasoningTranscriptIndex();
  const source = Array.from(
    { length: 1000 },
    (_, i) => `Paragraph ${i}: **thoughts** about the game.\n\n`,
  ).join("");
  const before = index.update([source]);
  assert.equal(before.map((part) => part.text).join(""), source);
  assert.ok(
    before.every((part) => part.text.length <= REASONING_FRAGMENT_CHARACTERS),
  );
  const after = index.update([source + "Another thought"]);
  assert.equal(after[0], before[0]);
  assert.equal(after[0].key, before[0].key);
  assert.equal(
    after.map((part) => part.text).join(""),
    source + "Another thought",
  );
});

test("rewrites in any thinking segment advance the transcript generation", () => {
  const index = new ReasoningTranscriptIndex();
  const first = "Before the tool call.\n\n";
  const second = "After the tool call.\n\n";
  const before = index.update([first, second]);
  const generation = index.generation;
  const after = index.update([first, "Revised after the tool call.\n\n"]);
  assert.equal(after[0], before[0]);
  assert.notEqual(after[1].key, before[1].key);
  assert.ok(index.generation > generation);

  const restarted = index.generation;
  index.update(["Revised before the tool call.\n\n", second]);
  assert.ok(index.generation > restarted);
});

test("streamed appends and additional segments preserve the transcript generation", () => {
  const index = new ReasoningTranscriptIndex();
  index.update(["First thought.\n\n"]);
  const generation = index.generation;
  for (const sources of [
    ["First thought.\n\n"],
    ["First thought.\n\nMore thoughts."],
    ["First thought.\n\nMore thoughts.", ""],
    ["First thought.\n\nMore thoughts.", "After the tool call."],
  ]) {
    index.update(sources);
    assert.equal(index.generation, generation);
  }
});

test("removing and replacing a later segment cannot reuse its old transcript generation", () => {
  const index = new ReasoningTranscriptIndex();
  index.update(["First thought.", "Second thought."]);
  const before = index.generation;
  index.update(["First thought."]);
  assert.ok(index.generation > before);
  const removed = index.generation;
  index.update(["First thought.", "Replacement thought."]);
  assert.equal(index.generation, removed);
  index.update(["First thought.", ""]);
  assert.ok(index.generation > removed);
});

test("a giant fence does not swallow the surrounding prose", () => {
  const body = Array.from(
    { length: 5000 },
    (_, i) => `const bird${i} = ${i};`,
  ).join("\n");
  const source = `**Before**\n\n\`\`\`javascript\n${body}\n\`\`\`\n\n**After**`;
  const rows = new ReasoningTranscriptIndex().update([source]);
  assert.equal(rows[0].code, undefined);
  assert.equal(rows.at(-1)!.code, undefined);
  assert.match(rows.at(-1)!.text, /\*\*After\*\*/);
  const code = rows.filter((row) => row.code);
  assert.ok(code.length > 100);
  assert.equal(
    code.flatMap((row) => row.code!.lines.map((line) => line.text)).join("\n"),
    body,
  );
  assert.ok(
    code.every(
      (row) => row.code!.source === body && row.code!.language === "javascript",
    ),
  );
  assert.equal(code.filter((row) => row.first).length, 1);
  assert.equal(code.filter((row) => row.last).length, 1);
});

test("streaming fences retain completed rows and normalize only their pending tail", () => {
  const index = new ReasoningTranscriptIndex();
  let body = "const bird = 1;\r\n".repeat(10000);
  const rows = index.update(["```js\r\n" + body]);
  for (let i = 0; i < 100; i += 1) {
    body += `const bird${i} = ${i};\r\n`;
    const next = index.update(["```js\r\n" + body]);
    assert.equal(next[0], rows[0]);
    assert.equal(next[500], rows[500]);
    assert.equal(
      next[0].code!.source,
      body.replace(/\r\n/g, "\n").replace(/\n$/, ""),
    );
  }
});

test("incremental fence text matches Markdown indentation, CRLF, and closing semantics", () => {
  for (const indent of ["", " ", "   "]) {
    const source =
      indent +
      "~~~js\r\n" +
      (indent + "\tconst bird = '😀';\r\n").repeat(1000) +
      "\r\n" +
      indent +
      "~~~\n";
    const index = new ReasoningTranscriptIndex();
    for (let end = 100; end < source.length; end += 257) {
      const part = source.slice(0, end);
      const expected = fromMarkdown(part).children[0];
      const rows = index.update([part]);
      const bounded = fromMarkdown(rows[0].text).children[0];
      assert.equal(
        rows[0].code?.source ??
          (bounded.type === "code" ? bounded.value.replace(/\r\n/g, "\n") : ""),
        expected.type === "code"
          ? expected.value.replace(/\r\n/g, "\n")
          : "not code",
      );
    }
    const expected = fromMarkdown(source).children[0];
    assert.equal(
      index.update([source])[0].code!.source,
      expected.type === "code"
        ? expected.value.replace(/\r\n/g, "\n")
        : "not code",
    );
  }
});

test("bounded mermaid fences retain their specialized renderer while streaming", () => {
  const index = new ReasoningTranscriptIndex();
  const prefix = "Earlier thought.\n\n".repeat(1000);
  const first = index.update([prefix + "```mermaid\ngraph TD\nA"]);
  assert.equal(first.at(-1)!.code, undefined);
  const next = index.update([prefix + "```mermaid\ngraph TD\nA-->B\n```"]);
  assert.equal(next.at(-1)!.code, undefined);
  assert.match(next.at(-1)!.text, /A-->B/);
});

test("bounded SVG fences retain the existing sanitized preview renderer", () => {
  for (const language of ["svg", "SVG", "xml", "html"]) {
    const svg = `\`\`\`${language}\n<svg xmlns="http://www.w3.org/2000/svg"><circle r="10"/></svg>\n\`\`\``;
    const rows = new ReasoningTranscriptIndex().update([
      "Earlier thought.\n\n".repeat(1000) + svg,
    ]);
    assert.equal(rows.at(-1)!.code, undefined);
    assert.equal(rows.at(-1)!.text, svg);
  }
});

test("bounded HTML documents retain the established artifact renderer", () => {
  const html = "```html\n<!doctype html><html><body>Game</body></html>\n```";
  const rows = new ReasoningTranscriptIndex().update([
    "Earlier thought.\n\n".repeat(1000) + html,
  ]);
  assert.equal(rows.at(-1)!.code, undefined);
  assert.equal(rows.at(-1)!.text, html);
});

test("large fence completion follows its delimiter, not later streaming prose", () => {
  const index = new ReasoningTranscriptIndex();
  const open = "```js\n" + "const bird = true;\n".repeat(1000);
  const first = index.update([open])[0];
  assert.equal(first.code!.incomplete, true);
  for (const [suffix, incomplete] of [
    ["`", true],
    ["``", true],
    ["```", false],
    ["```x", true],
    ["```x\n```", false],
    ["```x\n```\n\nLater thought", false],
  ] as const) {
    const rows = index.update([open + suffix]);
    assert.equal(rows[0], first);
    assert.equal(first.code!.incomplete, incomplete);
  }
});

test("large tables retain headers and alignment as render-only continuation context", () => {
  const source =
    "| Item | Value |\n| :--- | ---: |\n" + "| bird | 42 |\n".repeat(3000);
  const rows = new ReasoningTranscriptIndex().update([source]);
  assert.equal(rows.map((row) => row.text).join(""), source);
  for (const [i, row] of rows.entries()) {
    const table = fromMarkdown(row.renderText ?? row.text, {
      extensions: [gfm()],
      mdastExtensions: [gfmFromMarkdown()],
    }).children[0];
    assert.equal(table.type, "table");
    assert.equal(Boolean(row.tableContinuation), i > 0);
  }
});

test("definition-only fragments do not create visible spacing rows", () => {
  const rows = new ReasoningTranscriptIndex().update([
    "Before\n\n[a]: https://a.org\n\n[b]: https://b.org\n\nAfter",
  ]);
  assert.deepEqual(
    rows.map((row) => Boolean(row.hidden)),
    [false, true, true, false],
  );
});

test("fence grammar and independent document boundaries survive streaming", () => {
  const index = new ReasoningTranscriptIndex();
  const open = "````html\n<div>\n```example\n" + "code\n".repeat(5000);
  const before = index.update([open, "# Another document"]);
  assert.equal(before.at(-1)!.text, "# Another document");
  assert.equal(before.at(-1)!.code, undefined);
  const after = index.update([
    open + "</div>\n````\n\nNormal **prose**",
    "# Another document",
  ]);
  assert.equal(after[0].key, before[0].key);
  assert.ok(
    after.some((row) => !row.code && row.text.includes("Normal **prose**")),
  );
  assert.ok(
    after
      .filter((row) => row.code)
      .every((row) => row.code!.source.includes("```example")),
  );
});

test("replacement and truncation discard stale fragments", () => {
  const index = new ReasoningTranscriptIndex();
  const old = index.update(["old thoughts\n\n".repeat(2000)]);
  const next = index.update(["New **thought**"]);
  assert.equal(next.length, 1);
  assert.equal(next[0].text, "New **thought**");
  assert.notEqual(next[0].key, old[0].key);
  assert.deepEqual(index.update([""]), []);
});

test("long unbroken lines stay bounded without losing surrogate pairs or CRLF", () => {
  for (const text of [
    "a😀".repeat(10000),
    "word\r\n".repeat(5000),
    "x".repeat(50000),
    "\n\n  Leading whitespace\n\n" + "word ".repeat(5000),
  ]) {
    const rows = new ReasoningTranscriptIndex().update([text]);
    assert.equal(rows.map((row) => row.text).join(""), text);
    assert.ok(
      rows.every((row) => row.text.length <= REASONING_FRAGMENT_CHARACTERS),
    );
    assert.ok(rows.every((row) => !/[\uD800-\uDBFF]$/.test(row.text)));
  }
});

test("an enormous code line is fragmented, including when the language is unknown", () => {
  const source = "x😀".repeat(50000);
  const rows = new ReasoningTranscriptIndex().update([
    "~~~unknown\n" + source + "\n~~~",
  ]);
  assert.ok(
    rows.every(
      (row) => row.code && row.text.length <= REASONING_FRAGMENT_CHARACTERS,
    ),
  );
  assert.equal(rows.map((row) => row.text).join(""), source);
});

test("a closing delimiter split across appends cannot eat later prose", () => {
  const index = new ReasoningTranscriptIndex();
  for (const suffix of ["`", "``", "```", "```\n", "```\n\nAfter"]) {
    const rows = index.update(["```js\nconst bird = true;\n" + suffix]);
    if (suffix.endsWith("After"))
      assert.ok(rows.some((row) => !row.code && row.text.includes("After")));
    else assert.ok(rows[0].code);
  }
});

test("a bold paragraph keeps its formatting across bounded continuations", () => {
  const text = "**" + "long thought ".repeat(3000).trimEnd() + "**";
  const rows = new ReasoningTranscriptIndex().update([text]);
  assert.equal(rows.map((row) => row.text).join(""), text);
  for (const row of rows) {
    const parsed = fromMarkdown(remend(row.renderText ?? row.text));
    assert.equal(parsed.children[0].type, "paragraph");
    const paragraph = parsed.children[0];
    assert.ok(
      "children" in paragraph &&
        paragraph.children.some((child) => child.type === "strong"),
    );
  }
});

test("a quoted fence remains code when it crosses a rendering boundary", () => {
  const text =
    "> ```python\n" + "> print('bird')\n".repeat(3000) + "> ```\n\nAfter";
  const rows = new ReasoningTranscriptIndex().update([text]);
  assert.equal(rows.map((row) => row.text).join(""), text);
  for (const row of rows.filter((part) =>
    part.text.includes("print('bird')"),
  )) {
    const parsed = fromMarkdown(row.renderText ?? row.text);
    const quote = parsed.children[0];
    assert.equal(quote.type, "blockquote");
    assert.ok(
      "children" in quote &&
        quote.children.some((child) => child.type === "code"),
    );
  }
  assert.match(rows.at(-1)!.text, /After/);
});

test("reference links retain document definitions across fragments and appends", () => {
  const index = new ReasoningTranscriptIndex();
  const source = "Earlier paragraph.\n\n".repeat(1000) + "[Link][Ref]\n\n";
  const before = index.update([source]);
  const complete = source + '[ref]: https://example.org "Title"\n\nDone';
  const rows = index.update([complete]);
  assert.equal(rows.map((row) => row.text).join(""), complete);
  assert.equal(rows[0], before[0]);
  const link = rows.find((row) => row.text.includes("[Link]"))!;
  const parsed = fromMarkdown(link.renderText ?? link.text);
  assert.ok(parsed.children.some((node) => node.type === "paragraph"));
  assert.ok(JSON.stringify(parsed).includes('"type":"linkReference"'));
  assert.ok(JSON.stringify(parsed).includes('"url":"https://example.org"'));
  assert.equal(rows[0].renderText, undefined);
  const independent = index.update([complete, "[Link][ref]"]);
  assert.equal(independent.at(-1)!.renderText, undefined);
});

test("reference definitions update pending URLs, honor first wins, and reset", () => {
  const index = new ReasoningTranscriptIndex();
  const source = "[ref]\n\n[ref]: https://example.org";
  const row = () => index.update([source])[0];
  assert.match(row().renderText!, /https:\/\/example.org/);
  const updated = index.update([
    source + "/page\n\n[ref]: https://ignored.org",
  ]);
  assert.match(updated[0].renderText!, /https:\/\/example.org\/page/);
  assert.doesNotMatch(updated[0].renderText!, /ignored/);
  assert.equal(
    index.update(["[ref]\n\nNo definition"])[0].renderText,
    undefined,
  );
});

test("definitions inside quotes and lists retain document-wide scope", () => {
  for (const definition of [
    "> [ref]: https://example.org",
    "- [ref]: https://example.org",
    '> [ref]:\n>   https://example.org\n>   "Title"',
  ]) {
    const rows = new ReasoningTranscriptIndex().update([
      "[Link][ref]\n\nEarlier paragraph.\n\n" + definition,
    ]);
    const parsed = fromMarkdown(rows[0].renderText ?? rows[0].text);
    assert.ok(JSON.stringify(parsed).includes('"type":"linkReference"'));
    assert.ok(JSON.stringify(parsed).includes('"url":"https://example.org"'));
  }
});

test("synthesized definitions preserve entities and document-first precedence", () => {
  const rows = new ReasoningTranscriptIndex().update([
    '[Link][ref]\n\n[ref]: https://example.org/?x=&amp;amp; "&amp;amp;"',
  ]);
  const definition = fromMarkdown(rows[0].renderText!).children.find(
    (node) => node.type === "definition",
  )!;
  assert.equal(definition.url, "https://example.org/?x=&amp;");
  assert.equal(definition.title, "&amp;");
  const duplicates = new ReasoningTranscriptIndex().update([
    "[ref]: https://first.org\n\n> [ref]: https://second.org\n>\n> [Link][ref]",
  ]);
  assert.match(
    duplicates.at(-1)!.renderText!,
    /^\[ref\]: <https:\/\/first.org>/,
  );
});

test("oversized quoted items keep their enclosing blockquote", () => {
  const source = "> 1. " + "Long item ".repeat(3000);
  const rows = new ReasoningTranscriptIndex().update([source]);
  assert.equal(rows.map((row) => row.text).join(""), source);
  for (const row of rows) {
    const node = fromMarkdown(row.renderText ?? row.text).children[0];
    assert.equal(node.type, "blockquote");
    if (node.type === "blockquote") assert.equal(node.children[0].type, "list");
  }
});

test("oversized ordered, unordered, and nested items retain list containers", () => {
  for (const marker of ["1. ", "7) ", "- ", "- Parent\n  1. "]) {
    const source = marker + "Long item ".repeat(3000) + "\n";
    const rows = new ReasoningTranscriptIndex().update([source]);
    assert.equal(rows.map((row) => row.text).join(""), source);
    for (const [i, row] of rows.entries()) {
      const parsed = fromMarkdown(row.renderText ?? row.text);
      assert.equal(parsed.children[0].type, "list", row.key);
      assert.equal(
        row.listContinuationDepth ?? 0,
        i === 0 ? 0 : marker.includes("Parent") ? 2 : 1,
      );
      assert.ok(row.text.length <= REASONING_FRAGMENT_CHARACTERS);
    }
  }
});

test("a list split between items does not invent a nested continuation", () => {
  const source = Array.from(
    { length: 2000 },
    (_, i) => `${i + 1}. Item ${i}\n`,
  ).join("");
  const rows = new ReasoningTranscriptIndex().update([source]);
  assert.equal(rows.map((row) => row.text).join(""), source);
  for (const row of rows) {
    const list = fromMarkdown(row.renderText ?? row.text).children[0];
    assert.equal(list.type, "list");
    if (list.type !== "list") continue;
    assert.equal(list.start, Number.parseInt(row.text));
    assert.equal(row.listContinuationDepth ?? 0, 0);
    assert.ok(
      list.children.every((item) => item.children[0].type === "paragraph"),
    );
  }
});

test("a remount reuses the index it parsed before, bounded to the last eight messages", () => {
  const first = cachedReasoningTranscriptIndex("m1");
  assert.equal(cachedReasoningTranscriptIndex("m1"), first);
  const source = "Earlier paragraph.\n\n```js\nconst x = 1;\n```\n\nLater paragraph.";
  const fragments = first.update([source]);
  const again = cachedReasoningTranscriptIndex("m1").update([source]);
  assert.equal(again.length, fragments.length);
  for (let i = 0; i < fragments.length; i += 1) {
    assert.equal(again[i], fragments[i], "the same documents hand back the fragments already parsed");
  }
  for (let i = 2; i <= 9; i += 1) cachedReasoningTranscriptIndex(`m${i}`);
  assert.notEqual(cachedReasoningTranscriptIndex("m1"), first, "the oldest entry was evicted");
  const warm = cachedReasoningTranscriptIndex("m3");
  for (let i = 10; i <= 16; i += 1) cachedReasoningTranscriptIndex(`m${i}`);
  assert.equal(cachedReasoningTranscriptIndex("m3"), warm, "a recently used entry survives");
});
