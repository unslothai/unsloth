// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { markdownBlockFallback } from "../src/components/assistant-ui/markdown-block-fallback.ts";
import {
  extractHtmlFences,
  extractReactFences,
  fenceLanguage,
  isHtmlFence,
  isSvgFence,
  liveFence,
  reactFenceLang,
} from "../src/features/chat/artifacts/html-fences.ts";
import {
  cutOffLiveSource,
  findLiveFences,
} from "../src/features/chat/live/live-fences.ts";
import { mayHoldLive } from "../src/features/chat/live/live-word.ts";

const SVG = '<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>';
const PAGE = "<h1>Quiz</h1><script>go()</script>";
const FULL_PAGE = "<!doctype html><html><body>hi</body></html>";
const APP = "export default function App() { return <p>hi</p>; }";
const kind = (line: string, source: string, pages = true) =>
  liveFence(line, source, pages)?.kind ?? null;
const fenced = (info: string, body: string, run = "```") => `${run}${info}\n${body}\n${run}`;

test("live counts after a space, a dash or a colon, and nothing else does", () => {
  const live = ["svg live", "svg-live", "svg:live", "SVG Live", "svg  live", 'svg live title="A"', " svg live "];
  for (const line of live) {
    assert.equal(kind(line, SVG), "drawing", line);
    assert.equal(fenceLanguage(line).toLowerCase(), "svg", line);
    assert.equal(mayHoldLive(fenced(line, SVG)), true, line);
  }
  const code = ["svg", "svglive", "svg lively", "svg live-ish", "live", "live svg", "svg title live", "python live", "mermaid live", ""];
  for (const line of code) {
    assert.equal(kind(line, SVG), null, line);
  }
  assert.equal(mayHoldLive("Live in the moment. Write svg live on a card."), false);
  assert.equal(fenceLanguage("python startLine=10"), "python");
  assert.equal(fenceLanguage(""), "");
});

test("the content wins over the language", () => {
  for (const line of ["svg live", "html live", "xml live", "jsx live", "tsx live"]) {
    assert.equal(kind(line, SVG), "drawing", line);
    assert.equal(kind(line, SVG.replace("<circle", "<script>go()</script><circle")), "page", line);
    assert.equal(kind(line, SVG.replace("<circle", '<circle onclick="go()"')), "page", line);
  }
  assert.equal(kind("html live", PAGE), "page");
  assert.equal(kind("tsx live", APP), "page");
  assert.equal(kind("html live", "beam.html"), "page");
  assert.equal(kind("html live", `${SVG}<p>below</p>`), "page");
  assert.equal(kind("svg live", FULL_PAGE), "page");
  assert.equal(kind("svg live", "not a drawing"), "drawing");
  assert.equal(kind("xml live", "<note>hi</note>"), null);
  assert.equal(kind("xml live", `${SVG}${SVG}`), null);
});

test("an XML line, an SVG doctype and comments may stand around the one svg", () => {
  const lead =
    '<?xml version="1.0"?>\n<!-- a --><!-- b -->\n<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "x.dtd" [ <!ENTITY a "b"> ]>\n';
  assert.equal(kind("xml live", `${lead}${SVG}\n<!-- end -->\n`), "drawing");
  assert.equal(kind("html live", "<svg><svg><rect/></svg></svg>"), "drawing");
});

test("words in a label or a quoted value are no click handler", () => {
  const label = (text: string) => `<svg><text data-note="on = 1" x="1">${text}</text></svg>`;
  assert.equal(kind("svg live", label("Conductance = 0.5 S")), "drawing");
  assert.equal(kind("svg live", label("on = off")), "drawing");
  assert.equal(kind("svg live", "<svg><!-- <script> --><rect/></svg>"), "drawing");
});

test("with pages off, every page is code and drawings stay", () => {
  assert.equal(kind("svg live", SVG, false), "drawing");
  assert.equal(kind("html live", SVG, false), "drawing");
  const pages = [["html live", PAGE], ["tsx live", APP], ["svg live", FULL_PAGE], ["svg live", "<svg><script/></svg>"]];
  for (const [line, source] of pages) {
    assert.equal(kind(line, source, false), null, line);
  }
});

test("while a block is being written its language decides, until the source says otherwise", () => {
  assert.equal(kind("svg live", ""), "drawing");
  assert.equal(kind("svg live", '<svg viewBox="0 0'), "drawing");
  assert.equal(kind("html live", ""), "page");
  assert.equal(kind("html live", "<svg><rect/>"), "drawing");
  assert.equal(kind("html live", "<svg><rect/></svg><but"), "page");
  assert.equal(kind("xml live", "<?xml versi"), null);
});

test("a flood of open tags or comments is read in one pass", () => {
  const started = performance.now();
  const floods = ["<a ".repeat(50_000), "<!-- a -->".repeat(20_000), '<a "'.repeat(50_000), "<!--".repeat(50_000)];
  for (const flood of floods) {
    kind("svg live", flood);
    kind("svg live", `<svg/>${flood}`);
    kind("svg live", `<svg>${flood}`);
  }
  assert.ok(performance.now() - started < 2_000);
});

test("cards and pictures read the language without the mark", () => {
  assert.equal(isSvgFence({ language: "svg-live", source: SVG }), true);
  assert.equal(isHtmlFence({ language: "html live", source: FULL_PAGE }), true);
  assert.equal(reactFenceLang("tsx live", APP), "tsx");
  const text = [fenced("html live", FULL_PAGE), fenced("html", FULL_PAGE), fenced("jsx-live", APP)].join("\n\n");
  assert.equal(extractHtmlFences(text).length, 2);
  assert.equal(extractReactFences(text).length, 1);
  // Where pages are off, a live reply still needs today's card for them.
  const own = liveFence("html live", FULL_PAGE) ? 1 : 0;
  assert.equal(extractHtmlFences(text, true).length, 2 - own);
  assert.equal(extractReactFences(text, true).length, 1 - own);
});

test("the block renderer's fallback keeps the whole first line", () => {
  for (const run of ["~~~", "````"]) {
    const block = markdownBlockFallback(fenced("svg live", SVG, run));
    assert.deepEqual([block.language, block.info, block.text], ["svg", "svg live", SVG], run);
  }
  assert.equal(markdownBlockFallback("  ```svg-live\n  <svg/>\n  ```").language, "svg");
  assert.equal(markdownBlockFallback("plain").info, "");
});

test("live blocks are found in lists, quotes, tildes and longer fences", () => {
  const block = fenced("svg live", SVG);
  const inList = `1. Look:\n\n   ${block.replaceAll("\n", "\n   ")}\n\n2. Next`;
  const inQuote = `> ${block.replaceAll("\n", "\n> ")}`;
  for (const part of [inList, inQuote, fenced("svg live", SVG, "~~~"), fenced("svg:live", SVG, "````")]) {
    const text = `Intro\n\n${part}`;
    const [found, ...rest] = findLiveFences(text, true);
    assert.equal(rest.length, 0, part);
    assert.deepEqual([found?.kind, found?.source, found?.closed], ["drawing", SVG, true], part);
    assert.match(text.slice(found?.start, found?.end), /^(`{3,}|~{3,})svg[ :]live[\s\S]*(`{3}|~{3})$/);
  }
});

test("a script with [^0-9] in it stays one block", () => {
  const page = '<input id="a"><script>a.value.replace(/[^0-9]/g, "")</script>';
  assert.deepEqual(
    findLiveFences(`Try it:\n\n${fenced("html live", page)}\n\nDone.`, true).map((fence) => [
      fence.kind,
      fence.source,
      fence.closed,
    ]),
    [["page", page, true]],
  );
});

test("only an unclosed block at the end was cut off, and never a copy of a finished one", () => {
  const done = fenced("html live", PAGE);
  const open = (body: string) => `\`\`\`html live\n${body}`;
  assert.equal(cutOffLiveSource(`${done}\n\nAgain:\n\n${open("<h1>Qu")}`, true), "<h1>Qu");
  assert.equal(cutOffLiveSource(`${done}\n\nAgain:\n\n${open(`${PAGE}\n`)}`, true), null);
  assert.equal(cutOffLiveSource(`${done}\n\nMore words`, true), null);
  // A quote that ends without the closing line has closed its block.
  const quoted = "> ```svg live\n> <svg/>\n\nMore words";
  assert.equal(cutOffLiveSource(quoted, true), null);
  assert.equal(findLiveFences(quoted, true)[0]?.closed, true);
  // Marks that are too short, or stand behind a quote sign, close nothing.
  for (const text of ["````svg live\n<svg/>\n```", "```svg live\n<svg/>\n> ```", "```svg live"]) {
    assert.equal(findLiveFences(text, true)[0]?.closed, false, text);
  }
});

test("Windows line ends change nothing", () => {
  const source = "<svg>\n<rect/>\n</svg>";
  const text = `${fenced("svg live", source)}\n\n\`\`\`svg live\n${source}`.replaceAll("\n", "\r\n");
  assert.deepEqual(findLiveFences(text, true).map((fence) => fence.closed), [true, false]);
  assert.equal(cutOffLiveSource(text, true), null);
});
