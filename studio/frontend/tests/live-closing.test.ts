// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { closeLiveBlocks } from "../src/features/chat/live/live-closing.ts";
import { findLiveFences } from "../src/features/chat/live/live-fences.ts";

const SVG = '<svg viewBox="0 0 10 10">\n<title>Loop</title>\n<svg x="1"/><circle r="4"/>\n</svg>';
const PAGE = "<!doctype html>\n<title>Quiz</title>\n<script>\nconst a = '</html>';\n</script>";
const WORDS = "The loop starts at the pump.\n\n1. **First** it heats.";
const RUN = "```";
const block = (info: string, body: string) => `Look:\n\n${RUN}${info}\n${body}\n${RUN}`;
const open = (info: string, body: string) => `Look:\n\n${RUN}${info}\n${body}`;

test("a block ends where its drawing or page ends, however the model closed it", () => {
  const blocks = [["svg live", SVG], ["html live", SVG], ["html live", PAGE], ["html live", `${PAGE}\n</html>`], ["html live", "beam.html"]];
  for (const [info, body] of blocks) {
    const good = block(info, body);
    for (const bad of [`${open(info, body)}\n\n${WORDS}`, `${open(info, body)}${RUN}\n\n${WORDS}`, `${open(info, body)} ${RUN} \n\n${WORDS}`]) {
      assert.equal(closeLiveBlocks(bad), `${good}\n\n${WORDS}`, bad);
      assert.deepEqual(findLiveFences(bad, true).map(({ source, closed }) => [source, closed]), [[body, true]]);
    }
    assert.equal(closeLiveBlocks(`${open(info, body)}${RUN}`), good);
  }
  assert.equal(closeLiveBlocks(`${open("svg live", SVG)}${RUN} ${WORDS}`), `${block("svg live", SVG)}\n${WORDS}`);
  assert.equal(closeLiveBlocks(`${open("svg live", SVG)}\n${WORDS}`), `${block("svg live", SVG)}\n${WORDS}`);
  const app = "export default function App() {\n  return <p>hi</p>;\n}";
  assert.equal(closeLiveBlocks(`${open("jsx live", app)}${RUN}\n\n${WORDS}`), `${block("jsx live", app)}\n\n${WORDS}`);
  assert.equal(closeLiveBlocks(`${open("html live", "<b>1</b>")}${RUN}\n\n${WORDS}`), `${block("html live", "<b>1</b>")}\n\n${WORDS}`);
});

test("each block in a reply is closed on its own, also in a list", () => {
  const two = `${open("svg live", SVG)}\n\nAnd:\n\n${open("svg live", SVG)}\n\n${WORDS}`;
  assert.equal(closeLiveBlocks(two), `${block("svg live", SVG)}\n\nAnd:\n\n${block("svg live", SVG)}\n\n${WORDS}`);
  const [svg, next] = [open("svg live", SVG), `${RUN}html live\n<b>1</b>\n${RUN}\n\nTwo.`];
  assert.equal(closeLiveBlocks(`${svg}\n\n${next}`), `${block("svg live", SVG)}\n\n${next}`);
  const inList = `1. One\n\n   ${RUN}svg live\n   <svg/>\n\n   Below it.`;
  assert.equal(closeLiveBlocks(inList), `1. One\n\n   ${RUN}svg live\n   <svg/>\n   ${RUN}\n\n   Below it.`);
});

test("text that is right, unfinished or no live block stays as it is", () => {
  const same = [
    `${block("html live", PAGE)}\n\n${WORDS}`,
    block("html live", `<script src="a.js"></script>\n\nPick <b>one</b>.`),
    block("html live", "<script>const n = 42;</script>\n\nResult: <b>0</b>"),
    block("html live", "<textarea>\n</html>\nwords</textarea><!-- </html>\nwords -->"),
    block("html live", "<script>\nconst page = `<html></html>`;\nrun(page);\n</script>"),
    `${block("html live", `<script>\nconst ask = (code) => \`Explain:\n\${code}${RUN}\nBe short.\`;\n</script>`)}\n\nDone.`,
    `${RUN}\`html live\n<pre>\n${RUN}svg live\n</pre>\n${RUN}\`\n\nDone.`,
    `- ${RUN}svg live\n  <svg/>\n\nBelow.`,
    `~~~md\n${open("svg live", SVG)}\n\n${WORDS}\n~~~`,
    open("svg live", "<svg>\n<circle"),
  ];
  for (const text of same) assert.equal(closeLiveBlocks(text), text, text);
});

test("examples inside a live page stay in that page", () => {
  for (const tag of ["textarea", "pre", "script"]) {
    const body = `<${tag}>\n${RUN}svg live\n<svg/>\n${RUN}</${tag}>\n<button>Try it</button>`;
    const reply = block("html live", body);
    assert.equal(closeLiveBlocks(reply), reply);
    assert.deepEqual(findLiveFences(reply, true).map((page) => page.source), [body]);
  }
});

test("while a reply arrives, a closed block stays closed", () => {
  for (const ending of ["\n\n", RUN + "\n\n", " " + RUN + " ", "\n" + RUN + "\n\n", "\n"]) {
    const reply = `${open("svg live", SVG)}${ending}${WORDS}\n\n${RUN}py\nx\n${RUN}`;
    let closed = false;
    for (let end = 1; end <= reply.length; end += 1) {
      const now = findLiveFences(reply.slice(0, end))[0]?.closed ?? false;
      assert.ok(now || !closed, JSON.stringify(reply.slice(0, end)));
      closed = now;
      assert.equal(closeLiveBlocks(closeLiveBlocks(reply.slice(0, end))), closeLiveBlocks(reply.slice(0, end)));
    }
    assert.ok(closed);
  }
});

test("a model that repeats itself doesn't slow the chat down", () => {
  const started = performance.now();
  const parts = ["<svg/>\nword\n```svg live\n", "<script></script>\n\nword ", "<script ", "<!--", "</html>", "; ", "```\n", "```py\n", "\n ", "~", "<svg><script>", "<script>a</script>\n\nword `x` ", "div", "x) ```\n"];
  for (const part of parts) {
    for (const info of ["svg live\n<svg><", "html live\n<", "html live\n"]) closeLiveBlocks(`${RUN}${info}${part.repeat(20_000)}\``);
  }
  assert.ok(performance.now() - started < 2_000);
});
