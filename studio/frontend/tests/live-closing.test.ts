// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { partsImageTokens, partsPrecedingText } from "../src/components/assistant-ui/message-derived.ts";
import { extractHtmlFences } from "../src/features/chat/artifacts/html-fences.ts";
import { closeLiveBlocks } from "../src/features/chat/live/live-closing.ts";
import { cutOffLiveSource, findLiveFences, liveSource } from "../src/features/chat/live/live-fences.ts";
import { withLiveTitles } from "../src/features/chat/live/live-text.ts";
import { stripSearchImageTokens } from "../src/features/chat/search-images/search-images.ts";
import { renderConversationBlocks } from "../src/features/chat/utils/conversation-markdown.ts";
import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SVG = '<svg viewBox="0 0 10 10">\n<title>Loop</title>\n<svg x="1"/><circle r="4"/>\n</svg>';
const PAGE = "<!doctype html>\n<title>Quiz</title>\n<script>\nconst a = '</html>';\n</script>";
const WORDS = "The loop starts at the pump.\n\n1. **First** it heats.";
const RUN = "```";
const NAMES = { drawing: "Drawing", page: "Page" };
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

test("a closing line below the words is not the start of another block", () => {
  const late = `${open("svg live", SVG)}\n\n${WORDS}\n${RUN}`;
  assert.equal(closeLiveBlocks(late), `${block("svg live", SVG)}\n\n${WORDS}\n`);
  const code = `${RUN}py\nx = 1\n${RUN}`;
  assert.equal(closeLiveBlocks(`${late}\n\n${code}`), `${block("svg live", SVG)}\n\n${WORDS}\n\n\n${code}`);
  const plain = `${open("svg live", SVG)}\n\n${WORDS}\n${RUN}\nx = 1\n${RUN}\n`;
  assert.equal(closeLiveBlocks(plain), `${block("svg live", SVG)}\n\n${WORDS}\n${RUN}\nx = 1\n${RUN}\n`);
});

test("whatever else the model adds at the end, only the words below are left", () => {
  const good = block("svg live", SVG);
  const body = open("svg live", SVG);
  const formula = `The formula:\n\n${RUN}\nP = U * I\n${RUN}\n\nMore.`;
  const cases = [
    [`${body}${RUN}\n${RUN}\n\n${WORDS}`, `${good}\n\n\n${WORDS}`],
    [`${body}${RUN}\n\n${WORDS}\n${RUN}\n\nMore.`, `${good}\n\n${WORDS}\n\n\nMore.`],
    [`${body} ${WORDS}\n${RUN}\n\nMore.`, `${good}\n ${WORDS}\n\n\nMore.`],
    [`${body}\n\n${WORDS}\n${RUN}\n\n${formula}`, `${good}\n\n${WORDS}\n\n\n${formula}`],
    [`${body}\n\n${WORDS}\n${RUN}\nMore.`, `${good}\n\n${WORDS}\n\nMore.`],
    [`${body}\n\n${formula}`, `${good}\n\n${formula}`],
  ];
  for (const [bad, right] of cases) assert.equal(closeLiveBlocks(bad), right, bad);
  const pages = [`${SVG}\n<button>Go</button>\n<script>\ngo();\n</script>`, `<!doctype html>\n<title>Wheel</title>\n${SVG}`];
  const tag = 'It is a plain `<input type="range">` for x<y. Press <kbd>R</kbd>.<br>CO<sub>2</sub>';
  for (const page of pages) assert.equal(closeLiveBlocks(`${open("html live", page)}\n\n${tag}`), `${block("html live", page)}\n\n${tag}`);
});

test("each block in a reply is closed on its own, also in a list", () => {
  const two = `${open("svg live", SVG)}\n\nAnd:\n\n${open("svg live", SVG)}\n\n${WORDS}`;
  assert.equal(findLiveFences(two).length, 2);
  assert.equal(withLiveTitles(two, NAMES), `Look:\n\nLoop\n\nAnd:\n\nLook:\n\nLoop\n\n${WORDS}`);
  const listed = `1. ${RUN}bash\n   npm i\n   ${RUN}\n\n`;
  assert.equal(closeLiveBlocks(`${listed}${open("svg live", SVG)}\n\n${WORDS}`), `${listed}${block("svg live", SVG)}\n\n${WORDS}`);
  const [svg, next] = [open("svg live", SVG), `${RUN}html live\n<b>1</b>\n${RUN}\n\nTwo.`];
  assert.equal(closeLiveBlocks(`${svg}\n\n${next}`), `${block("svg live", SVG)}\n\n${next}`);
  assert.equal(closeLiveBlocks(`${open("jsx live", "f();")}\n${next}`), `${block("jsx live", "f();")}\n${next}`);
  const inList = `1. One\n\n   ${RUN}svg live\n   <svg/>\n\n   Below it.`;
  assert.equal(closeLiveBlocks(inList), `1. One\n\n   ${RUN}svg live\n   <svg/>\n   ${RUN}\n\n   Below it.`);
});

test("text that is right, unfinished or no live block stays as it is", () => {
  const same = [
    WORDS,
    `${block("svg live", SVG)}\n\n${WORDS}`,
    `${block("html live", PAGE)}\n\n${WORDS}`,
    block("svg live", SVG).replaceAll("\n", "\r\n"),
    block("html live", `<script src="a.js"></script>\n\nPick <b>one</b>.`),
    block("html live", `${SVG}\nPick <button>one</button>`),
    block("html live", "<textarea>\n</html>\nwords</textarea><!-- </html>\nwords -->"),
    block("html live", "<script>\nconst page = `<html></html>`;\nrun(page);\n</script>"),
    block("svg live", `${SVG}\n<!-- the end -->`),
    `${block("html live", '<iframe srcdoc="<html><b>Hi</b></html>"></iframe>\n<p>Below</p>')}\n\nDone.`,
    `${block("svg live", '<svg>\n<script>\nconst end = "</svg>";\nsave(end);\n</script>\n</svg>')}\n\nDone.`,
    open("html live", '<script src="a.js"></script>\n\nYour score: <'),
    `${block("html live", `<script>\nconst ask = (code) => \`Explain:\n\${code}${RUN}\nBe short.\`;\n</script>`)}\n\nDone.`,
    `${RUN}\`html live\n<pre>\nfoo();${RUN}\nbar\n</pre>\n${RUN}\`\n\nDone.`,
    `${RUN}\`html live\n<pre>\n${RUN}svg live\n</pre>\n${RUN}\`\n\nDone.`,
    `${block("html live", "Source: beam.html (copy)\n<p>x</p>")}\n\nDone.`,
    `- ${RUN}svg live\n  <svg/>\n\nBelow.`,
    `${RUN}svg\n${SVG}\n\n${WORDS}`,
    `~~~md\n${open("svg live", SVG)}\n\n${WORDS}\n~~~`,
    open("svg live", SVG),
    open("svg live", `${SVG}\n\n`),
    open("svg live", `${SVG}\n\n\`\``),
    open("svg live", "<svg>\n<circle"),
    open("html live", PAGE),
  ];
  for (const text of same) assert.equal(closeLiveBlocks(text), text, text);
});

test("the whole reply is read, spoken and listed, and only a cut off block counts as one", () => {
  const bad = `${open("svg live", SVG)}\n\n${WORDS}\n\n${RUN}html\n<p>copy me</p>\n${RUN}`;
  assert.equal(markdownToSpeechText(bad, NAMES).includes("The loop starts at the pump."), true);
  assert.equal(extractHtmlFences(closeLiveBlocks(bad), true).length, 1);
  assert.equal(cutOffLiveSource(bad), null);
  assert.equal(cutOffLiveSource(`${bad}\n\n${open("svg live", "<svg><circle")}`), "<svg><circle");
});

test("a picture from the web below the block is found once and never read or copied as text", () => {
  const token = "[[img:0123456789ab]]";
  const bad = `${open("svg live", SVG)}\n\n${WORDS}\n\n${token}\n\nMore.`;
  const parts = [{ type: "text", text: bad }, { type: "text", text: "End." }];
  assert.equal(partsImageTokens(parts), token);
  assert.equal(partsPrecedingText(parts, 1), closeLiveBlocks(bad));
  assert.equal(stripSearchImageTokens(bad), `${block("svg live", SVG)}\n\n${WORDS}\n\nMore.`);
});

test("an exported chat keeps every word below its drawings", async () => {
  const bad = `${open("svg live", SVG)}${RUN}\nFirst words.\n\n${open("svg live", SVG)}\n\nLast words.`;
  assert.equal(renderConversationBlocks([{ kind: "text", text: bad }]).trim(), closeLiveBlocks(bad));
  const { withDrawingPictures } = loadWithStubs<typeof import("../src/features/chat/live/drawing-png.ts")>(
    new URL("../src/features/chat/live/drawing-png.ts", import.meta.url),
    {
      "./drawing-picture.ts": { stillPicture: async () => "data:image/png;base64,AAAA" },
      "./drawing-svg.ts": { readDrawing: () => ({ width: 100 }) },
      "./live-closing.ts": { closeLiveBlocks },
      "./live-colors.ts": { liveColors: () => ({}) },
      "./live-fences.ts": { cutOffLiveSource, findLiveFences, liveSource },
      "./live-names.ts": { liveNames: () => NAMES },
      "./live-text.ts": { liveTitle: () => "Loop" },
      "../utils/continuation.ts": { endedEarlyInPart: () => false },
    },
  );
  const [part] = await withDrawingPictures([{ type: "text", text: bad }], {}, 1_000);
  const lines = String(part.text).split("\n").filter(Boolean);
  const picture = "![Loop](data:image/png;base64,AAAA)";
  assert.deepEqual(lines, ["Look:", picture, "First words.", "Look:", picture, "Last words."]);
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
