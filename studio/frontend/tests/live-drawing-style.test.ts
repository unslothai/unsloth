// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { DOMParser, XMLSerializer } from "@xmldom/xmldom";

Object.assign(globalThis, { DOMParser, XMLSerializer, CSS: { supports: () => false } });
const { needsWhite, styledDrawing } = await import("../src/features/chat/live/drawing-style.ts");
const { readDrawing } = await import("../src/features/chat/live/drawing-svg.ts");

const COLORS = { ink: "#111", muted: "#666", line: "#888", surface: "#eee", accent: "#175", good: "#275", bad: "#a33", flow: "#26c" };
const read = (content: string, attributes = 'viewBox="0 0 400 200"') => readDrawing(`<svg ${attributes}>${content}</svg>`);
function draw(content: string, attributes?: string, as?: { file?: boolean }) {
  const drawing = read(content, attributes);
  assert.ok(typeof drawing !== "string", String(drawing));
  return { drawing, svg: styledDrawing(drawing, COLORS, as) };
}
const many = (count: number, one: (i: number) => string) => Array.from({ length: count }, (_, i) => one(i)).join("");
const GROUND = '<rect width="100%" height="100%" fill="#f4f4f5"/>';
const FADE = '<animate attributeName="opacity" values="0;1" dur="6s"/>';

test("words that a model placed well stay where they are, as large as they were", () => {
  for (const content of [
    `${GROUND}<text x="12" y="36" font-size="18">Monthly revenue</text>`,
    '<text x="200" y="60" text-anchor="middle" font-size="150%">In percent</text>',
    '<text x="200" y="60" text-anchor="middle" font-size="1.5em">In em</text>',
    '<text x="50%" y="50%" text-anchor="middle">This label sits in the middle</text>',
    '<text x="200" y="85" stroke="#fff">Outlined</text><text x="200" y="85">Outlined</text>',
    `<g>${FADE}<text x="200" y="85">1. Water warms up</text></g><g>${FADE}<text x="200" y="85">2. Vapour rises</text></g>`,
  ]) {
    assert.doesNotMatch(draw(content).svg, /translate|font-size:/, content);
  }
  assert.match(draw('<text x="390" y="50">Past the edge</text>').svg, /translate/);
});

test("a ground given in percent is behind the whole drawing", () => {
  assert.equal(needsWhite(draw(`${GROUND}<text x="200" y="100">Hi</text>`).drawing), true);
});

test("a class for a chart does nothing to a drawing without bars", () => {
  const { drawing } = draw('<rect x="40" y="60" width="60" height="120"/>', 'class="chart" viewBox="0 0 400 200"');
  assert.deepEqual([...drawing.viewBox], [0, 0, 400, 200]);
});

test("a drawing with a great many parts is drawn, one that would freeze the window is not", () => {
  const year = many(365, (i) => `<text x="${(i % 31) * 12}" y="${Math.floor(i / 31) * 16}" font-size="8">${i}</text>`);
  const loop = many(2000, (i) => `<text x="40" y="60">Step ${i}</text>`);
  for (const content of [year, loop]) assert.match(draw(content).svg, /^<svg/);
  const boxes = many(70, (i) => `<box id="b${i}" text="Box ${i}"/>`) + many(70, (i) => `<arrow from="b${i}" to="b${(i * 7) % 70}"/>`);
  const nested = `<style>${many(300, () => "g g .b{fill:red}")}</style>${"<g>".repeat(400)}<text class="b">w</text>${"</g>".repeat(400)}`;
  for (const content of [boxes, nested, "<g/>".repeat(3001)]) assert.equal(read(content), "unreadable");
});

test("the file of a drawing holds nothing that could run", () => {
  const { svg } = draw('<a href="javascript:alert(1)"><text x="9" y="20">Words</text></a>', undefined, { file: true });
  assert.match(svg, /Words/);
  assert.doesNotMatch(svg, /javascript/);
});
