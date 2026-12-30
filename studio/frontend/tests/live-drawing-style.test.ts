// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { DOMParser, XMLSerializer } from "@xmldom/xmldom";

Object.assign(globalThis, { DOMParser, XMLSerializer, CSS: { supports: () => false } });
const { styledDrawing } = await import("../src/features/chat/live/drawing-style.ts");
const { readDrawing } = await import("../src/features/chat/live/drawing-svg.ts");

const COLORS = { ink: "#111", muted: "#666", line: "#888", surface: "#eee", accent: "#175", good: "#275", bad: "#a33", flow: "#26c" };
const read = (content: string) => readDrawing(`<svg viewBox="0 0 400 200">${content}</svg>`);
function file(content: string) {
  const drawing = read(content);
  assert.ok(typeof drawing !== "string", String(drawing));
  return styledDrawing(drawing, COLORS, { file: true });
}
const many = (count: number, one: (i: number) => string) => Array.from({ length: count }, (_, i) => one(i)).join("");

test("a drawing with a great many parts is drawn, one that would freeze the window is not", () => {
  const boxes = (count: number) => many(count, (i) => `<box id="b${i}" text="Box ${i}"/>`);
  for (const content of [many(2000, (i) => `<text x="40" y="60">Step ${i}</text>`), boxes(40)]) assert.match(file(content), /^<svg/);
  const nested = `<style>${many(300, () => "g g .b{fill:red}")}</style>${"<g>".repeat(400)}<text class="b">w</text>${"</g>".repeat(400)}`;
  for (const content of [boxes(2900), nested, "<g/>".repeat(3001)]) assert.equal(read(content), "tooLarge");
});

test("the file of a drawing holds nothing that could run", () => {
  const svg = file('<a href="javascript:alert(1)"><text x="9" y="20">Words</text></a>');
  assert.match(svg, /Words/);
  assert.doesNotMatch(svg, /javascript/);
  const joined = '<animate id="var(--ink,"><desc>)" onbegin="alert(1)" class="var(--ink,</desc><g id=")"/><desc>var(--ink,</desc></animate><desc>)</desc>';
  const parsed = new DOMParser().parseFromString(file(joined), "image/svg+xml");
  for (const element of Array.from(parsed.getElementsByTagName("*"))) assert.ok(!element.hasAttribute("onbegin"));
});
