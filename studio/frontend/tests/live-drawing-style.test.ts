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
    '<g font-size="10"><text x="200" y="60" font-size="1.2em">Revenue per region in 2026</text></g>',
    '<g font-size="30"><text x="200" y="60" font-size=".75rem">Revenue per region in 2026</text></g>',
    '<text x="50%" y="50%" text-anchor="middle">This label sits in the middle</text>',
    '<text x="200" y="85" stroke="#fff">Outlined</text><text x="200" y="85">Outlined</text>',
    '<text x="200" y="85" stroke="#fff">Two words</text><text x="200" y="85">\n  Two\n  words\n</text>',
    '<text x="200" y="85" fill="#999">Shadow</text><text x="198" y="83">Shadow</text>',
    `<g>${FADE}<text x="200" y="85">1. Water warms up</text></g><g>${FADE}<text x="200" y="85">2. Vapour rises</text></g>`,
    many(8, (i) => `<text x="60" y="${40 + i * 16}">+</text>`),
    many(5, (i) => `<text x="60" y="${40 + i * 15}" font-size="14">yes</text>`),
    `<text x="200" y="85" text-anchor="middle">Closed</text><text x="200" y="85" text-anchor="middle" opacity="0">Open${FADE}</text>`,
    `<g>${FADE}<rect x="125" y="40" width="150" height="40"/></g><g>${FADE}<text x="200" y="65" text-anchor="middle">A longer sentence later</text></g>`,
  ]) {
    assert.doesNotMatch(draw(content).svg, /translate|font-size:/, content);
  }
  assert.match(draw('<text x="390" y="50">Past the edge</text>').svg, /translate/);
});

test("words that fade are fitted like others, words that move are left alone", () => {
  const label = '<rect x="10" y="10" width="140" height="40"/><text x="80" y="35" text-anchor="middle">Authentication service</text>';
  const css = (frames: string) => `<style>@keyframes step{${frames}}</style><g style="animation:step 6s infinite">${label}</g>`;
  for (const content of [
    `<g>${FADE}${label}</g>`,
    `${FADE}${label}`,
    `<g id="a">${label}</g><set href="#a" attributeName="visibility" to="visible" begin="1s"/>`,
    css("0%{opacity:0}50%,100%{opacity:1}"),
  ]) {
    assert.match(draw(content).svg, /font-size:10px/, content);
  }
  for (const content of [
    `<g>${FADE}<animateMotion path="M0 0H50" dur="6s"/>${label}</g>`,
    css("0%{opacity:0;transform:translateX(9px)}100%{opacity:1}"),
  ]) {
    assert.doesNotMatch(draw(content).svg, /translate\(\S+ |font-size:/, content);
  }
});

test("words printed over others move to a free place beside them", () => {
  const months = many(12, (i) => `<text x="${20 + i * 32}" y="100" font-size="12">M${i + 1}.</text>`);
  for (const content of [
    `${months}<text x="200" y="93" text-anchor="middle">Average rainfall by month in London</text>`,
    '<text x="100" y="50">Yes</text><text x="100" y="58">Yes</text>',
    '<text x="100" y="50">Yes</text><text x="108" y="50">Yes</text>',
    `<g>${FADE}<text x="100" y="85">Water warms up</text><text x="110" y="90">Vapour rises</text></g>`,
  ]) {
    assert.equal(draw(content).svg.match(/translate/g)?.length, 1, content);
  }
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
  const boxes = (count: number, arrows: number) =>
    many(count, (i) => `<box id="b${i}" text="Box ${i}"/>`) + many(arrows, (i) => `<arrow from="b${i % count}" to="b${(i * 7 + 1) % count}" text="step ${i}"/>`);
  const rules = many(60, (i) => `.c${i}{fill:red}@keyframes k${i}{0%{opacity:0}50%{opacity:1}to{opacity:0}}`);
  const moving = `<style>${rules}</style><g><g>${many(220, () => "<rect/>")}</g></g>`;
  for (const content of [boxes(40, 60), moving]) assert.match(draw(content).svg, /^<svg/);
  assert.match(draw(boxes(3, 61), 'class="sequence"').svg, /^<svg/);
  const corners = `<box id="a" col="1" row="1"/><box id="b" col="12" row="40"/>${many(30, () => '<arrow from="a" to="b"/>')}`;
  const styled = `<style>${many(60, () => ".b{fill:red}")}</style>${boxes(700, 0)}`;
  const nested = `<style>${many(300, () => "g g .b{fill:red}")}</style>${"<g>".repeat(400)}<text class="b">w</text>${"</g>".repeat(400)}`;
  for (const content of [boxes(2900, 20), corners, styled, nested, "<g/>".repeat(3001)]) assert.equal(read(content), "tooLarge");
});

test("the file of a drawing holds nothing that could run", () => {
  const { svg } = draw('<a href="javascript:alert(1)"><text x="9" y="20">Words</text></a>', undefined, { file: true });
  assert.match(svg, /Words/);
  assert.doesNotMatch(svg, /javascript/);
  const joined = '<animate id="var(--ink,"><desc>)" onbegin="alert(1)" class="var(--ink,</desc><g id=")"/><desc>var(--ink,</desc></animate><desc>)</desc>';
  const file = new DOMParser().parseFromString(draw(joined, undefined, { file: true }).svg, "image/svg+xml");
  for (const element of Array.from(file.getElementsByTagName("*"))) assert.ok(!element.hasAttribute("onbegin"));
});

test("the file of a drawing holds its colors, but not in the words", () => {
  const content = '<style>.a{stroke:var(--bad)}</style><rect fill="var(--accent, red)"/><text x="9" y="20">var(--ink)</text>';
  const { svg } = draw(content, undefined, { file: true });
  for (const part of [".a{stroke:#a33}", 'fill="#175"', ">var(--ink)</text>"]) assert.ok(svg.includes(part), part);
});
