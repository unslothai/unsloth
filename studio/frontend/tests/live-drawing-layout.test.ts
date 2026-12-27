// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { DOMParser } from "@xmldom/xmldom";

Object.assign(globalThis, { DOMParser });
const { readDrawing } = await import("../src/features/chat/live/drawing-svg.ts");

type Place = { x: number; y: number; w: number; h: number };

function draw(source: string, writing = false) {
  const drawing = readDrawing(source, writing);
  assert.ok(typeof drawing !== "string", String(drawing));
  const all = (name: string) => Array.from(drawing.svg.getElementsByTagName(name));
  const number = (element: Element, name: string) => Number(element.getAttribute(name));
  const rects = all("rect").map((rect): Place => ({ x: number(rect, "x"), y: number(rect, "y"), w: number(rect, "width"), h: number(rect, "height") }));
  const words = all("text").map((text) => {
    const size = number(text, "font-size");
    const w = (text.textContent ?? "").length * size * 0.55;
    const anchor = text.getAttribute("text-anchor");
    const x = number(text, "x") - (anchor === "middle" ? w / 2 : anchor === "end" ? w : 0);
    return { text: text.textContent ?? "", x, y: number(text, "y") - size * 0.8, w, h: size };
  });
  const lines = all("path")
    .filter((path) => path.getAttribute("fill") === "none" && !path.getAttribute("d")?.includes("A"))
    .flatMap((path) => {
      const points: number[][] = [];
      for (const [, x, y] of (path.getAttribute("d") ?? "").matchAll(/(-?[\d.]+) (-?[\d.]+)/g)) points.push([Number(x), Number(y)]);
      return points.slice(1).map((to, i) => [points[i], to]);
    });
  return { drawing, all, rects, words, lines };
}

const overlap = (a: Place, b: Place) =>
  Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) > 1 && Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > 1;
const between = ([[x, y], [toX, toY]]: number[][]): Place => ({ x: Math.min(x, toX) - 1, y: Math.min(y, toY) - 1, w: Math.abs(toX - x) + 2, h: Math.abs(toY - y) + 2 });

function assertClear({ drawing, rects, words, lines }: ReturnType<typeof draw>) {
  const [left, top, width, height] = drawing.viewBox;
  for (const [i, word] of words.entries()) {
    assert.ok(word.x >= left && word.x + word.w <= left + width, `"${word.text}" is past a side`);
    assert.ok(word.y >= top && word.y + word.h <= top + height, `"${word.text}" is past the top or bottom`);
    for (const other of words.slice(i + 1)) assert.ok(!overlap(word, other), `"${word.text}" is on "${other.text}"`);
    for (const line of lines) assert.ok(!overlap(word, between(line)), `a line runs through "${word.text}"`);
    for (const rect of rects) {
      if (!overlap(word, rect)) continue;
      assert.ok(word.x >= rect.x && word.x + word.w <= rect.x + rect.w, `"${word.text}" is wider than its box`);
    }
  }
}

const LOOP = `<svg cols="3"><title>Heat pump</title>
  <box id="a" col="1" row="1" text="Evaporator" note="takes heat from the air outside"/>
  <box id="b" col="3" row="1" text="Compressor" fill="var(--accent)"/>
  <box id="c" col="3" row="2" text="Condenser"/><box id="d" col="1" row="2" text="Expansion valve"/>
  <arrow class="flow" from="a" to="b" text="cool gas"/><arrow class="flow" from="b" to="c" text="hot, high pressure gas"/>
  <arrow class="flow" from="c" to="d" text="warm liquid"/><arrow class="flow" from="d" to="a" text="cold liquid"/></svg>`;

test("boxes and arrows find their places, with nothing on top of the words", () => {
  const plant = `<svg cols="4">${["Reactor", "Steam generator", "Turbine", "Generator"].map((text, i) => `<box id="${i}" col="${i + 1}" row="1" text="${text}"/>`).join("")}
    <box id="c" col="3" row="2" text="Condenser"/><box id="t" col="2" row="3" text="Cooling tower"/>
    <arrow from="0" to="1" text="hot water"/><arrow from="1" to="0" text="cooler water"/><arrow from="1" to="2" text="steam"/>
    <arrow from="2" to="3" text="spins"/><arrow from="2" to="c" text="used steam"/><arrow from="c" to="1" text="water back"/>
    <arrow from="c" to="t" text="warm water"/><arrow from="t" to="c" text="cool water"/><arrow from="3" to="0" text="runs the pumps"/></svg>`;
  for (const source of [LOOP, plant]) assertClear(draw(source));
  const { rects, all } = draw(LOOP);
  assert.equal(rects.length, 4);
  assert.deepEqual([rects[0].y, rects[2].x], [rects[1].y, rects[1].x], "rows and columns are straight");
  assert.equal(all("path").filter((path) => path.getAttribute("class") === "flow").length, 4);
  assert.equal(all("polygon").length, 4);
  for (const name of ["box", "arrow"]) assert.equal(all(name).length, 0);
});

test("a picture drawn beside its space in a box is still seen", () => {
  const spaceOf = (shapes: string) => {
    const [place] = draw(`<svg><box id="a" text="Tank">${shapes}</box></svg>`).all("svg");
    return (place.getAttribute("viewBox") ?? "").split(" ").map(Number);
  };
  const shown = [
    ['<rect x="190" y="80" width="30" height="60"/>', [190, 80, 220, 140]],
    ['<rect x="10" y="10" width="80" height="100"/>', [10, 10, 90, 110]],
    ['<path d="M150 100 h20 v-20 l-10 -10 z"/>', [150, 70, 170, 100]],
    ['<path d="M100 200 A20 20 0 0 1 140 200"/>', [100, 180, 140, 200]],
    ['<g transform="translate(200 0) scale(2)"><circle cx="10" cy="10" r="5"/></g>', [210, 10, 230, 30]],
    ['<text x="50" y="12" text-anchor="middle" font-size="12">OK</text><rect x="10" y="40" width="80" height="30"/>', [10, 3, 90, 70]],
    ['<rect x="25" y="35" width="50" height="55"/><path d="M42 20 Q38 14 42 8"><animateTransform attributeName="transform" type="translate" values="0 4;0 -4"/></path>', [25, 8, 75, 60]],
    ['<polygon points="0,90 20,90 10,120"/><line x1="0" y1="90" x2="60" y2="90"/>', [0, 90, 60, 120]],
  ] as const;
  for (const [shapes, [left, top, right, bottom]] of shown) {
    const [x, y, w, h] = spaceOf(shapes);
    assert.ok(x <= left && y <= top && x + w >= right && y + h >= bottom, `${shapes} in ${[x, y, w, h]}`);
    assert.ok(Math.abs(w * 0.6 - h) < 0.2 && w >= 100, "it keeps its shape and is never blown up");
  }
  const inside = [
    '<circle cx="50" cy="30" r="25"/>',
    '<path d="M18 12 H82 V24 H18 V36 H82 V48 H18"/>',
    '<path d="M10 50 A40 40 0 1 1 90 50"/>',
    '<path d="M28 12 V48 A22 7 0 0 0 72 48 V12"/>',
    '<path d="M10 30 Q50 -10 90 30 Q50 70 10 30 Z"/>',
    '<path d="M10 30 Q30 -10 50 30 T90 30"/>',
    '<path d="M75 30a25 25 0 11-50 0 25 25 0 0150 0z"/>',
    '<rect width="100%" height="100%"/><circle cx="50%" cy="50%" r="20"/>',
    '<rect x="-10" y="-10" width="120" height="80"/><circle cx="50" cy="30" r="12"/>',
    '<rect x="30" y="25" width="40" height="30"/><circle cx="-20" cy="12" r="6"><animate attributeName="cx" from="-20" to="120" dur="8s"/></circle>',
    '<rect width="100" height="60"/><ellipse cx="-15" cy="12" rx="12" ry="6"><animate attributeName="cx" from="-15" to="115" dur="8s"/></ellipse>',
    '<g font-size="9" text-anchor="middle"><text x="50" y="57">COMPRESSOR</text></g>',
    `<path d="M10 10 A33.${"3".repeat(80)}"/>`,
    '<rect width="45" height="20" transform="translate(20 50) rotate(-90)"/>',
    '<g style="transform:translate(50px,30px)"><circle r="20"/></g>',
    '<rect x="10" y="20" width="80" height="38"/><text x="50" y="12" text-anchor="middle" font-size="12">OK</text>',
    '<use href="#a"/>',
  ];
  for (const shapes of inside) assert.deepEqual(spaceOf(shapes), [0, 0, 100, 60], shapes);
});

test("an ordinary drawing stays as it is", () => {
  const { drawing, all } = draw('<svg viewBox="0 0 100 60"><rect x="1" y="2" width="30" height="20"/><text x="5" y="9">Hi</text></svg>');
  assert.deepEqual([...drawing.viewBox], [0, 0, 100, 60]);
  assert.equal(all("g").length, 0);
});
