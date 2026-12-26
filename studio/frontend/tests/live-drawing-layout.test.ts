// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Where Studio puts boxes, arrows and names. Without a browser, each letter counts as equally wide. */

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
  // The corners of each way. Its bends are round, but never leave the corner's own square.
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
  // The dots, the arrowheads, and nothing left that a browser doesn't know.
  assert.equal(all("path").filter((path) => path.getAttribute("class") === "flow").length, 4);
  assert.equal(all("polygon").length, 4);
  for (const name of ["box", "arrow"]) assert.equal(all(name).length, 0);
});

test("no arrow runs through a box", () => {
  const boxes = [1, 2, 3].flatMap((row) => [1, 2, 3].map((col) => `<box id="${col}${row}" col="${col}" row="${row}" text="${col} ${row}"/>`));
  const names = [1, 2, 3].flatMap((row) => [1, 2, 3].map((col) => `${col}${row}`));
  for (const from of names) {
    for (const to of names.filter((name) => name !== from)) {
      const { rects, lines } = draw(`<svg cols="3">${boxes.join("")}<arrow from="${from}" to="${to}"/></svg>`);
      assert.ok(lines.length > 0, `${from} to ${to}`);
      const inner = rects.map(({ x, y, w, h }) => ({ x: x + 3, y: y + 3, w: w - 6, h: h - 6 }));
      for (const line of lines) assert.ok(!inner.some((rect) => overlap(rect, between(line))), `${from} to ${to}`);
    }
  }
});

test("boxes hold boxes, share no place and may miss some of what they need", () => {
  const { rects } = draw('<svg cols="2"><box id="n" text="Node"><box text="web"/><box text="api"/></box><box text="Second"/><box col="1" row="1" text="Third"/></svg>');
  const [node, web, api, ...others] = rects;
  for (const inner of [web, api]) assert.ok(inner.x > node.x && inner.y > node.y && inner.y + inner.h < node.y + node.h);
  for (const other of others) assert.ok(!overlap(node, other));
  // An arrow to a box that isn't there, or not yet, and one that names a box by its text.
  const { all } = draw('<svg cols="2"><box id="a" text="Start"/><box id="b" text="End"/><arrow from="a" to="z"/><arrow from="start" to="END"/></svg>', true);
  assert.equal(all("polygon").length, 1);
});

test("a box can hold a small picture and have another shape", () => {
  const wheel = '<circle cx="50" cy="30" r="25"/><animateTransform attributeName="transform" type="rotate" dur="3s"/>';
  const seen = draw(`<svg cols="3"><box id="a" text="Start" shape="circle"/><box id="q" text="Password right?" shape="diamond"/>
    <box id="w" text="Wheel" note="turns">${wheel}</box><box id="d" text="Users" shape="cylinder"/>
    <box id="p" text="Ada" shape="none"><svg width="24" height="24"><circle cx="12" cy="12" r="9"/></svg></box><box id="t"><text>Plain</text></box>
    <arrow from="a" to="q"/><arrow from="q" to="w" text="yes"/><arrow from="q" to="p" text="no"/><arrow from="d" to="p"/></svg>`);
  assertClear(seen);
  const pictures = seen.all("svg").filter((svg) => svg.getAttribute("viewBox") === "0 0 100 60");
  assert.deepEqual(pictures.map((svg) => svg.getElementsByTagName("circle").length), [1, 1]);
  assert.equal(pictures[0].getElementsByTagName("animateTransform").length, 1);
  assert.equal(pictures[1].getElementsByTagName("svg")[0].getAttribute("viewBox"), "0 0 24 24");
  // The name of each picture is below it, in the same box.
  const [top, high] = ["y", "height"].map((name) => Number(pictures[0].getAttribute(name)));
  const name = seen.words.find(({ text }) => text === "Wheel");
  assert.ok(name && name.y >= top + high && name.y + name.h < seen.rects[0].y + seen.rects[0].h);
  assert.equal(seen.rects.length, 2, "a frame for the wheel and for the plain one");
  assert.ok(seen.words.some(({ text }) => text === "Plain"));
  // An arrow starts at the outline of a shape, not at the corner of its place.
  const circle = seen.all("circle").find((one) => one.getAttribute("r") !== "25" && one.getAttribute("r") !== "9") as Element;
  const right = Number(circle.getAttribute("cx")) + Number(circle.getAttribute("r"));
  assert.ok(seen.lines.some(([[x]]) => Math.abs(x - right) < 1));
});

test("a sequence goes down in the order of its arrows", () => {
  const seen = draw(`<svg class="sequence"><box id="u" text="User"/><box id="a" text="App"/><box id="g" text="Google"/>
    <arrow class="flow" from="u" to="a" text="1. clicks Sign in"/><arrow class="flow" from="a" to="g" text="2. sends the user on"/>
    <arrow class="flow" from="g" to="u" text="3. shows the page for the login"/><arrow class="flow" from="a" to="a" text="4. checks the token"/></svg>`);
  assertClear(seen);
  const steps = seen.words.filter(({ text }) => /^\d/.test(text)).map(({ y }) => y);
  assert.deepEqual(steps, [...steps].sort((a, b) => a - b));
  assert.equal(seen.all("circle").length, 4, "a dot for each step");
});

test("a chart has room for its numbers, its names and its levels", () => {
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const bars = months.map((month, i) => `<bar text="${month}" value="${44 + ((i * 7) % 20)}"/>`).join("");
  const seen = draw(`<svg class="chart" unit="mm"><title>Rain</title>${bars}<level text="Average 54 mm" value="54"/></svg>`);
  const level = seen.words.filter(({ text }) => text.startsWith("Average"));
  assert.ok(level.length === 1 && seen.rects.every((rect) => !overlap(rect, level[0])), "the level's name is beside the bars");
  assert.equal(seen.rects.length, 12);
  const two = draw('<svg class="chart" names="Oslo, Cairo"><bar text="Winter" value="-4 15"/><bar text="Summer" value="17 29"/></svg>');
  const [cold, warm] = two.rects;
  assert.ok(cold.y > warm.y && Math.abs(cold.y - (warm.y + warm.h)) < 0.2, "one below zero hangs down");
  assert.equal(draw(`<svg class="chart line">${bars}</svg>`).all("polyline").length, 1);
});

test("a pie has a name and a value beside each part", () => {
  const seen = draw('<svg class="chart pie" unit="%"><bar text="Coal" value="60"/><bar text="Gas" value="30%"/><bar text="None" value="0"/><bar text="Wind" value="10"/></svg>');
  assert.deepEqual(seen.words.map(({ text }) => text).sort(), ["Coal 60%", "Gas 30%", "Wind 10%"]);
  assert.equal(seen.all("path").filter((path) => path.getAttribute("stroke") === "none").length, 3);
  for (const word of seen.words) assert.ok(word.x + word.w <= 0 || word.x >= 240, `"${word.text}" is beside the pie`);
  assert.equal(draw('<svg class="chart pie"><bar text="All" value="1,200"/></svg>').words[0].text, "All 1,200");
});

test("a timeline and the names of parts stand clear of each other", () => {
  assertClear(draw('<svg class="timeline"><event date="1 Sep 1939" text="Germany invades Poland" note="The war begins"/><event date="1945" text="It ends"/></svg>'));
  const spots = [[90, 80, "Nucleus"], [95, 84, "Nucleolus"], [92, 88, "Chromatin"], [300, 90, "Wall"], [310, 92, "Membrane"]] as const;
  const labels = spots.map(([x, y, text]) => `<label x="${x}" y="${y}" text="${text}"/>`).join("");
  const { drawing, words, all } = draw(`<svg viewBox="0 0 400 200"><circle cx="90" cy="80" r="30"/>${labels}</svg>`);
  for (const word of words) assert.ok(word.x + word.w <= 0 || word.x >= 400, `"${word.text}" is beside the picture`);
  for (const [i, word] of words.entries()) assert.ok(!words.slice(i + 1).some((other) => overlap(word, other)));
  assert.equal(drawing.viewBox[0] + drawing.viewBox[2] / 2, 200, "the picture stays in the middle");
  assert.equal(all("circle").length, 1 + spots.length);
});

test("an ordinary drawing stays as it is", () => {
  const { drawing, all } = draw('<svg viewBox="0 0 100 60"><rect x="1" y="2" width="30" height="20"/><text x="5" y="9">Hi</text></svg>');
  assert.deepEqual([...drawing.viewBox], [0, 0, 100, 60]);
  assert.equal(all("g").length, 0);
});
