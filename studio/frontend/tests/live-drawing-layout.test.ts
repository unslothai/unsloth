// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { DOMParser } from "@xmldom/xmldom";

Object.assign(globalThis, { DOMParser });
const { readDrawing } = await import("../src/features/chat/live/drawing-svg.ts");

type Place = { x: number; y: number; w: number; h: number };

function draw(source: string) {
  const drawing = readDrawing(source);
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

test("abbreviations on a line chart retain their magnitude on the axis", () => {
  const axis = (a: string, b: string, unit = "users") =>
    draw(`<svg class="chart line" unit="${unit}"><bar text="A" value="${a}"/><bar text="B" value="${b}"/></svg>`)
      .words.map(({ text }) => text);
  for (const [suffix, factor] of Object.entries({ k: 1e3, K: 1e3, M: 1e6, B: 1e9, T: 1e12 })) {
    assert.deepEqual(axis("1" + suffix, "2" + suffix), axis(String(factor), String(2 * factor)));
  }
  for (const [unit, symbol] of [["K", "K"], ["Kelvin", "K"], ["Bytes", "B"], ["tesla", "T"], ["molar", "M"]]) {
    assert.deepEqual(axis("300 " + symbol, "320 " + symbol, unit), axis("300", "320", unit), unit);
  }
});

test("XHTML labels are not SVG layout directives", () => {
  const { all } = draw(`<svg viewBox="0 0 300 200"><foreignObject width="300" height="200">
    <div xmlns="http://www.w3.org/1999/xhtml"><label>Quantity</label><span>42</span></div>
  </foreignObject></svg>`);
  assert.equal(all("label")[0]?.textContent, "Quantity");
});

test("a reference line and the bars share one scale even with mixed suffixes", () => {
  const chart = (a: string, b: string, mean: string) => {
    const { rects, all } = draw(`<svg class="chart" unit="users">
      <bar text="A" value="${a}"/><bar text="B" value="${b}"/><level text="Average" value="${mean}"/></svg>`);
    const line = all("path").find((path) => path.getAttribute("stroke-dasharray") === "6 5");
    assert.ok(line);
    return [rects.map(({ h }) => h), Number(line.getAttribute("d")?.split(" ")[1].split("H")[0])];
  };
  const expected = chart("1000", "2000", "1500");
  assert.deepEqual(chart("1k", "2k", "1500"), expected);
  assert.deepEqual(chart("1000", "2000", "1.5k"), expected);
  assert.deepEqual(chart("1k", "2k", "1.5k"), expected);
});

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

test("arrows prefer an exact id over a label or an id with different casing", () => {
  const tip = (first: string, last: string) => draw(`<svg class="sequence">
    <box id="client" text="Client"/><box id="${first}" text="Cache"/><box id="${last}" text="Redis"/>
    <arrow from="client" to="${last}" text="Request"/></svg>`).all("polygon")[0].getAttribute("points");
  const redis = tip("local", "redis");
  assert.ok(redis);
  assert.equal(tip("local", "cache"), redis);
  assert.equal(tip("CACHE", "cache"), redis);
});

test("a self-call follows both corners of the return arrow", () => {
  const { all } = draw(`<svg class="sequence"><box id="shop"/><box id="bank"/>
    <arrow class="flow" from="bank" to="bank" text="Check"/></svg>`);
  const stops = (axis: string) => {
    const move = all("animate").find((el) => el.getAttribute("attributeName") === axis)!;
    const values = move.getAttribute("values")!.split(";").map(Number);
    assert.equal(move.getAttribute("keyTimes")!.split(";").length, values.length);
    return values.slice(1, -1);
  };
  const [start, out, turn, end] = stops("cx");
  const [top, across, down, back] = stops("cy");
  assert.ok(out < end && end < start && turn === out);
  assert.ok(top === across && top < down && down === back);
});

test("a highlight never changes the series colors in a grouped chart", () => {
  const { all } = draw(`<svg class="chart" names="London, Cairo">
    <bar text="Jan" value="55 2" fill="var(--flow)"/><bar text="Feb" value="20 5"/></svg>`);
  const fills = (tag: string) => all(tag).map((el) => el.getAttribute("fill"));
  const legend = fills("circle");
  assert.deepEqual(fills("rect"), [...legend, ...legend]);
});

test("a pie keeps zero results in the labels, not the slices", () => {
  for (const passed of [100, 0]) {
    const pie = draw(`<svg class="chart pie" unit="%"><bar text="Passed" value="${passed}"/><bar text="Failed" value="0"/></svg>`);
    assert.deepEqual(pie.words.map(({ text }) => text).sort(), ["Failed 0%", `Passed ${passed}%`]);
    assert.doesNotMatch(pie.drawing.svg.toString(), /NaN|Infinity/);
  }
});

test("a thousands separator does not split one bar into two series", () => {
  const chart = (amount: string) => draw('<svg class="chart"><bar text="A" value="' + amount + '"/><bar text="B" value="500"/></svg>');
  for (const amount of ["1\u202f000", "1\u00a0000", "1 000"]) {
    assert.deepEqual(chart(amount).rects, chart("1000").rects);
  }
});

test("every name of a chart's series is inside it", () => {
  const names = ["Revenue in Europe 2025", "Revenue in Asia 2025", "Costs in Europe 2025", "Costs in Asia 2025"];
  const chart = draw(`<svg class="chart" names="${names.join(", ")}"><bar text="Q1" value="4 3 2 1"/><bar text="Q2" value="5 4 3 2"/></svg>`);
  assertClear(chart);
  const dots = chart.all("circle").map((dot) => Number(dot.getAttribute("cy")));
  for (const [i, name] of names.entries()) {
    const word = chart.words.find(({ text }) => text === name);
    assert.ok(word && dots[i] > word.y && dots[i] < word.y + word.h, `"${name}" is beside its dot`);
  }
});
