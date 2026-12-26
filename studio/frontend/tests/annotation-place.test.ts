// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { drawnShare } from "../src/features/browser/annotate-picture.ts";
import { cellsName, describe, findLines, lineAt, locationNow, percentBox } from "../src/features/browser/annotate-place.ts";

test("lines are found by height, and again after the file changes", () => {
  const range = (first: number) => ({ getBoundingClientRect: () => ({ top: 100 + first * 20, bottom: 120 + first * 20, height: 20 }) }) as unknown as Range;
  assert.deepEqual([145, 60].map((y) => lineAt({ count: 10, range }, y)), [2, null]);
  const find = (rows: string[]) => findLines({ count: rows.length, text: (line) => rows[line] ?? "" }, 1, 2, "b\nc");
  assert.deepEqual([find(["new", "new", "a", "b", "c"]), find(["a", "changed", "c"])], [3, null]);
  const view = { count: 9, text: () => "", range, place: (first: number, last: number) => ({ lines: [first + 1, last + 1] as [number, number] }) };
  assert.deepEqual(locationNow({ kind: "lines", view, first: 25, last: 26 }, { lines: [16, 17] }), { lines: [26, 27] });
});

test("cells and areas are named by where they are, and a chart is told from bare paper", () => {
  assert.deepEqual([cellsName([7, 9], ["B", "C"]), cellsName(null, ["B", "B"])], ["B7:C9", "B:B"]);
  const rect = (left: number, top: number, width: number, height: number) => ({ left, top, width, height, right: left + width, bottom: top + height }) as DOMRect;
  assert.deepEqual(percentBox(rect(150, 100, 100, 50), rect(100, 50, 400, 200)), { left: 12.5, top: 25, width: 25, height: 25 });
  const [paper, bar, text] = [[255, 255, 255, 255], [40, 120, 200, 255], [0, 0, 0, 0]];
  assert.deepEqual([drawnShare([paper!, paper!, paper!, bar!].flat()), drawnShare([paper!, text!].flat())], [0.25, 0]);
});

test("a mark on a slide sends its number in the deck, and keeps its place among the slides shown", () => {
  class Shown {
    dataset: Record<string, string>;
    textContent = "The plan costs 25 euros";
    constructor(dataset: Record<string, string>) {
      this.dataset = dataset;
    }
    closest = () => this;
    contains = () => true;
    querySelector = () => null;
    querySelectorAll = () => [];
  }
  const { Element: before, HTMLIFrameElement: frameBefore } = globalThis;
  Object.assign(globalThis, { Element: Shown, HTMLIFrameElement: class {} });
  try {
    const mark = (kind: "slides" | "pdf", dataset: Record<string, string>) => {
      const item = new Shown(dataset) as unknown as HTMLElement;
      const scene = { root: item, kind, view: "", lines: null, indexes: new Map() };
      const { anchor, location } = describe(scene, { kind: "area", surface: item, box: percentBox(whole, whole) });
      return [location?.slide, location?.page, anchor.kind === "area" && anchor.on.item];
    };
    const whole = { left: 0, top: 0, width: 100, height: 100, right: 100, bottom: 100 } as DOMRect;
    assert.deepEqual(mark("slides", { index: "1", slide: "3" }), [3, undefined, "1"]);
    assert.deepEqual(mark("pdf", { index: "1" }), [undefined, 2, "1"]);
  } finally {
    Object.assign(globalThis, { Element: before, HTMLIFrameElement: frameBefore });
  }
});
