// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  colorsInLayer,
  draggedRect,
  emptyHistory,
  paintColors,
  type PaintHistory,
  type PaintOp,
  paintState,
  pushOp,
  redoOp,
  undoOp,
  visibleOps,
} from "../src/features/images/lib/paint-ops.ts";

const stroke = (color = "red", erase = false): PaintOp => ({
  kind: "stroke",
  erase,
  color,
  radius: 5,
  points: [{ x: 1, y: 1 }],
});
const mask = (replace: boolean, empty = false): PaintOp => ({ kind: "bitmap", bitmap: null, replace, empty });
const paint = (...ops: PaintOp[]): PaintHistory => ops.reduce((h, op) => pushOp(h, op), emptyHistory());

test("undo and redo walk the list, and a new stroke drops what was undone", () => {
  let h = paint(stroke("red"), stroke("blue"));
  h = undoOp(h);
  assert.deepEqual(paintColors(h.done), ["red"]);
  assert.equal(redoOp(h).done.length, 2);
  h = pushOp(h, stroke("green"));
  assert.equal(h.undone.length, 0);
  assert.deepEqual(redoOp(h), h);
  assert.deepEqual(undoOp(emptyHistory()), emptyHistory());
  h = pushOp(h, { kind: "clear" });
  assert.equal(paintState(h.done), "blank");
  assert.equal(paintState(undoOp(h).done), "painted");
});

test("a replaced mask hides what came before it, an added one does not", () => {
  assert.equal(visibleOps(paint(stroke(), mask(true)).done).length, 1);
  assert.equal(visibleOps(paint(stroke(), mask(false)).done).length, 2);
  assert.equal(paintState(paint(stroke(), mask(true, true)).done), "blank");
});

test("only paint under the last eraser stroke needs its pixels checked", () => {
  assert.equal(paintState(paint(stroke("red", true)).done), "blank");
  assert.equal(paintState(paint(stroke(), stroke("red", true)).done), "check");
  assert.equal(paintState(paint(stroke(), stroke("red", true), stroke()).done), "painted");
});

test("a dragged rectangle stays inside the picture and a click makes none", () => {
  assert.deepEqual(draggedRect({ x: 90, y: 80 }, { x: -20, y: 300 }, 100, 200), { x: 0, y: 80, width: 90, height: 120 });
  assert.equal(draggedRect({ x: 5, y: 5 }, { x: 5, y: 60 }, 100, 100), null);
});

test("restored marks name the colors they were drawn in, ignoring soft edges, and count as paint", () => {
  const layer = new Uint8ClampedArray([0, 0, 0, 0, 0x1f, 0x6b, 0xff, 255, 0xff, 0x20, 0x20, 90, 1, 2, 3, 255]);
  const colors = colorsInLayer(layer, ["#ff2020", "#1f6bff"]);
  assert.deepEqual(colors, ["#1f6bff"]);
  const { done } = paint({ kind: "bitmap", bitmap: null, replace: true, empty: false, colors }, stroke("#ff2020"));
  assert.equal(paintState(done), "painted");
  assert.deepEqual(paintColors(done), ["#1f6bff", "#ff2020"]);
});
