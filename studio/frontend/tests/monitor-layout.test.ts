// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  arrangeWidgets,
  clampSpan,
  mergeOrder,
  moveWidget,
} from "../src/features/monitor/layout.ts";

const DEFAULTS = ["model", "cpu", "memory", "gpu", "io", "context", "requests"];

test("no saved order keeps the default layout", () => {
  assert.deepEqual(arrangeWidgets(DEFAULTS, []), DEFAULTS);
});

test("saved order wins and stale ids are dropped", () => {
  assert.deepEqual(
    arrangeWidgets(DEFAULTS, [
      "requests",
      "gone",
      "model",
      "cpu",
      "memory",
      "gpu",
      "io",
      "context",
    ]),
    ["requests", "model", "cpu", "memory", "gpu", "io", "context"],
  );
});

test("a card the saved order lacks lands after its default predecessor", () => {
  const defaults = ["model", "cpu", "cpu-temp", "context"];
  assert.deepEqual(arrangeWidgets(defaults, ["context", "cpu", "model"]), [
    "context",
    "cpu",
    "cpu-temp",
    "model",
  ]);
  assert.deepEqual(arrangeWidgets(["new", ...defaults], ["cpu", "model"]), [
    "new",
    "cpu",
    "cpu-temp",
    "context",
    "model",
  ]);
});

test("moveWidget takes the target's slot in either direction", () => {
  assert.deepEqual(moveWidget(["a", "b", "c", "d"], "a", "c"), [
    "b",
    "c",
    "a",
    "d",
  ]);
  assert.deepEqual(moveWidget(["a", "b", "c", "d"], "d", "b"), [
    "a",
    "d",
    "b",
    "c",
  ]);
  assert.deepEqual(moveWidget(["a", "b"], "a", "missing"), ["a", "b"]);
});

test("mergeOrder keeps cards that are not shown in this view", () => {
  assert.deepEqual(mergeOrder(["model", "system", "cpu"], ["cpu", "model"]), [
    "cpu",
    "model",
    "system",
  ]);
});

test("reordering Overview leaves Detailed-only cards where they were", () => {
  const detailed = [
    "model",
    "cpu",
    "memory",
    "gpu",
    "io",
    "cpu-temp",
    "session",
    "context",
    "requests",
    "system",
  ];
  const overview = arrangeWidgets(DEFAULTS, detailed);
  const saved = mergeOrder(detailed, moveWidget(overview, "context", "cpu"));
  assert.deepEqual(arrangeWidgets(detailed, saved), [
    "model",
    "context",
    "cpu",
    "memory",
    "gpu",
    "io",
    "cpu-temp",
    "session",
    "requests",
    "system",
  ]);
});

test("clampSpan stays within the grid", () => {
  assert.equal(clampSpan(0), 1);
  assert.equal(clampSpan(2.4), 2);
  assert.equal(clampSpan(9), 4);
});
