// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";

const charts = new URL(
  "../src/features/studio/sections/charts/",
  import.meta.url,
);
const read = (name: string) => readFileSync(new URL(name, charts), "utf8");
const cards = readdirSync(charts).filter((name) =>
  name.endsWith("-chart-card.tsx"),
);

test("a training step redraws only the chart cards whose data changed", () => {
  assert.ok(cards.length >= 5);
  for (const card of cards) {
    assert.match(read(card), /export const \w+ChartCard = memo\(/, card);
  }
  // An array or object written in the props is new on every step.
  const content = read("../charts-content.tsx");
  assert.doesNotMatch(content, /=\{(\[|\{)/);
});

test("the axes, tooltip and legend of a chart are not new on every step", () => {
  for (const card of cards) {
    const source = read(card);
    assert.doesNotMatch(source, /tickFormatter=\{\(/, card);
    assert.doesNotMatch(source, /<Chart(Tooltip|Legend)\b/, card);
  }
});
