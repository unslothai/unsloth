// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Both formatters drop to zero decimals at 1000, so the trailing-zero trim must not eat digits.

import assert from "node:assert/strict";
import test from "node:test";

import {
  formatAxisMetric,
  formatMetric,
  seriesTooltipRow,
} from "../src/features/studio/sections/charts/utils.ts";

test("a large metric keeps every digit", () => {
  for (const [value, expected] of [
    [1000, "1000"],
    [1500, "1500"],
    [2000, "2000"],
    [12_000, "12000"],
    [25_000, "25000"],
    [1_000_000, "1000000"],
    [-2000, "-2000"],
  ] as [number, string][]) {
    assert.equal(formatMetric(value), expected, `formatMetric(${value})`);
    assert.equal(
      formatAxisMetric(value),
      expected,
      `formatAxisMetric(${value})`,
    );
  }
});

test("a large metric with a fraction still rounds to whole digits", () => {
  assert.equal(formatMetric(3000.4), "3000");
  assert.equal(formatAxisMetric(3000.4), "3000");
});

test("padding after a decimal point is still trimmed", () => {
  assert.equal(formatMetric(999.5), "999.5");
  assert.equal(formatMetric(100), "100");
  assert.equal(formatMetric(1), "1");
  assert.equal(formatMetric(0.5), "0.5");
  assert.equal(formatMetric(0.01), "0.01");
  assert.equal(formatAxisMetric(100), "100");
  assert.equal(formatAxisMetric(2.5), "2.5");
});

test("negative zero reads as zero", () => {
  assert.equal(formatMetric(-0), "0");
  assert.equal(formatAxisMetric(-0), "0");
  // A tiny value keeps its sign in exponent form rather than rounding to "-0".
  assert.equal(formatAxisMetric(-0.000001), "-1e-6");
});

test("a non-finite metric is still reported as zero", () => {
  for (const value of [Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.equal(formatMetric(value), "0");
    assert.equal(formatAxisMetric(value), "0");
  }
});

test("no formatted metric is shorter than its integer part", () => {
  for (let value = 1; value <= 2_000_000; value *= 10) {
    for (const scale of [1, 2, 5, 25]) {
      const metric = value * scale;
      const digits = String(Math.trunc(metric)).length;
      for (const [name, formatted] of [
        ["formatMetric", formatMetric(metric)],
        ["formatAxisMetric", formatAxisMetric(metric)],
      ] as [string, string][]) {
        assert.ok(
          formatted.replace("-", "").split(".")[0].length >= digits,
          `${name}(${metric}) = ${formatted} lost digits`,
        );
      }
    }
  }
});

test("an RL chart tooltip row rounds the value and names the series", () => {
  const config = { s0: { label: "Total" }, smoothed: { label: "Smoothed" } };
  assert.deepEqual(seriesTooltipRow(0.6832547604624826, "smoothed", config), [
    formatMetric(0.6832547604624826),
    "Smoothed",
  ]);
  assert.notEqual(seriesTooltipRow(0.6832547604624826, "s0", config)[0], "0.6832547604624826");
  assert.deepEqual(seriesTooltipRow(2, "other", config), [formatMetric(2), "other"]);
});

test("the RL charts' tooltip goes through seriesTooltipRow", async () => {
  const { readFileSync } = await import("node:fs");
  const src = readFileSync(
    new URL("../src/features/studio/sections/charts/rl-charts.tsx", import.meta.url),
    "utf8",
  );
  assert.match(src, /formatter=\{\(value, name\) =>\s+seriesTooltipRow\(value, name, config\)/);
});
