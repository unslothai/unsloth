// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type UsageReport,
  breakdownRows,
  cacheShare,
  chartPoints,
  shareLabel,
  trendPercent,
  usageRange,
} from "../src/features/api-monitor/usage/usage-report.ts";
import { readSrc } from "./helpers/kit.ts";

const tokens = {
  requests: 2,
  inputTokens: 100,
  cachedTokens: 60 as number | null,
  cacheKnownInputTokens: 100,
  outputTokens: 20,
  totalTokens: 120,
};
const none = {
  requests: 0,
  inputTokens: 0,
  cachedTokens: null,
  cacheKnownInputTokens: 0,
  outputTokens: 0,
  totalTokens: 0,
};

test("a stored range this build does not know falls back to 30 days", () => {
  assert.equal(usageRange("7d"), "7d");
  assert.equal(usageRange("1y"), "30d");
  assert.equal(usageRange(null), "30d");
});

test("bars split input into cached and new, and stack up to the total", () => {
  const [point] = chartPoints([{ start: 1, ...tokens }]);
  assert.deepEqual([point.cached, point.fresh, point.output], [60, 40, 20]);
  assert.equal(point.cached + point.fresh + point.output, point.total);
  assert.equal(
    chartPoints([{ start: 1, ...tokens, cachedTokens: null }])[0].fresh,
    100,
  );
});

test("an unknown cache share is not shown as zero", () => {
  assert.equal(cacheShare(tokens), 0.6);
  assert.equal(cacheShare({ ...tokens, cachedTokens: 0 }), 0);
  assert.equal(cacheShare({ ...tokens, cachedTokens: null }), null);
  assert.equal(cacheShare(none), null);
  assert.equal(cacheShare({ ...tokens, inputTokens: 1000 }), 0.6);
});

test("there is no trend without an earlier period", () => {
  assert.equal(trendPercent(150, 100), 50);
  assert.equal(trendPercent(0, 100), -100);
  assert.equal(trendPercent(150, 0), null);
});

test("the time breakdown lists busy periods, newest first", () => {
  const report = {
    models: [{ id: "m", label: "m", detail: null, ...tokens }],
    series: [
      { start: 1, ...tokens },
      { start: 2, ...none },
      { start: 3, ...tokens },
    ],
  } as unknown as UsageReport;
  assert.deepEqual(
    breakdownRows(report, "time", (start) => `day ${start}`).map(
      (row) => row.label,
    ),
    ["day 3", "day 1"],
  );
  assert.equal(breakdownRows(report, "models", String), report.models);
});

test("a sliver of the total does not read as nothing", () => {
  assert.deepEqual([0, 0.001, 0.004, 0.005, 0.5, 1].map(shareLabel), [
    "0%",
    "<1%",
    "<1%",
    "1%",
    "50%",
    "100%",
  ]);
});

test("the tour, which ends at the request log, brings the log back", () => {
  const src = readSrc("features/api-monitor/api-monitor-page.tsx");
  assert.match(src, /if \(touring\) \{\s*setView\("live"\);/);
});

test("a failed load does not leave another range's numbers up", () => {
  assert.match(
    readSrc("features/api-monitor/usage/usage-api.ts"),
    /setReport\(\(last\) => \(last\?\.range === range \? last : null\)\);/,
  );
});
