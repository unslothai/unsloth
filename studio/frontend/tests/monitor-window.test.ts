// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type MonitorSample,
  appendSample,
  thinSamples,
} from "../src/features/monitor/live-history.ts";
import {
  monitorWindows,
  normalizeCustomMinutes,
  pageRefreshMs,
  retainWindowMs,
  selectedWindowMs,
  windowLabel,
} from "../src/features/monitor/window-store.ts";

function sample(t: number, decode: number | null = null): MonitorSample {
  return {
    t,
    cpu: 1,
    cpuTempC: null,
    ramUsedGb: 1,
    gpus: [],
    decode,
    prefill: null,
    diskRead: null,
    diskWrite: null,
    netRecv: null,
    netSent: null,
  };
}

test("custom minutes are whole, in range, and empty means off", () => {
  assert.equal(normalizeCustomMinutes("30"), 30);
  assert.equal(normalizeCustomMinutes(2.6), 3);
  assert.equal(normalizeCustomMinutes(999), 120);
  assert.equal(normalizeCustomMinutes(0), null);
  assert.equal(normalizeCustomMinutes("abc"), null);
  assert.equal(normalizeCustomMinutes(null), null);
});

test("the custom window joins the presets in order, without duplicates", () => {
  assert.deepEqual(monitorWindows(null), [60_000, 300_000, 900_000]);
  assert.deepEqual(monitorWindows(10), [60_000, 300_000, 600_000, 900_000]);
  assert.deepEqual(monitorWindows(5), [60_000, 300_000, 900_000]);
  assert.equal(retainWindowMs(null), 900_000);
  assert.equal(retainWindowMs(60), 3_600_000);
});

test("labels read as minutes, or hours when whole", () => {
  assert.deepEqual(
    [60_000, 2_700_000, 3_600_000, 5_400_000, 7_200_000].map(windowLabel),
    ["1m", "45m", "1h", "90m", "2h"],
  );
});

test("a removed custom window falls back to the default", () => {
  assert.equal(selectedWindowMs(1_800_000, 30), 1_800_000);
  assert.equal(selectedWindowMs(1_800_000, null), 300_000);
  assert.equal(selectedWindowMs(60_000, null), 60_000);
});

test("history keeps as much as the longest window needs", () => {
  let samples: MonitorSample[] = [];
  for (let t = 0; t <= 1_800_000; t += 60_000) {
    samples = appendSample(samples, sample(t), 1_800_000);
  }
  assert.equal(samples[0].t, 0);
  samples = appendSample(samples, sample(1_860_000));
  assert.equal(samples[0].t, 1_860_000 - 900_000);
});

test("thinning keeps the newest reading and the peak token rate", () => {
  const samples = Array.from({ length: 10 }, (_, i) =>
    sample(i * 1000, i === 3 ? 50 : 1),
  );
  const thinned = thinSamples(samples, 5);
  assert.equal(thinned.length, 5);
  assert.equal(thinned[thinned.length - 1].t, 9000);
  assert.equal(Math.max(...thinned.map((s) => s.decode ?? 0)), 50);
  assert.equal(thinSamples(samples, 20).length, 10);
});

test("the page refresh rate only takes the offered intervals", () => {
  assert.equal(pageRefreshMs(5000), 5000);
  assert.equal(pageRefreshMs(3000), 1000);
  assert.equal(pageRefreshMs(undefined), 1000);
});
