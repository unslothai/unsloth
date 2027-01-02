// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";

import { freshPackage, gpuInterval, integral, translateGpuTrace } from "../src/features/monitor/sensor-energy.ts";

test("package freshness is shared by Live Monitor and the power meter", () => {
  for (const age of [undefined, null, 0, 8000]) assert.equal(freshPackage(age), true);
  for (const age of [-1, 8001, Infinity, NaN]) assert.equal(freshPackage(age), false);
});

test("translate a server clock exactly once and reject invalid GPU readings", () => {
  assert.deepEqual(translateGpuTrace([[200, 300], [400, 0]], -100), [[100, 300], [300, 0]]);
  for (const bad of [undefined, [], [[1]], [[0, -1]], [["1", 10]], [[0, Infinity]], Array(513).fill([0, 10])]) {
    assert.equal(translateGpuTrace(bad, 0), undefined);
  }
  assert.equal(translateGpuTrace([[100, 1]], NaN), undefined);
});

test("one GPU curve splits exactly at request and window boundaries", () => {
  const seg = gpuInterval([{t: 0, gpu: 40}, {t: 1000, gpu: 40,
    gpuTrace: [[0,40], [250,340], [750,340], [1000,40]]}], 0);
  assert.equal(seg.through, 1000);
  assert.ok(Math.abs(integral(seg.points, 0, 1000)! * 3600 - 265) < 1e-10);
  assert.ok(Math.abs(integral(seg.points, 125, 875)! * 3600 - 236.25) < 1e-10);
  assert.equal(integral(seg.points, -1, 1000), null);
});

test("the poll at the start of a window closes a driver gap across its left edge", () => {
  const seg = gpuInterval([
    { t: 1000, gpu: 100 },
    { t: 2000, gpu: 100, gpuTrace: [[800, 400], [1400, 100], [1800, 100], [2000, 100]] },
  ], 1000);
  const scan = { index: 1, estimated: false };
  assert.ok(Math.abs(integral(seg.points, 1000, 2000, scan)! * 3600 - 100) < 1e-8);
  assert.equal(scan.estimated, false);
});

test("adjacent NVML rings retain a short burst even when the CPU boundary lags", () => {
  const pulse = (first: number): [number, number][] =>
    Array.from({length: Math.floor((11200 - first) / 100) + 1}, (_, i) => {
      const t = first + i * 100;
      return [t, t >= 4000 && t <= 6000 ? 340 : 40];
    });
  for (const from of [2000, 3000]) {
    const prefix = from === 2000 ? [{ at: 2000, watts: 40 }, { at: 3000, watts: 40 }] : undefined;
    for (const first of [3200, 3500, 3600]) {
      const seg = gpuInterval([
        {t: 3000, gpu: 40}, {t: 11200, gpu: 40, gpuTrace: pulse(first)},
      ], from, prefix);
      const scan = { index: 1, estimated: false };
      const transition = integral(seg.points, 3000, first, scan)! * 3600;
      assert.ok(Math.abs(transition - (first - 3000) * 40 / 1000) < 1e-8);
      assert.equal(scan.estimated, first > 3500);
      const measured = integral(seg.points, 4000, 6000, scan)! * 3600;
      assert.equal(scan.estimated, false);
      assert.ok(Math.abs(measured - 680) < 1e-8, String(measured));
      const total = (11200 - from) * 40 / 1000 + 630;
      assert.ok(Math.abs(integral(seg.points, from, 11200)! * 3600 - total) < 1e-8);
    }
  }
});

test("retain the measured prefix and mark just the stale NVML suffix", () => {
  const seg = gpuInterval([{t: 0, gpu: 20}, {t: 1000, gpu: 60, gpuTrace: [[0, 100], [100, 300]]}], 0);
  assert.equal(seg.through, 1000);
  const scan = { index: 1, estimated: false };
  assert.ok(Math.abs(integral(seg.points, 0, 100, scan)! * 3600 - 20) < 1e-8);
  assert.equal(scan.estimated, false);
  assert.ok(Math.abs(integral(seg.points, 100, 1000, scan)! * 3600 - 162) < 1e-8);
  assert.equal(scan.estimated, true);
});

test("a missing or invalid trace uses both measured endpoints without a partial splice", () => {
  for (const trace of [undefined, [[0, 100], [501, 390], [490, 40]],
    [[0, 100], [1000, 300], [950, 60]], [[0, 100], [1000, 300], [1501, 200]], [[-200, 100], [0, 300]]]) {
    const seg = gpuInterval([{t: 0, gpu: 20}, {t: 1000, gpu: 60, gpuTrace: trace as [number,number][]}], 0);
    assert.equal(seg.through, 1000);
    assert.equal(integral(seg.points, 0, 1000), 40/3600);
  }
});

test("a faster clock observation repairs a slow initial response without a false epoch", async () => {
  const { sensorOffset, syncClock } = await import("../src/features/monitor/sensor-energy.ts");
  const late = syncClock(undefined, 1200, 1200, 1200);
  const fixed = syncClock(late, 3010, 10, 3005);
  assert.equal(sensorOffset(late), undefined);
  assert.equal(sensorOffset(fixed), 0);
  assert.equal(sensorOffset({ offset: Number.NaN, latency: 1 }), undefined);
  assert.equal(fixed.offset, 0);
  assert.equal(fixed.jump, false);
  assert.equal(syncClock(fixed, 6000, 1200, 6000).offset, 0);
  assert.equal(syncClock(fixed, 9000, 10, 4000).jump, true);
});

test("a delayed /system response cannot shift CPU publications by 1200 ms", async () => {
  const {sensorClock} = await import("../src/features/monitor/sensor-energy.ts");
  assert.equal(sensorClock(11200,9000,1000,undefined,{offset:0,latency:8}).time,9000);
  assert.equal(sensorClock(11200,9000,1000).time,10200);
});
