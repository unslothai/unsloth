// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";

import { gpuInterval, integral, translateGpuTrace } from "../src/features/monitor/sensor-energy.ts";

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

test("a missing or invalid trace uses both measured endpoints without a partial splice", () => {
  for (const trace of [undefined, [[0, 100], [501, 390], [1000, 40]], [[0, 100], [100, 300]]]) {
    const seg = gpuInterval([{t: 0, gpu: 20}, {t: 1000, gpu: 60, gpuTrace: trace as [number,number][]}], 0);
    assert.equal(seg.through, 1000);
    assert.equal(integral(seg.points, 0, 1000), 40/3600);
  }
});

test("a faster clock observation repairs a slow initial response without a false epoch", async () => {
  const { syncClock } = await import("../src/features/monitor/sensor-energy.ts");
  const late = syncClock(undefined, 1200, 1200, 1200);
  const fixed = syncClock(late, 3010, 10, 3005);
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
