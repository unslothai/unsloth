// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { MonitorSample } from "../src/features/monitor/live-history.ts";
import {
  type RecordedSample,
  endNow,
  fillGaps,
  onBrowserClock,
  recordedSamples,
} from "../src/features/monitor/recorded-history.ts";
import { axisTimes, chartSpanMs } from "../src/features/monitor/time-axis.ts";

const DAY = 86_400_000;
const none = { load: null, vram: null, temp: null, power: null };

function recorded(t: number): RecordedSample {
  return {
    ...{ t, cpu: 50, cpu_temp: null, ram: 1, decode: 0 },
    ...{ disk_read: 0, disk_write: 0, net_recv: 0, net_sent: 0 },
    peak: { cpu: 50, ram: 1 },
    gpus: [{ key: "g", ...none, peak: none }],
  };
}

function live(t: number): MonitorSample {
  return {
    ...{ t, cpu: 10, cpuTempC: null, ramUsedGb: 1, gpus: [], decode: 0 },
    ...{ prefill: null, diskRead: 0, diskWrite: 0, netRecv: 0, netSent: 0 },
  };
}

test("a long range keeps its full width however little was recorded", () => {
  const end = 100 * DAY;
  const short = [end - 3 * 3_600_000, end];
  assert.equal(chartSpanMs(short, 30 * DAY), 30 * DAY);
  assert.equal(chartSpanMs(short, DAY), DAY);
  assert.equal(chartSpanMs([end - 60_000, end], 900_000), 60_000);
  assert.equal(chartSpanMs([end], 900_000), 15_000);
});

test("only long ranges get dates, from the first moment to now", () => {
  assert.deepEqual(axisTimes(10 * DAY, 4 * DAY), [6 * DAY, 8 * DAY, 10 * DAY]);
  assert.deepEqual(axisTimes(10 * DAY, 3_600_000), []);
});

test("one empty bucket breaks an averaged line; one slipped reading does not break a detailed one", () => {
  const gaps = (bucket_s: number, times: number[]) =>
    recordedSamples({ bucket_s, samples: times.map(recorded) }, new Map()).map(
      (sample) => sample.gap ?? false,
    );
  assert.deepEqual(gaps(6480, [0, 6480, 19_440]), [false, false, true]);
  assert.deepEqual(gaps(10, [0, 10, 30]), [false, false, false]);
});

test("a long chart breaks before now once recording has stopped", () => {
  const old = [live(0)];
  assert.equal(endNow(old, live(170_000), 60_000).at(-1)?.gap, false);
  assert.equal(endNow(old, live(190_000), 60_000).at(-1)?.gap, true);
});

for (const skew of [0, 120, -120, -300]) {
  test(`recorded readings line up with a browser ${skew} s off`, () => {
    const server = 1_800_000_000;
    const browser = (server + skew) * 1000;
    const history = onBrowserClock(
      {
        now: server,
        bucket_s: 10,
        samples: Array.from({ length: 30 }, (_, i) =>
          recorded(server - 290 + 10 * i),
        ),
      },
      browser,
    );
    const seen = Array.from({ length: 60 }, (_, i) =>
      live(browser - (59 - i) * 1000),
    );
    const merged = fillGaps(seen, recordedSamples(history, new Map()));
    assert.equal(merged.at(-1)?.cpu, 10);
    assert.equal(merged.filter((sample) => sample.t > browser).length, 0);
    assert.equal(merged.filter((sample) => sample.gap).length, 0);
  });
}

test("a range fetched while paused excludes a mean spanning the held live reading", () => {
  const history = { now: 180, bucket_s: 60, samples: [0, 60, 120].map(recorded) };
  // The browser is two minutes ahead. A bucket ending exactly at pause is safe.
  const times = (pausedAt?: number) =>
    onBrowserClock(history, 300_000, pausedAt).samples.map((sample) => sample.t);
  assert.deepEqual(times(240_000), [120, 180]);
  assert.deepEqual(times(239_999), [120]);
  assert.deepEqual(times(), [120, 180, 240]);
});

test("an older server's history is used as it is", () => {
  const history = { bucket_s: 10, samples: [recorded(5)] };
  assert.equal(onBrowserClock(history, 9e12), history);
});
