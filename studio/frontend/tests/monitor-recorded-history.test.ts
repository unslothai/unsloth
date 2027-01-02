// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { MonitorGpu } from "../src/components/monitor-cards.ts";
import { monitorGpus } from "../src/components/monitor-cards.ts";
import {
  type MonitorSample,
  modelRate,
  packageChart,
  thinSamples,
  windowEnergy,
} from "../src/features/monitor/live-history.ts";
import {
  type RecordedSample,
  endNow,
  fillGaps,
  recordedGpuKey,
  recordedSamples,
} from "../src/features/monitor/recorded-history.ts";
import {
  HISTORY_WINDOWS_MS,
  monitorWindows,
  selectedWindowMs,
  useMonitorWindowStore,
  windowLabel,
} from "../src/features/monitor/window-store.ts";
import type { SystemInfoResponse } from "../src/hooks/use-system.ts";
import { readSrc } from "./helpers/kit.ts";

function live(t: number, gap?: boolean): MonitorSample {
  return {
    t,
    ...(gap ? { gap } : {}),
    cpu: 1,
    cpuTempC: null,
    ramUsedGb: 1,
    gpus: [],
    decode: null,
    prefill: null,
    diskRead: null,
    diskWrite: null,
    netRecv: null,
    netSent: null,
  };
}

function recorded(t: number, cpu = 50): RecordedSample {
  const values = { load: 10, vram: 4, temp: 40, power: null };
  return {
    t,
    cpu,
    cpu_temp: 60,
    ram: 12,
    decode: 30,
    disk_read: 1,
    disk_write: 2,
    net_recv: 3,
    net_sent: 4,
    peak: { cpu: 90, ram: 14 },
    gpus: [
      { key: "gpu:physical:0:RTX", ...values, peak: { ...values, load: 99 } },
    ],
  };
}

test("long ranges appear only with a recording", () => {
  assert.deepEqual(monitorWindows(null).map(windowLabel), ["1m", "5m", "15m"]);
  assert.deepEqual(monitorWindows(null, true).map(windowLabel), [
    "1m",
    "5m",
    "15m",
    "1h",
    "24h",
    "7d",
    "30d",
  ]);
  assert.deepEqual(monitorWindows(60, true).map(windowLabel), [
    "1m",
    "5m",
    "15m",
    "1h",
    "24h",
    "7d",
    "30d",
  ]);
  const week = HISTORY_WINDOWS_MS[2];
  assert.equal(selectedWindowMs(week, null, true), week);
  assert.equal(selectedWindowMs(week, null), 300_000);
});

test("recorded speed is a total, never a model's own zero", () => {
  const history = [10, 20, 30].map((t) => recorded(t));
  const samples = recordedSamples(
    { bucket_s: 10, samples: history },
    new Map(),
  );
  assert.equal(modelRate(samples[0], null, "decode"), 30);
  assert.equal(modelRate(samples[0], "m", "decode"), null);
  const rates = new Map([["m", { decode: 5, prefill: 0 }]]);
  const mixed = [...samples, { ...live(40_000), decode: 5, byModel: rates }];
  assert.deepEqual(
    thinSamples(mixed, 2).map((sample) => modelRate(sample, "m", "decode")),
    [null, 5],
  );
});

test("a recorded card is matched to the live one, whichever inventory lists it", () => {
  const device = (name: string, index: number, kind: string) => ({
    index,
    index_kind: kind,
    name,
    memory_total_gb: 24,
  });
  const system = {
    gpu: {
      available: true,
      backend: "cuda",
      devices: [device("RTX", 0, "physical")],
    },
    inference_gpu: {
      available: true,
      backend: "cuda+vulkan",
      devices: [device("RTX", 0, "physical"), device("Radeon", 1, "vulkan")],
    },
  } as unknown as SystemInfoResponse;
  assert.deepEqual(
    monitorGpus(system).map((gpu) => recordedGpuKey(system, gpu)),
    ["gpu:physical:0:RTX", "inference:vulkan:1:Radeon"],
  );
  const only = {
    gpu: { available: false, devices: [] },
    inference_gpu: system.inference_gpu,
  };
  const [first] = monitorGpus(
    only as unknown as SystemInfoResponse,
  ) as MonitorGpu[];
  assert.equal(
    recordedGpuKey(only as unknown as SystemInfoResponse, first),
    "inference:physical:0:RTX",
  );
});

test("recorded samples take the live card's key, and peaks only when averaged", () => {
  const keys = new Map([["gpu:physical:0:RTX", "0"]]);
  const [averaged] = recordedSamples(
    { bucket_s: 180, samples: [recorded(1000)] },
    keys,
  );
  assert.equal(averaged.t, 1_000_000);
  assert.equal(averaged.gpus[0].key, "0");
  assert.equal(averaged.gpus[0].peak?.load, 99);
  assert.deepEqual(averaged.peak, { cpu: 90, ramUsedGb: 14 });
  const [detail] = recordedSamples(
    { bucket_s: 10, samples: [recorded(1000)] },
    keys,
  );
  assert.equal(detail.peak, undefined);
  assert.equal(detail.gpus[0].peak, undefined);
});

test("background watts and independent peaks survive old or missing CPU fields", () => {
  const [old, current, zero] = [recorded(0), recorded(180), recorded(360)];
  current.cpu_power = 82;
  current.peak.cpu_power = 143;
  current.gpus[0].power = 190;
  current.gpus[0].peak.power = 352;
  zero.cpu_power = zero.peak.cpu_power = 0;
  const rows = recordedSamples(
    { bucket_s: 180, samples: [old, current, zero] },
    new Map([["gpu:physical:0:RTX", "physical-uuid"]]),
  );
  assert.deepEqual(rows.map((s) => s.cpuPowerW), [null, 82, 0]);
  assert.deepEqual(rows.map((s) => s.peak?.cpuPowerW), [undefined, 143, 0]);
  assert.equal(rows[1].gpus[0].key, "physical-uuid");
  assert.equal(rows[1].gpus[0].powerW, 190);
  assert.equal(rows[1].gpus[0].peak?.powerW, 352);
});

test("recorded readings fill charts without bridging or billing a live-monitor pause", () => {
  const chart = recordedSamples({
    bucket_s: 10,
    samples: [20, 30].map((t) => {
      const sample = recorded(t);
      sample.cpu_power = 400;
      sample.gpus[0].power = 500;
      return sample;
    }),
  }, new Map());
  const seen = [0, 1000, 50_000, 51_000].map((t) => ({
    ...live(t),
    cpuPowerW: 100,
    gpus: [{ ...chart[0].gpus[0], powerW: 200 }],
  }));
  const merged = fillGaps(seen, chart);
  assert.deepEqual(merged.map((s) => !!s.breakBefore), [false, false, true, false, true, false]);
  assert.deepEqual(packageChart(merged).map((s) => s.cpuPowerW), [100, 100, 400, 400, 100, 100]);
  assert.deepEqual(windowEnergy(chart, 0), { cpuWh: null, energyTotals: {} });
  const measured = windowEnergy(merged, 0);
  assert.equal(measured.cpuWh, 200 / 3600);
  assert.equal(measured.energyTotals["gpu:physical:0:RTX"], 400 / 3600);
  const interrupted = fillGaps([{ ...seen[0] }, { ...seen[1], gap: true }], chart);
  assert.equal(interrupted[1].gap, true);
});

test("a mixed chart bucket keeps model peaks but recorded-only buckets stay unattributed", () => {
  const rows = recordedSamples({ bucket_s: 10, samples: [recorded(20), recorded(30)] }, new Map());
  const point = {
    ...live(1000), decode: 7,
    byModel: new Map([["m", { decode: 7, prefill: 0 }]]),
  };
  const [mixed] = thinSamples([point, ...rows], 1);
  assert.equal(modelRate(mixed, "m", "decode"), 7);
  assert.equal(modelRate(mixed, null, "decode"), 30);
  assert.equal(modelRate(thinSamples(rows, 1)[0], "m", "decode"), null);
});

test("time when nothing was recorded breaks the line", () => {
  const samples = recordedSamples(
    { bucket_s: 60, samples: [recorded(0), recorded(60), recorded(600)] },
    new Map(),
  );
  assert.deepEqual(
    samples.map((sample) => sample.gap ?? false),
    [false, false, true],
  );
});

test("the recording fills the stretch when no monitor was open", () => {
  const history = [0, 10, 20, 30, 40, 50].map((s) => live(s * 1000));
  const merged = fillGaps(
    [live(1000), live(2000), live(48_000, true), live(49_000)],
    history,
  );
  assert.deepEqual(
    merged.map((sample) => sample.t / 1000),
    [1, 2, 20, 30, 48, 49],
  );
  assert.equal(merged[4].gap, false);
  const untouched = [live(1000), live(500_000, true)];
  assert.deepEqual(fillGaps(untouched, []), untouched);
});

test("a long chart ends at the live reading", () => {
  const old = [live(0), live(60_000)];
  assert.equal(endNow(old, live(90_000, true), 60_000).at(-1)?.gap, false);
  assert.equal(endNow(old, live(900_000), 60_000).at(-1)?.gap, true);
  assert.equal(endNow(old, undefined, 60_000).length, 2);
  assert.equal(endNow([], live(5), 60_000).length, 1);
});

test("nothing asks for history unless the owner has one", () => {
  const src = readSrc("features/monitor/history-store.ts");
  assert.match(src, /if \(isOwner\) \{/);
  assert.match(src, /if \(!available \|\| hidden \|\| held\) \{\s*return;/);
  assert.match(
    readSrc("features/settings/tabs/resources-tab.tsx"),
    /<MonitorWindowSetting \/>\s*<MonitorHistorySetting \/>/,
  );
});

test("a stretch with neither a monitor nor a recording stays empty", () => {
  const merged = fillGaps(
    [live(600_000), live(601_000)],
    [live(0), live(10_000)],
  );
  assert.deepEqual(
    merged.map((sample) => sample.gap ?? false),
    [false, false, true, false],
  );
});

test("an hour keeps its live samples; only a day or more is all averages", () => {
  assert.match(
    readSrc("features/monitor/monitor-page.tsx"),
    /if \(hasHistory && windowMs >= DAY_MS\) \{\s*return endNow\(/,
  );
});

test("leaving the custom range empty keeps a long range", () => {
  const store = useMonitorWindowStore.getState();
  store.setWindowMs(HISTORY_WINDOWS_MS[2]);
  store.setCustomMinutes(null);
  assert.equal(
    useMonitorWindowStore.getState().windowMs,
    HISTORY_WINDOWS_MS[2],
  );
  store.setWindowMs(45 * 60_000);
  store.setCustomMinutes(null);
  assert.equal(useMonitorWindowStore.getState().windowMs, 300_000);
});

test("the Monitor page switches recording and explains it", () => {
  const src = readSrc("features/monitor/monitor-page.tsx");
  assert.match(src, /<LiveMonitorToggle \/>\s*<RecordHistoryToggle \/>/);
  const toggle = src.slice(
    src.indexOf("function RecordHistoryToggle"),
    src.indexOf("function LiveMonitorToggle"),
  );
  assert.match(toggle, /setEnabled\(!status\.enabled\)/);
  assert.match(toggle, /monitorHistoryDescription/);
});
