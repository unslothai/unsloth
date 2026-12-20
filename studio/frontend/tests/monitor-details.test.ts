// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  MONITOR_DETAIL_METRICS,
  cpuPower,
  packageReading,
  cpuTemperature,
  formatGiBUsage,
  formatPower,
  formatTemperature,
  gpuTelemetryByDevice,
  gpuTelemetryRows,
  selectedDetailMetrics,
  swapUsage,
  temperatureLevel,
  usageLevel,
} from "../src/components/monitor-details.ts";

const ALL = selectedDetailMetrics(undefined);

test("CPU power uses PPT first and otherwise marks TDP at two thirds", () => {
  const fallback = packageReading(126, null, 105);
  assert.equal(fallback.scale, 157.5);
  assert.equal(fallback.percent, 80);
  assert.ok(Math.abs((fallback.marker ?? 0) - 200 / 3) < 1e-8);
  const actual = packageReading(70, 140, 105);
  assert.equal(actual.percent, 50);
  assert.equal(actual.marker, 75);
  assert.equal(packageReading(0, 90, 105).marker, null);
  assert.equal(packageReading(0, 140).percent, 0);
  assert.equal(packageReading(80).percent, null);
  const over = packageReading(178, null, 105);
  assert.equal(over.percent, 100);
  assert.equal(over.text, "178 W / TDP 105 W");
});

test("CPU power distinguishes PPT from rated TDP and preserves high readings", () => {
  assert.equal(packageReading(120, undefined, 105).text, "120 W / TDP 105 W");
  assert.equal(packageReading(90, 142, 105).text, "90 W / PPT 142 W / TDP 105 W");
  assert.equal(packageReading(85, 130).text, "85 W / PPT 130 W");
  assert.equal(packageReading(66, NaN, -1).text, "66 W");
  assert.equal(packageReading(66, 0, 105).ppt, null);
});

test("CPU power requires fresh package watts and the power metric", () => {
  for (const value of [undefined, null, NaN, Infinity, -1]) {
    assert.equal(cpuPower(value, true, ALL), null);
  }
  assert.equal(cpuPower(0, true, ALL), 0);
  assert.equal(cpuPower(72.5, true, ALL), 72.5);
  assert.equal(cpuPower(72, false, ALL), null);
  assert.equal(cpuPower(72, true, new Set(["temperature"])), null);
  assert.equal(formatPower(72, null), "72 W");
});

test("CPU temperature requires fresh data and the temperature metric", () => {
  for (const value of [undefined, null, NaN, Infinity]) {
    assert.equal(cpuTemperature(value, true, ALL), null);
  }
  assert.equal(cpuTemperature(43.2, false, ALL), null);
  assert.equal(cpuTemperature(43.2, true, selectedDetailMetrics(["power"])), null);
  assert.equal(cpuTemperature(43.2, true, ALL), 43.2);
  assert.equal(formatTemperature(40, "F"), "104°F");
});

test("stored metric selections survive and garbage falls back to every metric", () => {
  assert.deepEqual([...ALL], [...MONITOR_DETAIL_METRICS]);
  assert.deepEqual(
    [...selectedDetailMetrics("power")],
    [...MONITOR_DETAIL_METRICS],
  );
  assert.deepEqual(
    [...selectedDetailMetrics(["power", "bogus", "temperature"])],
    ["temperature", "power"],
  );
  assert.deepEqual([...selectedDetailMetrics([])], []);
  assert.deepEqual(
    [...selectedDetailMetrics(["bogus", 1])],
    [...MONITOR_DETAIL_METRICS],
  );
});

test("rows carry only readings the backend reported", () => {
  const rows = gpuTelemetryRows(
    [
      {
        index: 0,
        name: "NVIDIA B200",
        gpu_utilization_pct: 42,
        temperature_c: 61,
        power_draw_w: 312.5,
        power_limit_w: 1000,
      },
      { index: 1, name: "NVIDIA B200" },
      { index: 2, name: "NVIDIA B200", temperature_c: 55, power_draw_w: 80 },
    ],
    ALL,
  );
  assert.deepEqual(rows, [
    {
      key: "0",
      name: "GPU 0: NVIDIA B200",
      loadPct: 42,
      temperatureC: 61,
      powerDrawW: 312.5,
      powerLimitW: 1000,
      powerPct: 31.25,
    },
    {
      key: "2",
      name: "GPU 2: NVIDIA B200",
      loadPct: null,
      temperatureC: 55,
      powerDrawW: 80,
      powerLimitW: null,
      powerPct: null,
    },
  ]);
});

test("a deselected metric is dropped, and a device left with nothing is skipped", () => {
  const device = {
    index: 0,
    name: "RTX 4090",
    temperature_c: 70,
    gpu_utilization_pct: 10,
  };
  const rows = gpuTelemetryRows(
    [device],
    selectedDetailMetrics(["temperature"]),
  );
  assert.equal(rows.length, 1);
  assert.equal(rows[0].name, "RTX 4090");
  assert.equal(rows[0].loadPct, null);
  assert.equal(rows[0].temperatureC, 70);
  assert.deepEqual(
    gpuTelemetryRows([device], selectedDetailMetrics(["power"])),
    [],
  );
  assert.deepEqual(
    gpuTelemetryRows([{ index: 0, temperature_c: Number.NaN }], ALL),
    [],
  );
});

test("temperature turns amber at 80 C and red at 90 C", () => {
  assert.equal(temperatureLevel(79.9), "ok");
  assert.equal(temperatureLevel(80), "warm");
  assert.equal(temperatureLevel(90), "hot");
  assert.equal(formatTemperature(61.4, "C"), "61°C");
  assert.equal(formatPower(312.5, 1000), "313 / 1000 W");
  assert.equal(formatPower(80, null), "80 W");
});

test("the detailed view is opt-in and adds no request of its own", () => {
  const store = readFileSync(
    new URL(
      "../src/features/settings/stores/monitor-overlay-store.ts",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(store, /showDetails: false,/);
  const monitor = readFileSync(
    new URL("../src/components/floating-monitor.tsx", import.meta.url),
    "utf8",
  );
  // Rows render from the /api/system poll the monitor already runs.
  assert.doesNotMatch(monitor, /useGpuUtilization|api\/train\/hardware/);
  assert.match(monitor, /showDetails && displayedGpu\?\.available/);
});

test("the Detailed view row follows the Live monitor cards without a divider", () => {
  const tab = readFileSync(
    new URL("../src/features/settings/tabs/resources-tab.tsx", import.meta.url),
    "utf8",
  );
  const row = tab.match(
    /<SettingsRow\s+label=\{t\("settings\.resources\.liveMonitor\.detailedView"\)\}[^>]*>/,
  );
  assert.ok(row);
  assert.doesNotMatch(row[0], /border-t/);
});

test("a card finds its own readings by identity, not by its place in a filtered list", () => {
  const igpu = { index: 0, name: "AMD Radeon 780M", temperature_c: 44 };
  const card = { index: 1, name: "NVIDIA GeForce RTX 4090", gpu_utilization_pct: 97 };
  const silent = { index: 2, name: "NVIDIA GeForce RTX 4090" };
  const rows = gpuTelemetryByDevice([igpu, card, silent], ALL);
  assert.equal(rows.get(card)?.loadPct, 97);
  assert.equal(rows.get(card)?.name, "GPU 1: NVIDIA GeForce RTX 4090");
  assert.equal(rows.get(igpu)?.temperatureC, 44);
  assert.equal(rows.has(silent), false);
  assert.deepEqual([...rows.values()], gpuTelemetryRows([igpu, card, silent], ALL));
});

test("memory warns at 70% and turns critical at 90%", () => {
  assert.equal(usageLevel(69.9), "ok");
  assert.equal(usageLevel(70), "warm");
  assert.equal(usageLevel(90), "hot");
});

test("swap gets a row only once it holds something, and never from a missing reading", () => {
  assert.deepEqual(swapUsage(5.37, 8), { usedGb: 5.37, totalGb: 8, percent: 67.125 });
  assert.equal(swapUsage(0, 8), null);
  assert.equal(swapUsage(0.09, 8), null);
  assert.equal(swapUsage(undefined, undefined), null);
  assert.equal(swapUsage(Number.NaN, 8), null);
  assert.deepEqual(swapUsage(2.5, 2), { usedGb: 2.5, totalGb: 2.5, percent: 100 });
  assert.deepEqual(swapUsage(2.5, undefined), { usedGb: 2.5, totalGb: 2.5, percent: 100 });
  const monitor = readFileSync(
    new URL("../src/components/floating-monitor.tsx", import.meta.url),
    "utf8",
  );
  assert.match(monitor, /swapUsage\(systemInfo\.memory\?\.swap_used_gb, systemInfo\.memory\?\.swap_total_gb\)/);
  assert.match(monitor, /testId="floating-monitor-swap"/);
});

test("a used / total readout carries the unit once and never invents a zero", () => {
  assert.equal(formatGiBUsage(11.2, 12), "11.2 / 12.0 GiB");
  assert.equal(formatGiBUsage(3.2, 24), "3.20 / 24.0 GiB");
  assert.equal(formatGiBUsage(null, 12), "-- / 12.0 GiB");
});

test("base power is distinct from a measured limit", () => {
  const reading = packageReading(92, null, null, 65);
  assert.equal(reading.text, "92 W / PBP 65 W");
  assert.equal(reading.scale, 97.5);
  assert.equal(reading.ppt, null);
  assert.equal(packageReading(92, 130, null, 65).marker, 50);
});
