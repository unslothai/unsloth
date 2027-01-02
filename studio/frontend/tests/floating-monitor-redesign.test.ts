// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_MONITOR_REFRESH_MS,
  MONITOR_REFRESH_OPTIONS_MS,
  monitorRefreshMs,
} from "../src/components/monitor-refresh.ts";
import { readSrc } from "./helpers/kit.ts";

const floatingMonitor = readSrc("components/floating-monitor.tsx");

test("refresh rate keeps the old 5 s default and only accepts listed intervals", () => {
  assert.equal(DEFAULT_MONITOR_REFRESH_MS, 5000);
  for (const ms of MONITOR_REFRESH_OPTIONS_MS) {
    assert.equal(monitorRefreshMs(ms), ms);
  }
  // A 0 or junk value from storage must not turn the poll into a busy loop.
  for (const junk of [0, -1, 1, 250, Number.NaN, "1000", null, undefined]) {
    assert.equal(monitorRefreshMs(junk), DEFAULT_MONITOR_REFRESH_MS);
  }
});

test("the floating monitor polls at the stored rate through the loop the Monitor page shares", () => {
  assert.match(floatingMonitor, /monitorRefreshMs\(state\.refreshMs\)/);
  assert.match(floatingMonitor, /useLiveMonitorPolling\(refreshMs, !visible\)/);
  assert.doesNotMatch(floatingMonitor, /useSystemInfo\(/);
});

test("the panel has no native resize grip: it sizes to its content", () => {
  assert.match(floatingMonitor, /layout \? "top-0 left-0" : "right-0 bottom-0"/);
});

test("unified memory is one Memory row, not a RAM bar and a VRAM bar of the same pool", () => {
  assert.match(floatingMonitor, /unifiedPool &&\s+memoryDisplay\.sharedDevices\.length === 0/);
  assert.match(floatingMonitor, /liveMonitor\.memory"/);
  assert.match(floatingMonitor, /liveMonitor\.gpuInUse"/);
  assert.match(floatingMonitor, /liveMonitor\.availableForModels"/);
});

test("the card drags from its background, and controls and resize edges keep their pointer", () => {
  assert.match(floatingMonitor, /event\.target\.closest\(BACKGROUND_DRAG_EXCLUDED\)/);
  assert.match(floatingMonitor, /\[role="button"\], \[data-testid="floating-monitor-resize"\]/);
  assert.match(floatingMonitor, /data-testid="floating-monitor-drag-handle"/);
});

test("at a fast refresh the GPU rows follow it instead of the backend's 10 s GPU cache", () => {
  const hook = readSrc("hooks/use-system.ts");
  assert.match(hook, /params\.set\("gpu_max_age", String\(gpuMaxAgeMs \/ 1000\)\)/);
  assert.match(
    readSrc("features/monitor/use-live-monitor.ts"),
    /fetchSystemInfo\(\{ force: true, gpuMaxAgeMs: intervalMs, powerHistory: true \}\)/,
  );
  assert.doesNotMatch(readSrc("features/settings/tabs/resources-tab.tsx"), /gpuMaxAgeMs/);
});

test("a normal reading is not tinted with the theme accent, which is red in some themes", () => {
  const meter = readSrc("components/monitor-memory.tsx");
  assert.match(meter, /ok: "text-muted-foreground"/);
  assert.doesNotMatch(meter, /text-primary|text-control-accent/);
  assert.doesNotMatch(floatingMonitor, /text-primary|text-control-accent/);
});

test("CPU, GPU load and VRAM take no warning level: a busy or full card is the normal case", () => {
  const load = floatingMonitor.match(/label=\{t\("settings\.resources\.liveMonitor\.gpuLoad"\)\}[\s\S]*?\/>/)?.[0];
  const vram = floatingMonitor.match(/testId="floating-monitor-vram"[\s\S]*?<\/MeterRow>/)?.[0];
  const card = floatingMonitor.match(/testId="floating-monitor-gpu-card"[\s\S]*?\n            \/>/)?.[0];
  const cpu = floatingMonitor.match(/testId="floating-monitor-cpu"[\s\S]*?\/>/)?.[0];
  assert.ok(cpu?.includes('label={t("settings.resources.liveMonitor.cpuLoad")}'));
  for (const row of [load, vram, card, cpu]) {
    assert.ok(row);
    assert.doesNotMatch(row, /level=/);
  }
  assert.match(floatingMonitor, /TELEMETRY_LINE_TEXT\[temperatureLevel\(row\.temperatureC\)\]/);
  assert.match(floatingMonitor, /level=\{temperatureLevel\(celsius\)\}/);
  assert.match(floatingMonitor, /<TemperatureRow celsius=\{cpuTemp\} cpu/);
  assert.match(floatingMonitor, /level=\{usageLevel\(ramPercent\)\}/);
});

test("a card's name shows once: its readings sit under it with the VRAM row", () => {
  assert.match(floatingMonitor, /const soloTelemetry = soloCard \? telemetry\.get\(soloCard\) : undefined;/);
  assert.match(floatingMonitor, /name=\{shortCardName\(soloCard\.name\)\}[\s\S]*?\{totalVramRow\}\s+<\/GpuSection>/);
  assert.doesNotMatch(floatingMonitor, /cardLabel/);
  assert.match(floatingMonitor, /const details = card \? telemetry\.get\(card\) : undefined;/);
});

test("every bar is one size, and each is named for assistive tech", () => {
  const meter = readSrc("components/monitor-memory.tsx");
  assert.match(meter, /aria-label=\{label\}\s+className="h-1\.5"/);
  assert.doesNotMatch(floatingMonitor, /<Progress|className="h-1 /);
});

test("past two cards each card is one row with its readings on a line, so eight fit a screen", () => {
  assert.match(floatingMonitor, /const MAX_CARD_SECTIONS = 2;/);
  assert.match(floatingMonitor, /const section = details !== undefined && vram\.rows\.length <= MAX_CARD_SECTIONS;/);
  assert.match(floatingMonitor, /footer=\{!section && details && <TelemetryLine row=\{details\} \/>\}/);
});

test("CPU package power is a watts-only readout without a meter", () => {
  const row = floatingMonitor.match(/testId="floating-monitor-cpu-power"[\s\S]*?\/>/)?.[0];
  assert.ok(row);
  assert.match(row, /readout=\{formatPower\(packageW, null\)\}/);
  assert.doesNotMatch(row, /percent=|marker=/);
  assert.match(readSrc("components/monitor-memory.tsx"), /percent !== undefined && \(/);
});

test("Escape leaves the options before it closes the popup, and they never scroll sideways", () => {
  assert.match(floatingMonitor, /if \(optionsOpen\) showOptions\(false\);\s*else onClose\(\);/);
  assert.match(floatingMonitor, /<Switch\s+size="sm"\s+className="after:hidden"/);
});

test("a queued request is not called generating", () => {
  assert.match(
    floatingMonitor,
    /phase\.kind === "generating"\s+\? t\("floatingPanels\.monitor\.generating"\)\s+: t\("generationStats\.working"\)/,
  );
});
