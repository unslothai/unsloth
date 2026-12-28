// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store, fireWindowEvent } = installLocalStorageFake();

const {
  TEMPERATURE_UNIT_STORAGE_KEY,
  defaultTemperatureUnit,
  getTemperatureUnit,
  setTemperatureUnit,
  subscribeTemperatureUnit,
} = await import("../src/lib/temperature-unit.ts");
const { formatTemperature, temperatureSuffix, temperatureValue } = await import(
  "../src/components/monitor-details.ts"
);
const { monitorSummary } = await import(
  "../src/features/monitor/monitor-summary.ts"
);

test.afterEach(() => store.clear());

for (const [timeZone, locale, unit] of [
  ["Australia/Sydney", "en-US", "C"],
  ["America/Toronto", "en-US", "C"],
  ["America/New_York", "en-GB", "F"],
  ["Pacific/Honolulu", "en-GB", "F"],
  ["America/Indianapolis", "en-GB", "F"],
  ["UTC", "en-US", "F"],
  ["UTC", "en-CA", "C"],
  [undefined, "es-US", "F"],
] as const) {
  test(`${timeZone ?? "No zone"} with ${locale} defaults to °${unit}`, async (t) => {
    store.set("unsloth_system_languages", JSON.stringify([locale]));
    store.set(
      "unsloth_time_zone",
      unit === "C" ? "America/Chicago" : "Europe/London",
    );
    const options = new Intl.DateTimeFormat().resolvedOptions();
    t.mock.method(Intl.DateTimeFormat.prototype, "resolvedOptions", () => ({
      ...options,
      timeZone,
      locale,
    }));
    const url = new URL("../src/lib/temperature-unit.ts", import.meta.url);
    url.search = `${timeZone}-${locale}`;
    const page: typeof import("../src/lib/temperature-unit.ts") = await import(
      url.href
    );
    assert.equal(page.getTemperatureUnit(), unit);
    const override = unit === "C" ? "F" : "C";
    page.setTemperatureUnit(override);
    assert.equal(page.getTemperatureUnit(), override);
    store.delete(TEMPERATURE_UNIT_STORAGE_KEY);
    assert.equal(page.getTemperatureUnit(), unit);
  });
}

test("Fahrenheit converts before rounding", () => {
  assert.equal(formatTemperature(0, "F"), "32°F");
  assert.equal(formatTemperature(100, "F"), "212°F");
  assert.equal(formatTemperature(-40, "F"), "-40°F");
  assert.equal(formatTemperature(61.4, "F"), "143°F");
  assert.equal(temperatureValue(85, "F"), 185);
  assert.equal(temperatureSuffix("F"), "°F");
  assert.equal(formatTemperature(61.4, "C"), "61°C");
});

test("the toggle persists both units and notifies subscribers", () => {
  let calls = 0;
  const unsubscribe = subscribeTemperatureUnit(() => {
    calls += 1;
  });
  setTemperatureUnit("F");
  assert.equal(store.get(TEMPERATURE_UNIT_STORAGE_KEY), "F");
  assert.equal(getTemperatureUnit(), "F");
  assert.equal(formatTemperature(100), "212°F");
  setTemperatureUnit("C");
  assert.equal(store.get(TEMPERATURE_UNIT_STORAGE_KEY), "C");
  assert.equal(calls, 2);

  store.set(TEMPERATURE_UNIT_STORAGE_KEY, "F");
  fireWindowEvent("storage", { key: TEMPERATURE_UNIT_STORAGE_KEY });
  fireWindowEvent("storage", { key: "unrelated" });
  assert.equal(calls, 3);
  unsubscribe();
  fireWindowEvent("storage", { key: null });
  assert.equal(calls, 3);
});

test("garbage in storage falls back to the automatic default", () => {
  store.set(TEMPERATURE_UNIT_STORAGE_KEY, "kelvin");
  assert.equal(getTemperatureUnit(), defaultTemperatureUnit());
});

test("the copied monitor summary follows the preference", () => {
  const system = {
    cpu: { usage_percent: 12 },
    gpu: { available: true, devices: [] },
  } as unknown as Parameters<typeof monitorSummary>[0]["system"];
  const counters = {
    cpu: { temperature_c: 50 },
  } as unknown as Parameters<typeof monitorSummary>[0]["counters"];
  const lines = () =>
    monitorSummary({ api: null, system, counters, gpus: [], at: new Date(0) });
  setTemperatureUnit("C");
  assert.match(lines(), /CPU: 12%, 50°C/);
  setTemperatureUnit("F");
  assert.match(lines(), /CPU: 12%, 122°F/);
});

test("Reset all local preferences clears the unit", () => {
  const source = readSrc("features/settings/tabs/general-tab.tsx");
  const keys = source.slice(
    source.indexOf("const PREFS_KEYS"),
    source.indexOf("];", source.indexOf("const PREFS_KEYS")),
  );
  assert.match(keys, /TEMPERATURE_UNIT_STORAGE_KEY/);
});

test("no screen formats a temperature by hand", () => {
  for (const file of [
    "components/floating-monitor.tsx",
    "features/monitor/monitor-detailed.tsx",
    "features/monitor/monitor-page.tsx",
    "features/monitor/monitor-summary.ts",
    "features/settings/tabs/resources-tab.tsx",
    "features/studio/sections/progress-section.tsx",
  ]) {
    assert.doesNotMatch(readSrc(file), /°C/, file);
  }
});
