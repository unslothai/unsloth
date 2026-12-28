// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { empty } from "../src/features/monitor/electricity.ts";
import {
  type GapReport,
  checkGaps,
  comparison,
  displayZone,
  missingDetails,
  validHealth,
} from "../src/features/monitor/energy-health.ts";

const prior = {
  ...empty(),
  meter: "gpu/0/100",
  seconds: 3600,
  kwh: 2,
  cost: 8,
};
const current = { ...prior, kwh: 1.5, cost: 9 };
test("the meter calendar crosses leap days and years without using browser dates", () => {
  const leap = {
    savedAt: null,
    delayed: false,
    yesterday: "2024-02-29",
    previousMonth: "2024-02",
    dayBefore: prior,
    monthBefore: null,
  };
  const jan = { ...leap, yesterday: "2025-12-31", previousMonth: "2025-12" };
  assert.ok(validHealth(leap, "2024-03-01", () => true));
  assert.ok(validHealth(jan, "2026-01-01", () => true));
  assert.ok(!validHealth(leap, "2026-03-01", () => true));
  assert.ok(!validHealth(leap, "2024-03-01", () => false));
  assert.ok(
    !validHealth(
      { ...leap, savedAt: Number.POSITIVE_INFINITY },
      "2024-03-01",
      () => true,
    ),
  );
  assert.equal(displayZone("Europe/Moscow"), "Europe/Moscow");
  assert.equal(displayZone("local"), "UTC");
});

test("period changes require a real baseline and separately validated prices", () => {
  const result = comparison(current, prior);
  assert.equal(result.kwh, -0.25);
  assert.equal(result.cost, 0.125);
  assert.equal(comparison(current, null).before.kwh, null);
  assert.equal(comparison(empty(), prior).now.cost, null);
  const free = { ...current, cost: 0, kwh: 0 };
  assert.equal(comparison(free, prior).cost, -1);
  assert.equal(comparison(free, prior).now.kwh, 0);
  assert.equal(comparison(current, free).cost, null);
  assert.equal(comparison(current, free).kwh, null);
  assert.equal(comparison({ ...current, unpriced: 1 }, prior).kwh, -0.25);
  assert.equal(comparison({ ...current, unpriced: 1 }, prior).now.cost, null);
  for (const patch of [
    { missing: 1 },
    { estimated: true, missing: 1 },
    { meter: "*" },
    { meter: "cpu/0/100" },
  ]) {
    const partial = comparison(current, { ...prior, ...patch });
    assert.equal(partial.cost, null);
    assert.equal(partial.before.cost, null);
    assert.equal(partial.kwh, null);
  }
});

test("priced interpolation keeps the amount but cannot establish a trend", () => {
  const interpolated = { ...prior, estimated: true };
  for (const [a, b] of [
    [current, interpolated],
    [interpolated, current],
  ]) {
    const pair = comparison(a, b);
    assert.equal(pair.now.cost, a.cost);
    assert.equal(pair.before.cost, b.cost);
    assert.equal(pair.kwh, null);
    assert.equal(pair.cost, null);
  }
  assert.equal(comparison({ ...interpolated, cost: 0 }, null).now.cost, 0);
  assert.equal(
    comparison(current, { ...interpolated, unpriced: 1 }).before.cost,
    null,
  );
  assert.equal(
    comparison(current, { ...interpolated, meter: "cpu/0/100" }).before.cost,
    null,
  );
  assert.equal(
    comparison(current, { ...interpolated, seconds: 0 }).before.cost,
    null,
  );
});

test("gap details are bounded, dated and checked against the selected ledger", () => {
  const row = { start: 1000, end: 1500, seconds: 0.5, reason: "gpu" as const };
  const report: GapReport = {
    day: "2024-02-29",
    revision: 1,
    timezone: "UTC",
    missing: 0.5,
    measured: 45,
    truncated: false,
    rows: [row],
  };
  const read = (patch: Partial<GapReport>) =>
    checkGaps({ ...report, ...patch }, report.day, 1, "UTC");
  assert.ok(!missingDetails(read({})));
  assert.equal(read({ estimated: true }).estimated, true);
  assert.ok(!missingDetails(read({ missing: 0.5000000001 })));
  assert.ok(missingDetails(read({ rows: [] })));
  assert.ok(missingDetails(read({ missing: 15, truncated: true })));
  assert.equal(
    read({ rows: new Array(128).fill(row), missing: 64 }).rows.length,
    128,
  );
  for (const bad of [
    { estimated: "false" as unknown as boolean },
    { rows: new Array(129).fill(row) },
    { day: "2024-02-28" },
    { revision: 2 },
    { timezone: "GMT" },
    { missing: -1 },
    { measured: Number.NaN },
    { rows: [{ ...row, end: 1000 }] },
    { rows: [{ ...row, seconds: Number.POSITIVE_INFINITY }] },
    { rows: [{ ...row, reason: "unknown" }] },
  ]) {
    assert.throws(() => read(bad as Partial<GapReport>), { message: "server" });
  }
});
