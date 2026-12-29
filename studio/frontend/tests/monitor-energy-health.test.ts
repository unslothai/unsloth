// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { empty } from "../src/features/monitor/electricity.ts";
import {
  type GapReport,
  checkGaps,
  comparison,
  coveragePercent,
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

test("quality is optional and sensor coverage uses each meter's own tracking time", () => {
  const aggregate = { measured: 40, interpolated: 5, missing: 5 };
  const quality = {
    ...aggregate,
    cpu: { measured: 9, interpolated: 1, missing: 0 },
    gpu: { measured: 46, interpolated: 0, missing: 4 },
  };
  const interval = {
    start: 1000,
    end: 1250,
    seconds: 0.25,
    source: "cpu",
    reason: "cadence",
  };
  const report: GapReport = {
    day: "2026-02-01",
    timezone: "UTC",
    revision: 1,
    measured: 45,
    missing: 5,
    truncated: false,
    rows: [],
  };
  const read = (patch: unknown) =>
    checkGaps(
      { ...report, ...(patch as Partial<GapReport>) },
      report.day,
      1,
      "UTC",
    );
  assert.equal(read({}).quality, undefined);
  assert.equal(read({ quality: null }).quality, null);
  const both = read({
    quality,
    interpolations: [interval],
    interpolationTruncated: true,
  });
  assert.equal(both.interpolations?.[0].reason, "cadence");
  assert.equal(both.interpolationTruncated, true);
  const partial = { ...quality, partial: true, cpu: null, gpu: aggregate };
  assert.deepEqual(read({ quality: partial, measured: 200 }).quality, partial);
  assert.equal(
    read({ quality, interpolations: new Array(128).fill(interval) })
      .interpolations?.length,
    128,
  );
  const fmt = new Intl.NumberFormat("en", {
    style: "percent",
    maximumFractionDigits: 2,
  });
  assert.equal(coveragePercent(fmt, both.quality, "measured"), "80%");
  assert.equal(coveragePercent(fmt, both.quality?.cpu, "measured"), "90%");
  assert.equal(coveragePercent(fmt, both.quality?.gpu, "missing"), "8%");
  assert.equal(coveragePercent(fmt, partial.cpu, "measured"), "—");
  const noTime = { measured: 0, interpolated: 0, missing: 0 };
  assert.equal(coveragePercent(fmt, noTime, "measured"), "—");
  const brief = { ...noTime, measured: 86400, interpolated: 0.1 };
  assert.equal(coveragePercent(fmt, brief, "missing"), "0%");
  assert.equal(coveragePercent(fmt, brief, "interpolated"), "<0.01%");
  assert.equal(coveragePercent(fmt, brief, "measured"), ">99.99%");
  assert.equal(
    coveragePercent(fmt, { ...noTime, measured: 1 }, "measured"),
    "100%",
  );
  for (const bad of [
    { quality: { ...quality, measured: -1 } },
    { quality: { ...quality, interpolated: Number.POSITIVE_INFINITY } },
    { quality: { ...quality, missing: Number.NaN } },
    { quality: { ...quality, partial: "false" } },
    { quality: { ...quality, cpu: {} } },
    { quality: { ...quality, gpu: { ...aggregate, missing: null } } },
    { quality: { ...quality, measured: 42 } },
    { quality: { ...quality, measured: 4 } },
    { quality: { ...partial, missing: 6 } },
    { quality: { ...quality, cpu: { ...aggregate, measured: 47 } } },
    { interpolationTruncated: "true" },
    { interpolations: null },
    { interpolations: new Array(129).fill(interval) },
    { interpolations: [{ ...interval, source: "other" }] },
    { interpolations: [{ ...interval, reason: "not_known" }] },
    { interpolations: [{ ...interval, seconds: 0 }] },
    { interpolations: [{ ...interval, end: interval.start }] },
    { interpolations: [{ ...interval, start: Number.NaN }] },
  ])
    assert.throws(() => read(bad), { message: "server" });
});

test("only a boolean can signal an unclean shutdown, older servers omit it", async () => {
  const health = {
    savedAt: null,
    delayed: false,
    yesterday: "2024-02-29",
    previousMonth: "2024-02",
    dayBefore: null,
    monthBefore: null,
  };
  for (const value of [health, { ...health, unclean: true }, { ...health, unclean: false }]) {
    assert.ok(validHealth(value, "2024-03-01", () => true));
  }
  const response = Response.json({ ...health, unclean: "false" });
  assert.equal(validHealth(await response.json(), "2024-03-01", () => true), false);
});

test("diagnostics accept calendar dates for isolated rows and reject malformed fields", async () => {
  const health = {
    savedAt: null, delayed: false, yesterday: "2024-02-29", previousMonth: "2024-02",
    dayBefore: null, monthBefore: null,
  };
  for (const damaged of [["2024-02-29"], ["2024-02-31"], ["raw"], [null], "2024-02-29", {}]) {
    const value = await Response.json({ ...health, damaged }).json();
    assert.equal(validHealth(value, "2024-03-01", () => true),
      Array.isArray(damaged) && damaged[0] === "2024-02-29");
  }
});
