// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { LOCALES } from "../src/i18n/locale-tags.ts";
import { isWrittenDate } from "../src/lib/written-dates.ts";
import {
  decimalMarkOf,
  readWrittenColumns,
  readWrittenNumber,
  tickLabels,
  ticksAround,
} from "../src/lib/written-numbers.ts";

const locales = Object.keys(LOCALES);
const sample = new Date(Date.UTC(2026, 2, 15, 14, 30, 45));

test("line chart labels show the unit and distinguish closely spaced values", () => {
  const ticks = ticksAround([1_000_000, 1_000_001, 1_000_002]);
  for (const locale of locales) {
    assert.equal(new Set(ticks.map(tickLabels(ticks, locale, ""))).size, ticks.length);
  }
  assert.equal(tickLabels([2, 3, 4], "en", "M")(2), "2\u00a0M");
});

test("every app language reads back its own Intl numbers", () => {
  const cases: [Intl.NumberFormatOptions, number, number][] = [
    [{}, 1234567, 1234567],
    [{ maximumFractionDigits: 1 }, 1234.5, 1234.5],
    [{ style: "percent" }, 0.12, 12],
    [{ style: "currency", currency: "USD" }, 1234, 1234],
    [{ maximumFractionDigits: 1 }, -1234.5, -1234.5],
  ];
  for (const locale of locales) {
    const mark = decimalMarkOf(locale);
    for (const [options, input, expected] of cases) {
      const text = new Intl.NumberFormat(locale, options).format(input);
      assert.equal(readWrittenNumber(text)?.values[mark], expected, `${locale}: ${text}`);
    }
  }
});

test("every app language reads back the dates it writes", () => {
  const options: Intl.DateTimeFormatOptions[] = [
    { dateStyle: "full" },
    { dateStyle: "long" },
    { dateStyle: "medium" },
    { dateStyle: "short" },
    { day: "numeric", month: "long" },
    { month: "long", year: "numeric" },
    { month: "long" },
    { hour: "numeric", minute: "2-digit", hour12: false },
    { hour: "numeric", minute: "2-digit", hour12: true },
    { hour: "numeric", hour12: true },
  ];
  for (const locale of locales) {
    for (const option of options) {
      const text = new Intl.DateTimeFormat(locale, { ...option, timeZone: "UTC" }).format(sample);
      assert.equal(isWrittenDate(text), true, `${locale}: ${text}`);
    }
  }
});

test("refuses text that only looks like a date or a number", () => {
  for (const text of ["March of progress", "May I", "Monday", "Version 2", "10 km", "2400", "2.1.0", "9.99", "16:9", "99:99", "45.99.2024", "13/2024"]) {
    assert.equal(isWrittenDate(text), false, text);
  }
  for (const text of ["1,23,4", "12,3456,789", "10–20", "5 (10%)", "5±0.2", "1h30", "1/2", "12:30", "5.", "<5", "Q1", "v1.2", "5th", ""]) {
    assert.equal(readWrittenNumber(text), null, text);
  }
});

test("reads whole columns and settles a two-mark cell from the columns around it", () => {
  const values = (columns: string[][], fallback: "." | ",") => readWrittenColumns(columns, fallback).map((column) => column?.values);
  assert.deepEqual(values([["Rs.90", "Rs.100", "Rs.1500"], [".75", ".25"]], "."), [[90, 100, 1500], [0.75, 0.25]]);
  assert.deepEqual(values([["1.234"]], "."), [[1.234]]);
  assert.deepEqual(values([["1.234"]], ","), [[1234]]);
  assert.deepEqual(values([["1,5", "2,25"], ["1.234"]], "."), [[1.5, 2.25], [1234]]);
  assert.deepEqual(values([["1.5", "2.25"], ["1.234"]], ","), [[1.5, 2.25], [1.234]]);
  for (const fallback of [".", ","] as const) {
    assert.deepEqual(values([["1,250", "980", "1,430"]], fallback), [[1250, 980, 1430]]);
    assert.deepEqual(values([["€1.250", "€980", "€1.430"]], fallback), [[1250, 980, 1430]]);
  }
  assert.deepEqual(readWrittenColumns([["850 MB", "900 MB"]], "."), [{ unit: "MB", values: [850, 900] }]);
  assert.deepEqual(readWrittenColumns([["850 MB", "1.2 GB"], ["5", "n/a"], []], "."), [null, null, null]);
});
