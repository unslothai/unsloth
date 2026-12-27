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
} from "../src/lib/written-numbers.ts";

const locales = Object.keys(LOCALES);
const sample = new Date(Date.UTC(2026, 2, 15, 14, 30, 45));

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

test("refuses text that only looks like a date", () => {
  for (const text of [
    "March of progress",
    "May I",
    "Monday",
    "Version 2",
    "Step 1",
    "10 km",
    "100",
    "10–20",
    "2400",
    "1st",
    "3rd place",
    "2.1.0",
    "3.11",
    "9.99",
    "16:9",
    "99:99",
    "12:60",
    "45.99.2024",
    "32/1/2024",
    "13/2024",
    "3400-20",
  ]) {
    assert.equal(isWrittenDate(text), false, text);
  }
});

test("refuses spellings that are not one number", () => {
  for (const text of [
    "1,23,4",
    "12,3456,789",
    "10-20",
    "10–20",
    "5 (10%)",
    "5±0.2",
    "5 of 10",
    "1h30",
    "10x20",
    "1/2",
    "½",
    "12:30",
    "5:4",
    "5.",
    "<5",
    "Step 1",
    "Q1",
    "v1.2",
    "#5",
    "5th",
    "5am",
    "",
    "—",
  ]) {
    assert.equal(readWrittenNumber(text), null, text);
  }
});

test("reads whole columns and settles a two-mark cell from the columns around it", () => {
  assert.deepEqual(readWrittenColumns([["5,4"]], "."), [{ unit: "", values: [5.4] }]);
  assert.deepEqual(readWrittenColumns([["1.234"]], "."), [{ unit: "", values: [1.234] }]);
  assert.deepEqual(readWrittenColumns([["1.234"]], ","), [{ unit: "", values: [1234] }]);
  assert.deepEqual(readWrittenColumns([["1,5", "2,25"], ["1.234"]], "."), [
    { unit: "", values: [1.5, 2.25] },
    { unit: "", values: [1234] },
  ]);
  assert.deepEqual(readWrittenColumns([["1.5", "2.25"], ["1.234"]], ","), [
    { unit: "", values: [1.5, 2.25] },
    { unit: "", values: [1.234] },
  ]);
  assert.deepEqual(readWrittenColumns([["1,5"], ["1.5"], ["1.234"]], ","), [
    { unit: "", values: [1.5] },
    { unit: "", values: [1.5] },
    { unit: "", values: [1234] },
  ]);
  assert.deepEqual(readWrittenColumns([["1,5"], ["1.5"], ["1.234"]], "."), [
    { unit: "", values: [1.5] },
    { unit: "", values: [1.5] },
    { unit: "", values: [1.234] },
  ]);
  const values = (column: string[], fallback: "." | ",") => readWrittenColumns([column], fallback)[0]?.values;
  for (const fallback of [".", ","] as const) {
    assert.deepEqual(values(["1,250", "980", "1,430"], fallback), [1250, 980, 1430]);
    assert.deepEqual(values(["€1.250", "€980", "€1.430"], fallback), [1250, 980, 1430]);
  }
  assert.deepEqual(values(["1.250", "980", "1.430"], ","), [1250, 980, 1430]);
  assert.deepEqual(values(["2.125", "64", "512"], "."), [2.125, 64, 512]);
  assert.deepEqual(
    readWrittenColumns([["1.500", "400"], ["1.234", "1.108"]], ".").map((column) => column?.values),
    [[1.5, 400], [1.234, 1.108]],
  );
  assert.deepEqual(values(["1,250", "12", "8"], "."), [1250, 12, 8]);
  assert.deepEqual(values(["1.125", "2", "2.875"], "."), [1.125, 2, 2.875]);
  assert.deepEqual(values(["1.234", "2.345"], "."), [1.234, 2.345]);
  assert.deepEqual(readWrittenColumns([["850 MB", "1.2 GB"]], "."), [null]);
  assert.deepEqual(readWrittenColumns([["850 MB", "900 MB"]], "."), [{ unit: "MB", values: [850, 900] }]);
  assert.deepEqual(readWrittenColumns([["5", "n/a"]], "."), [null]);
  assert.deepEqual(readWrittenColumns([[]], "."), [null]);
});
