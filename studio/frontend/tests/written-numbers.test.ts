// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { LOCALES } from "../src/i18n/locale-tags.ts";
import { isWrittenDate, isYearNumber, runsBackwards } from "../src/lib/written-dates.ts";
import {
  asciiDigits,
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

// Each language's own decade and quarter, from the spellings it uses.
const rows: [string, string[], string[]][] = [
  ["en", ["1990s"], ["first quarter", "1st quarter"]],
  ["de", ["1990er", "1990er Jahre"], ["1. Quartal"]],
  ["fr", ["années 1990"], ["T1", "1er trimestre"]],
  ["es", ["años 1990", "década de 1990"], ["T1", "1.er trimestre"]],
  ["it", ["anni 1990"], ["T1", "1º trimestre"]],
  ["pt-BR", ["anos 1990", "década de 1990"], ["T1", "1º trimestre"]],
  ["nl", ["jaren 1990"], ["K1", "1e kwartaal"]],
  ["sv", ["1990-talet"], ["K1", "kvartal 1"]],
  ["pl", ["lata 1990."], ["I kw.", "1. kwartał"]],
  ["cs", ["90. léta"], ["1. čtvrtletí"]],
  ["ru", ["1990-е"], ["1-й квартал", "I квартал"]],
  ["uk", ["1990-ті"], ["1-й квартал", "I квартал"]],
  ["tr", ["1990'lar"], ["1. çeyrek"]],
  ["id", ["1990-an"], ["kuartal 1", "triwulan I"]],
  ["vi", ["thập niên 1990"], ["quý 1", "quý I"]],
  ["th", ["ทศวรรษ 1990"], ["ไตรมาส 1"]],
  ["hi", ["1990 का दशक"], ["पहली तिमाही"]],
  ["ar", ["عقد 1990"], ["الربع الأول"]],
  ["fa", ["دهه ۱۹۹۰"], ["سه‌ماهه اول"]],
  ["he", ["שנות ה-90"], ["רבעון 1"]],
  ["ja", ["1990年代"], ["第1四半期"]],
  ["ko", ["1990년대"], ["1분기"]],
  ["zh-CN", ["1990年代"], ["第一季度"]],
  ["zh-TW", ["1990年代"], ["第一季"]],
];

test("each language's decade and quarter read, other years and quarters do not", () => {
  for (const [locale, decades, quarters] of rows) {
    assert.ok(locales.includes(locale), locale);
    for (const decade of decades) {
      assert.equal(isWrittenDate(decade), true, `${locale}: ${decade}`);
      const other = decade.replace(/(?<!\d)(?:۱۹۹۰|1990|90)(?!\d)/u, (match) =>
        match.length === 4 ? (/^[۰-۹]/u.test(match) ? "۱۹۹۵" : "1995") : "95",
      );
      assert.equal(isWrittenDate(other), false, `${locale}: ${other}`);
    }
    for (const quarter of quarters) {
      assert.equal(isWrittenDate(quarter), true, `${locale}: ${quarter}`);
      const other = quarter.replace(/(?<!\d)1(?!\d)/, "5");
      if (other !== quarter) assert.equal(isWrittenDate(other), false, `${locale}: ${other}`);
    }
  }
});

test("Q1 to Q4 read in every language, and quarters take a year before or after", () => {
  for (const locale of locales) {
    for (const quarter of ["Q1", "Q2", "Q3", "Q4"]) {
      assert.equal(isWrittenDate(quarter), true, `${locale}: ${quarter}`);
    }
  }
  for (const text of ["Q3 2025", "2025 Q3", "3. Quartal 2025", "2025 first quarter", "2025年第一季度"]) {
    assert.equal(isWrittenDate(text), true, text);
  }
  assert.equal(isWrittenDate("Q5"), false);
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

test("tells dates that run from the newest to the oldest, in every language", () => {
  const months = [2, 1, 0].map((month) => Date.UTC(2026, month, 15, 14, 30));
  const options: Intl.DateTimeFormatOptions[] = [
    { dateStyle: "long" },
    { dateStyle: "medium" },
    { dateStyle: "short" },
    { month: "long", year: "numeric" },
    { month: "long" },
    { month: "short" },
  ];
  for (const locale of locales) {
    for (const option of options) {
      const format = new Intl.DateTimeFormat(locale, { ...option, timeZone: "UTC" });
      const texts = months.map((month) => format.format(month));
      assert.equal(runsBackwards(texts), true, `${locale}: ${texts.join("; ")}`);
      assert.equal(runsBackwards(texts.reverse()), false, `${locale}: ${texts.join("; ")}`);
    }
  }
  const backwards = [
    ["2026", "2025", "2023–2024"],
    ["2020–2024", "2010–2019"],
    ["15–17 March 2026", "1–3 March 2026"],
    ["2026-01", "2025-12"],
    ["Q1 2026", "Q4 2025"],
    ["1990s", "1980s", "1970s"],
    ["14:30", "13:30", "12:30"],
  ];
  for (const texts of backwards) assert.equal(runsBackwards(texts), true, texts.join("; "));
  const others = [
    ["December", "January"],
    ["November", "December", "January"],
    // Going back when the month comes first, and on when the day does.
    ["3/4/2026", "2/5/2026", "1/6/2026"],
    ["500 BC", "300 BC", "44 BC"],
    ["11:00 AM", "12:00 PM", "1:00 PM"],
  ];
  for (const texts of others) assert.equal(runsBackwards(texts), false, texts.join("; "));
});

test("reads ISO, clock, year and range forms", () => {
  for (const text of [
    "2026-03-15",
    "2026-03",
    "2026",
    "1000",
    "14h30",
    "14.30 Uhr",
    "๒๕๖๙",
    "Sunday, March 15, 2026",
    "March 15 – 17, 2026",
    "15–17 March 2026",
    "March 2026 – May 2026",
    "10:00-11:30",
    "1990-95",
    "March 1st, 2026",
    "1st March 2026",
    "1er mars 2026",
    "1º de março de 2026",
    "500 BCE",
    "AD 79",
    "44 BC",
  ]) {
    assert.equal(isWrittenDate(text), true, text);
  }
});

test("counts whole years in the ranges of each language", () => {
  assert.equal(isYearNumber(2026, "en"), true);
  assert.equal(isYearNumber(1500, "en"), false);
  assert.equal(isYearNumber(1400, "fa"), true);
  assert.equal(isYearNumber(2569, "th"), true);
  assert.equal(isYearNumber(2569, "en"), false);
  assert.equal(isYearNumber(2026.5, "en"), false);
});

test("reads a cell as one number with its unit and the marks it allows", () => {
  assert.deepEqual(readWrittenNumber("1.234"), { unit: "", values: { ".": 1.234, ",": 1234 } });
  assert.deepEqual(readWrittenNumber("5,4"), { unit: "", values: { ",": 5.4 } });
  assert.deepEqual(readWrittenNumber("1,234,567"), { unit: "", values: { ".": 1234567 } });
  assert.deepEqual(readWrittenNumber("1.234,5"), { unit: "", values: { ",": 1234.5 } });
  assert.deepEqual(readWrittenNumber("42"), { unit: "", values: { ".": 42, ",": 42 } });
  assert.deepEqual(readWrittenNumber("$5M"), { unit: "$M", values: { ".": 5, ",": 5 } });
  assert.deepEqual(readWrittenNumber("12 %"), { unit: "%", values: { ".": 12, ",": 12 } });
  assert.deepEqual(readWrittenNumber("%12"), { unit: "%", values: { ".": 12, ",": 12 } });
  assert.deepEqual(readWrittenNumber("−5"), { unit: "", values: { ".": -5, ",": -5 } });
  assert.deepEqual(readWrittenNumber("1e6"), { unit: "", values: { ".": 1e6, ",": 1e6 } });
  assert.deepEqual(readWrittenNumber("0.123"), { unit: "", values: { ".": 0.123 } });
  assert.deepEqual(readWrittenNumber(".5"), { unit: "", values: { ".": 0.5 } });
  assert.deepEqual(readWrittenNumber("10 km"), { unit: "km", values: { ".": 10, ",": 10 } });
  assert.deepEqual(readWrittenNumber("US$1,234.50"), { unit: "US$", values: { ".": 1234.5 } });
  assert.deepEqual(readWrittenNumber("\u200E١٢٣\u200F"), { unit: "", values: { ".": 123, ",": 123 } });
  assert.deepEqual(readWrittenNumber("۱۲٫۵"), { unit: "", values: { ".": 12.5, ",": 12.5 } });
  assert.deepEqual(readWrittenNumber("١٬٢٣٤"), { unit: "", values: { ".": 1234, ",": 1234 } });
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
  assert.deepEqual(readWrittenColumns([["850 MB", "1.2 GB"]], "."), [null]);
  assert.deepEqual(readWrittenColumns([["850 MB", "900 MB"]], "."), [{ unit: "MB", values: [850, 900] }]);
  assert.deepEqual(readWrittenColumns([["5", "n/a"]], "."), [null]);
  assert.deepEqual(readWrittenColumns([[]], "."), [null]);
});

test("reads the decimal mark of a locale and digits of any script", () => {
  assert.equal(decimalMarkOf("en"), ".");
  assert.equal(decimalMarkOf("de"), ",");
  assert.equal(decimalMarkOf("fa"), ",");
  assert.equal(asciiDigits("\u200E١٢\u200F"), "12");
  assert.equal(asciiDigits("१२"), "12");
});
