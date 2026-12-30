// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LOCALES } from "../i18n/locale-tags.ts";
import { asciiDigits } from "./written-numbers.ts";

type Piece = { lit: string } | { re: string };

interface DigitPatterns {
  dates: RegExp[];
  decades: RegExp[];
}

const SAMPLE = Date.UTC(2026, 2, 15, 14, 30, 45);
const ERA_SAMPLE = Date.UTC(-43, 2, 15, 14, 30, 45);
const MONTHS = Array.from({ length: 12 }, (_, month) => Date.UTC(2026, month, 15, 14, 30, 45));
const WEEKDAYS = Array.from({ length: 7 }, (_, day) => Date.UTC(2026, 2, 15 + day, 14, 30, 45));
const HOURS = Array.from({ length: 24 }, (_, hour) => Date.UTC(2026, 2, 15, hour, 30, 45));
const ERAS = [ERA_SAMPLE, SAMPLE];

const FORMATS: Intl.DateTimeFormatOptions[] = [
  { dateStyle: "full" },
  { dateStyle: "long" },
  { dateStyle: "medium" },
  { dateStyle: "short" },
  { weekday: "long", day: "numeric", month: "long", year: "numeric" },
  { weekday: "short", day: "numeric", month: "short", year: "numeric" },
  { day: "numeric", month: "long", year: "numeric" },
  { day: "numeric", month: "long" },
  { day: "numeric", month: "short" },
  { day: "2-digit", month: "2-digit", year: "numeric" },
  { month: "long", year: "numeric" },
  { month: "short", year: "numeric" },
  { month: "numeric", year: "numeric" },
  { year: "numeric", era: "short" },
  { hour: "numeric", minute: "2-digit", hour12: true },
  { hour: "2-digit", minute: "2-digit", hour12: false },
  { hour: "numeric", minute: "2-digit", second: "2-digit", hour12: true },
  { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false },
  { hour: "numeric", hour12: true },
];

const MONTH_NAMES: Intl.DateTimeFormatOptions[] = [{ month: "long" }, { month: "short" }];

const numbersWith = (zero: string) => ({
  month: `(?:0${zero}[1-9]|1[0-2])`,
  day: `(?:0${zero}[1-9]|[12]\\d|3[01])`,
  hour: `(?:[01]${zero}\\d|2[0-4])`,
});
const NUMBERS = numbersWith("?");
const TWO_DIGITS = numbersWith("");

const DAY_ENDING = "(?:st|nd|rd|th|er|e|º|\\.º)?";
const ENGLISH_ERAS = ["(?<bce>\\d{1,4})\\s+BCE", "(?<ce>\\d{1,4})\\s+CE", "AD\\s+(?<ce>\\d{1,4})"];

const UNITS = ["year", "month", "day", "hour", "minute", "second"];
const captured = (unit: string, re: string) => `(?<${unit}>${re})`;
const monthNumbers = new Map<string, number>();

const DIGITS = ["1", "2", "3", "4"];
const ROMAN = ["I", "II", "III", "IV"];
const CHINESE = ["一", "二", "三", "四"];

const QUARTERS: [string, string[]][] = [
  ["Q{q}", DIGITS], ["{q} quarter", ["first", "second", "third", "fourth", "1st", "2nd", "3rd", "4th"]],
  ["{q}. Quartal", DIGITS], ["T{q}", DIGITS],
  ["{q} trimestre", ["1er", "2e", "3e", "4e", "1.er", "2.º", "3.er", "4.º"]],
  ["{q} trimestre", ["1º", "2º", "3º", "4º"]], ["K{q}", DIGITS], ["{q} kwartaal", ["1e", "2e", "3e", "4e"]],
  ["kvartal {q}", DIGITS], ["{q} kw.", ROMAN], ["{q}. kwartał", DIGITS], ["{q}. čtvrtletí", DIGITS],
  ["{q}-й квартал", DIGITS], ["{q} квартал", ROMAN], ["{q}. çeyrek", DIGITS], ["kuartal {q}", DIGITS],
  ["triwulan {q}", ROMAN], ["quý {q}", [...DIGITS, ...ROMAN]], ["ไตรมาส {q}", DIGITS],
  ["{q}", ["पहली तिमाही", "दूसरी तिमाही", "तीसरी तिमाही", "चौथी तिमाही"]],
  ["{q}", ["الربع الأول", "الربع الثاني", "الربع الثالث", "الربع الرابع"]],
  ["{q}", ["سه‌ماهه اول", "سه‌ماهه دوم", "سه‌ماهه سوم", "سه‌ماهه چهارم"]], ["רבעון {q}", DIGITS],
  ["第{q}四半期", DIGITS], ["{q}분기", DIGITS], ["第{q}季度", CHINESE], ["第{q}季", CHINESE],
];

const DECADES = [
  "{y}s", "{y}er", "{y}er Jahre", "années {y}", "años {y}", "década de {y}", "anni {y}", "anos {y}", "jaren {y}",
  "{y}-talet", "lata {y}", "{yy}. léta", "{y}-е", "{y}-ті", "{y}'lar", "{y}-an", "thập niên {y}", "ทศวรรษ {y}",
  "{y} का दशक", "عقد {y}", "دهه {y}", "שנות ה-{yy}", "שנות ה-{y}", "{y}年代", "{y}년대",
];

const YEAR = `${captured("year", "\\d{4}")}(?:年|년)?`;

const SEPARATOR = new RegExp(
  "\\s*(?:[–—\\-~〜～至]|(?<![\\p{L}\\p{M}])(?:to|bis|à|au|a|al|até|tot|till|do|až|до|по|đến|sampai|hingga)(?![\\p{L}\\p{M}]))\\s*",
  "giu",
);

let namePatterns: RegExp[] | undefined;
let digitPatterns: DigitPatterns | undefined;

function normalize(text: string): string {
  return asciiDigits(text).replace(/[\u200C\u200D]/g, "");
}

function clean(text: string): string {
  return normalize(text).replace(/\s+/g, " ").trim();
}

function trimmed(text: string): string {
  return clean(text).replace(/[\s.,:]+$/, "");
}

const literalSource = (text: string) =>
  normalize(text)
    .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    .replace(/\s+/g, "\\s+")
    .replace(/['’]/g, "['’]");
const withoutDot = (name: string) => clean(name).replace(/\.$/, "");
const nameSource = (name: string) => `${literalSource(withoutDot(name))}\\.?`;

function alternation(texts: string[]): string {
  const longest = [...new Set(texts)].sort((a, b) => b.length - a.length);
  return `(?:${longest.map(nameSource).join("|")})`;
}

const isDigits = (value: string) => /^\d+$/.test(normalize(value));

function digitTemplate(value: string, numeric: string): string {
  return normalize(value)
    .split(/(\d+)/)
    .map((part) => (/^\d+$/.test(part) ? numeric : literalSource(part)))
    .join("");
}

function namesOf(format: Intl.DateTimeFormat, type: string, dates: number[]): string[] {
  return dates.flatMap((date) =>
    format
      .formatToParts(date)
      .filter((part) => part.type === type && clean(part.value) !== "")
      .map((part) => clean(part.value)),
  );
}

function monthsOf(format: Intl.DateTimeFormat): string[] {
  const names = namesOf(format, "month", MONTHS);
  const { calendar } = format.resolvedOptions();
  const first = calendar === "persian" ? 10 : 1;
  for (const [at, name] of names.entries()) {
    monthNumbers.set(withoutDot(name).toLowerCase(), ((first - 1 + at) % 12) + 1);
  }
  return names;
}

function tidy(pieces: Piece[]): Piece[] {
  const list = pieces.map((piece): Piece => ("lit" in piece ? { lit: normalize(piece.lit) } : piece));
  const isBlank = (piece: Piece | undefined) => piece !== undefined && "lit" in piece && /^[\s.,:]*$/.test(piece.lit);
  while (isBlank(list.at(-1))) list.pop();
  while (isBlank(list[0])) list.shift();
  return list.map((piece, at) => {
    if (!("lit" in piece)) return piece;
    const lit = at === 0 ? piece.lit.replace(/^[\s.,:]+/, "") : piece.lit;
    return { lit: at === list.length - 1 ? lit.replace(/[\s.,:]+$/, "") : lit };
  });
}

function datePattern(locale: string, options: Intl.DateTimeFormatOptions): string | null {
  const format = new Intl.DateTimeFormat(locale, { ...options, timeZone: "UTC" });
  const era = options.era !== undefined;
  const sample = format.formatToParts(era ? ERA_SAMPLE : SAMPLE);
  const has = (type: string) => sample.some((part) => part.type === type);
  const numeric = sample.every(
    (part) => (part.type !== "month" && part.type !== "weekday") || isDigits(part.value),
  );
  const shortYear = sample.some((part) => part.type === "year" && /^\d{2}$/.test(normalize(part.value)));
  const dotted = /^\d+(?:\.\d+)+$/.test(trimmed(sample.map((part) => part.value).join("")));
  const numbers = dotted && (shortYear || !has("year")) ? TWO_DIGITS : NUMBERS;
  const year = dotted && !has("day") ? "(?:1[89]|20)\\d{2}" : "\\d{4}";
  const words = (type: string, dates: number[], fallback: string) => {
    const names = type === "month" ? monthsOf(format) : namesOf(format, type, dates);
    return names.length > 0 ? alternation(names) : literalSource(fallback);
  };
  const pieces = sample.map(({ type, value }): Piece => {
    const digits = (re: string) => ({ re: digitTemplate(value, re) });
    switch (type) {
      case "month":
        return { re: captured("month", isDigits(value) ? numbers.month : words(type, MONTHS, value)) };
      case "weekday":
        return { re: words(type, WEEKDAYS, value) };
      case "day":
        return digits(captured("day", numbers.day) + (numeric ? "" : DAY_ENDING));
      case "hour":
        return digits(captured("hour", numbers.hour));
      case "minute":
      case "second":
        return digits(captured(type, "[0-5]\\d"));
      case "year":
        return digits(captured("year", era ? "\\d{1,4}" : shortYear ? "\\d{2}" : year));
      case "dayPeriod":
        return { re: captured("other", words(type, HOURS, value)) };
      case "era":
        return { re: captured("other", words(type, ERAS, value)) };
      default:
        return { lit: value };
    }
  });
  const body = tidy(pieces)
    .map((piece) => ("lit" in piece ? literalSource(piece.lit) : piece.re))
    .join("");
  return body === "" ? null : body;
}

const CALENDARS: Record<string, string[]> = {
  en: ["en", "en-GB"],
  ar: ["ar-u-ca-gregory"],
  fa: ["fa", "fa-u-ca-gregory"],
  th: ["th", "th-u-ca-gregory"],
};

const regExpFor = (body: string) => new RegExp(`^\\s*${body}\\s*$`, "iu");

const decadeRegExp = (template: string) =>
  regExpFor(
    template
      .split(/(\{yy?\})/)
      .map((part) => (/^\{yy?\}$/.test(part) ? captured("year", part === "{y}" ? "\\d{4}" : "\\d{2}") : literalSource(part)))
      .join(""),
  );

function formatBodies(formats: readonly Intl.DateTimeFormatOptions[]): string[] {
  return Object.keys(LOCALES)
    .flatMap((tag) => CALENDARS[tag] ?? [tag])
    .flatMap((locale) =>
      formats.flatMap((options) => {
        try {
          return datePattern(locale, options) ?? [];
        } catch {
          return [];
        }
      }),
    );
}

function quarterBodies(): string[] {
  return QUARTERS.map(([template, values]) => {
    const quarters = values.map((value) => template.replace("{q}", value));
    for (const [at, quarter] of quarters.entries()) {
      monthNumbers.set(withoutDot(quarter).toLowerCase(), (at % 4) * 3 + 1);
    }
    return captured("month", alternation(quarters));
  });
}

function names(): RegExp[] {
  namePatterns ??= [...new Set([...formatBodies(MONTH_NAMES), ...quarterBodies()])].map(regExpFor);
  return namePatterns;
}

function withDigits(): DigitPatterns {
  digitPatterns ??= {
    dates: [
      ...new Set([
        ...formatBodies([...MONTH_NAMES, ...FORMATS]),
        ...ENGLISH_ERAS,
        ...quarterBodies().flatMap((plain) => [plain, `${YEAR}\\s*${plain}`, `${plain}\\s*${YEAR}`]),
      ]),
    ].map(regExpFor),
    decades: DECADES.map(decadeRegExp),
  };
  return digitPatterns;
}

function matchesWrittenDate(text: string): boolean {
  if (text === "") return false;
  if (!/\d/.test(text)) return names().some((re) => re.test(text));
  const { dates, decades } = withDigits();
  if (dates.some((re) => re.test(text))) return true;
  return decades.some((re) => {
    const match = re.exec(text);
    return match !== null && Number(match.groups?.year) % 10 === 0;
  });
}

const ISO_DATE = /^(?<year>\d{4})-(?<month>0[1-9]|1[0-2])(?:-(?<day>0[1-9]|[12]\d|3[01]))?$/;
const CLOCKS = [
  /^(?<hour>[01]?\d|2[0-3])h(?<minute>[0-5]\d)$/i,
  /^(?<hour>[01]?\d|2[0-3])\.(?<minute>[0-5]\d)\s*Uhr$/i,
];

function isSingle(text: string, thai: boolean): boolean {
  if (/^\d{4}$/.test(text)) {
    const year = Number(text);
    return (year >= 1000 && year <= 2100) || (thai && year >= 2400 && year <= 2700);
  }
  return ISO_DATE.test(text) || CLOCKS.some((clock) => clock.test(text)) || matchesWrittenDate(text);
}

function isPair(left: string, right: string, thai: boolean): boolean {
  if (/^(?:0?[1-9]|[12]\d|3[01])$/.test(left)) return !/^\d+$/.test(right) && isSingle(right, thai);
  if (!isSingle(left, thai)) return false;
  const shortened = /^\d{4}$/.test(left) ? /^(?:\d{2}|\d{1,2}[.,]?\s*\d{4})$/ : /^\d{1,2}[.,]?\s*\d{4}$/;
  return isSingle(right, thai) || shortened.test(right);
}

export function isWrittenDate(text: string): boolean {
  if (text.length > 60) return false;
  const thai = /[\u0E50-\u0E59]/.test(text);
  const whole = trimmed(text);
  if (isSingle(whole, thai)) return true;
  return Array.from(whole.matchAll(SEPARATOR)).some(({ index, 0: separator }) =>
    isPair(trimmed(whole.slice(0, index)), trimmed(whole.slice(index + separator.length)), thai),
  );
}

const YEAR_ALONE = regExpFor(captured("year", "\\d{4}"));

function timeIn(pattern: RegExp, text: string): number | null {
  const groups = pattern.exec(text)?.groups;
  if (!groups || groups.other || groups.year?.length === 2) return null;
  if (groups.bce) return -Number(groups.bce);
  if (groups.ce) return Number(groups.ce);
  return UNITS.reduce((time, unit) => {
    const value = groups[unit] ?? "0";
    return time * 100 + (/^\d+$/.test(value) ? Number(value) : (monthNumbers.get(withoutDot(value).toLowerCase()) ?? 0));
  }, 0);
}

function readings(texts: string[]): number[][] {
  const { dates, decades } = withDigits();
  return [YEAR_ALONE, ISO_DATE, ...CLOCKS, ...dates, ...decades].flatMap((pattern) => {
    const times: number[] = [];
    for (const text of texts) {
      const time = timeIn(pattern, text);
      if (time === null) return [];
      times.push(time);
    }
    return [times];
  });
}

export function isYearOrDecade(text: string): boolean {
  const whole = trimmed(text);
  if (/^(?:\d{4}|\d{1,4} CE)$/.test(whole)) return true;
  return /\d{4}/.test(whole) && withDigits().decades.some((decade) => decade.test(whole));
}

export function datePositions(texts: string[]): number[] | null {
  const starts = texts.map((text) => {
    const whole = trimmed(text);
    const [separator] = isSingle(whole, false) ? [] : whole.matchAll(SEPARATOR);
    return separator ? trimmed(whole.slice(0, separator.index)) : whole;
  });
  let positions: number[] | null = null;
  for (const times of readings(starts)) {
    const rank = new Map([...times].sort((a, b) => a - b).map((time, i) => [time, i]));
    if (rank.size !== times.length) return null;
    const order = times.map((time) => rank.get(time)!);
    // Day-first and month-first can both parse but disagree about the trend.
    if (positions && order.some((at, row) => at !== positions?.[row])) return null;
    positions = order;
  }
  return positions;
}

export function isYearNumber(value: number, locale: string): boolean {
  const [language] = locale.split("-");
  const isIn = (from: number, to: number) => value >= from && value <= to;
  return (
    Number.isInteger(value) &&
    (isIn(1800, 2100) || (language === "fa" && isIn(1300, 1500)) || (language === "th" && isIn(2400, 2700)))
  );
}
