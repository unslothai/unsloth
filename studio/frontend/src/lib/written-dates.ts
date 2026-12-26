// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LOCALES } from "../i18n/locale-tags.ts";
import { asciiDigits } from "./written-numbers.ts";

type Piece = { lit: string } | { re: string };

interface DigitPatterns {
  dates: RegExp[];
  /** Decades: the first capture is the year, which must end in 0. */
  decades: RegExp[];
}

const SAMPLE = Date.UTC(2026, 2, 15, 14, 30, 45);
const ERA_SAMPLE = Date.UTC(-43, 2, 15, 14, 30, 45);
const MONTHS = Array.from({ length: 12 }, (_, month) => Date.UTC(2026, month, 15, 14, 30, 45));
const WEEKDAYS = Array.from({ length: 7 }, (_, day) => Date.UTC(2026, 2, 15 + day, 14, 30, 45));
const HOURS = Array.from({ length: 24 }, (_, hour) => Date.UTC(2026, 2, 15, hour, 30, 45));
const ERAS = [ERA_SAMPLE, SAMPLE];

// Formats that show a date or a clock time with names or with numbers and a year.
// A year alone and numbers without a year are left out, so that "26" or "10/20" is not a date.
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

// What Intl never writes itself: the first of a month with its ending, and two English eras.
const DAY_ENDING = "(?:st|nd|rd|th|er|e|º|\\.º)?";
const ENGLISH_ERAS = ["\\d{1,4}\\s+B?CE", "AD\\s+\\d{1,4}"];

/** What the patterns capture, from the largest on. */
const UNITS = ["year", "month", "day", "hour", "minute", "second"];
const captured = (unit: string, re: string) => `(?<${unit}>${re})`;
/** Names of months and quarters, with the month that each is or begins with. */
const monthNumbers = new Map<string, number>();

const DIGITS = ["1", "2", "3", "4"];
const ROMAN = ["I", "II", "III", "IV"];
const CHINESE = ["一", "二", "三", "四"];

// Quarter spellings: the template holds {q}, and each value fills it in.
const QUARTERS: [string, string[]][] = [
  ["Q{q}", DIGITS],
  ["{q} quarter", ["first", "second", "third", "fourth", "1st", "2nd", "3rd", "4th"]],
  ["{q}. Quartal", DIGITS],
  ["T{q}", DIGITS],
  ["{q} trimestre", ["1er", "2e", "3e", "4e", "1.er", "2.º", "3.er", "4.º"]],
  ["{q} trimestre", ["1º", "2º", "3º", "4º"]],
  ["K{q}", DIGITS],
  ["{q} kwartaal", ["1e", "2e", "3e", "4e"]],
  ["kvartal {q}", DIGITS],
  ["{q} kw.", ROMAN],
  ["{q}. kwartał", DIGITS],
  ["{q}. čtvrtletí", DIGITS],
  ["{q}-й квартал", DIGITS],
  ["{q} квартал", ROMAN],
  ["{q}. çeyrek", DIGITS],
  ["kuartal {q}", DIGITS],
  ["triwulan {q}", ROMAN],
  ["quý {q}", [...DIGITS, ...ROMAN]],
  ["ไตรมาส {q}", DIGITS],
  ["{q}", ["पहली तिमाही", "दूसरी तिमाही", "तीसरी तिमाही", "चौथी तिमाही"]],
  ["{q}", ["الربع الأول", "الربع الثاني", "الربع الثالث", "الربع الرابع"]],
  ["{q}", ["سه‌ماهه اول", "سه‌ماهه دوم", "سه‌ماهه سوم", "سه‌ماهه چهارم"]],
  ["רבעון {q}", DIGITS],
  ["第{q}四半期", DIGITS],
  ["{q}분기", DIGITS],
  ["第{q}季度", CHINESE],
  ["第{q}季", CHINESE],
];

// Decade spellings: {y} is a four-digit year and {yy} the last two digits of it.
const DECADES = [
  "{y}s",
  "{y}er",
  "{y}er Jahre",
  "années {y}",
  "años {y}",
  "década de {y}",
  "anni {y}",
  "anos {y}",
  "jaren {y}",
  "{y}-talet",
  "lata {y}",
  "{yy}. léta",
  "{y}-е",
  "{y}-ті",
  "{y}'lar",
  "{y}-an",
  "thập niên {y}",
  "ทศวรรษ {y}",
  "{y} का दशक",
  "عقد {y}",
  "دهه {y}",
  "שנות ה-{yy}",
  "שנות ה-{y}",
  "{y}年代",
  "{y}년대",
];

// A year may be followed or preceded by a quarter, with a Chinese or Korean year particle.
const YEAR = `${captured("year", "\\d{4}")}(?:年|년)?`;

// Between the start and the end of a range: a dash, a tilde, 至, or a word that means "to".
const SEPARATOR = new RegExp(
  "\\s*(?:[–—\\-~〜～至]|(?<![\\p{L}\\p{M}])(?:to|bis|à|au|a|al|até|tot|till|do|až|до|по|đến|sampai|hingga)(?![\\p{L}\\p{M}]))\\s*",
  "giu",
);

// Made on first use, and apart: a list without dates in it often needs only the names.
let namePatterns: RegExp[] | undefined;
let digitPatterns: DigitPatterns | undefined;

/** Removes the bidi marks and the joiners that some scripts put inside words. */
function normalize(text: string): string {
  return asciiDigits(text).replace(/[\u200C\u200D]/g, "");
}

function clean(text: string): string {
  return normalize(text).replace(/\s+/g, " ").trim();
}

/** Text as a user writes it at the end of a sentence: no trailing colon, dot or comma. */
function trimmed(text: string): string {
  return clean(text).replace(/[\s.,:]+$/, "");
}

function literalSource(text: string): string {
  const value = normalize(text);
  const body = value
    .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    .replace(/\s+/g, "\\s+")
    .replace(/['’]/g, "['’]");
  return body;
}

const withoutDot = (name: string) => clean(name).replace(/\.$/, "");

function nameSource(name: string): string {
  return `${literalSource(withoutDot(name))}\\.?`;
}

function alternation(texts: string[], render: (text: string) => string): string {
  const longest = [...new Set(texts)].sort((a, b) => b.length - a.length);
  return `(?:${longest.map(render).join("|")})`;
}

function named(names: string[], fallback: string): string {
  return names.length > 0 ? alternation(names, nameSource) : literalSource(fallback);
}

function isDigits(value: string): boolean {
  return /^\d+$/.test(normalize(value));
}

/** A value with digits in it, such as a Japanese day with its particle, keeps the particle. */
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

/** The names of the months, each noted with its number. The older calendar of fa doesn't begin in January. */
function monthsOf(format: Intl.DateTimeFormat): string[] {
  const names = namesOf(format, "month", MONTHS);
  const { calendar } = format.resolvedOptions();
  const first = calendar === "persian" ? 10 : 1;
  for (const [at, name] of names.entries()) {
    monthNumbers.set(withoutDot(name).toLowerCase(), ((first - 1 + at) % 12) + 1);
  }
  return names;
}

/** Drops the blanks and punctuation at either end of a pattern. */
function tidy(pieces: Piece[]): Piece[] {
  const list = pieces.map((piece): Piece => ("lit" in piece ? { lit: normalize(piece.lit) } : piece));
  while (list.length > 0) {
    const last = list[list.length - 1];
    if (!("lit" in last)) break;
    const text = last.lit.replace(/[\s.,:]+$/, "");
    if (text !== "") {
      list[list.length - 1] = { lit: text };
      break;
    }
    list.pop();
  }
  while (list.length > 0) {
    const first = list[0];
    if (!("lit" in first)) break;
    const text = first.lit.replace(/^[\s.,:]+/, "");
    if (text !== "") {
      list[0] = { lit: text };
      break;
    }
    list.shift();
  }
  return list;
}

/** The pattern of one format in one calendar, or null when it has no parts. */
function datePattern(locale: string, options: Intl.DateTimeFormatOptions): string | null {
  const format = new Intl.DateTimeFormat(locale, { ...options, timeZone: "UTC" });
  const era = options.era !== undefined;
  const sample = format.formatToParts(era ? ERA_SAMPLE : SAMPLE);
  const has = (type: string) => sample.some((part) => part.type === type);
  const numeric = sample.every(
    (part) => (part.type !== "month" && part.type !== "weekday") || isDigits(part.value),
  );
  const shortYear = sample.some((part) => part.type === "year" && /^\d{2}$/.test(normalize(part.value)));
  // "3.11" and "2.1.0" are numbers and versions in most tables, so with dots alone every digit counts.
  const dotted = /^\d+(?:\.\d+)+$/.test(trimmed(sample.map((part) => part.value).join("")));
  const numbers = dotted && (shortYear || !has("year")) ? TWO_DIGITS : NUMBERS;
  const year = dotted && !has("day") ? "(?:1[89]|20)\\d{2}" : "\\d{4}";
  const pieces = sample.map((part): Piece => {
    switch (part.type) {
      case "month":
        return {
          re: captured("month", isDigits(part.value) ? numbers.month : named(monthsOf(format), part.value)),
        };
      case "weekday":
        return { re: named(namesOf(format, "weekday", WEEKDAYS), part.value) };
      case "day":
        return { re: digitTemplate(part.value, captured("day", numbers.day) + (numeric ? "" : DAY_ENDING)) };
      case "hour":
        return { re: digitTemplate(part.value, captured("hour", numbers.hour)) };
      case "minute":
      case "second":
        return { re: digitTemplate(part.value, captured(part.type, "[0-5]\\d")) };
      case "year":
        return { re: digitTemplate(part.value, captured("year", era ? "\\d{1,4}" : shortYear ? "\\d{2}" : year)) };
      case "dayPeriod":
        return { re: captured("other", named(namesOf(format, "dayPeriod", HOURS), part.value)) };
      case "era":
        return { re: captured("other", named(namesOf(format, "era", ERAS), part.value)) };
      default:
        return { lit: part.value };
    }
  });
  const body = tidy(pieces)
    .map((piece) => ("lit" in piece ? literalSource(piece.lit) : piece.re))
    .join("");
  return body === "" ? null : body;
}

/** Each app language is read in its own calendar, and fa and th also in the Gregorian one. */
function calendarsOf(tag: string): string[] {
  if (tag === "en") return ["en", "en-GB"];
  if (tag === "ar") return ["ar-u-ca-gregory"];
  if (tag === "fa" || tag === "th") return [tag, `${tag}-u-ca-gregory`];
  return [tag];
}

function regExpFor(body: string): RegExp {
  return new RegExp(`^\\s*${body}\\s*$`, "iu");
}

function decadeRegExp(template: string): RegExp {
  const source = template
    .split(/(\{yy\}|\{y\})/)
    .map((part) => {
      if (part === "{y}") return captured("year", "\\d{4}");
      if (part === "{yy}") return captured("year", "\\d{2}");
      return literalSource(part);
    })
    .join("");
  return regExpFor(source);
}

/** These formats in every language of the app. */
function formatBodies(formats: readonly Intl.DateTimeFormatOptions[]): string[] {
  return Object.keys(LOCALES)
    .flatMap(calendarsOf)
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
    return captured("month", alternation(quarters, nameSource));
  });
}

/** For a text without digits: names of months and quarters. */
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

/** One date, clock time or year, without a range. */
function isSingle(text: string, thai: boolean): boolean {
  if (/^\d{4}$/.test(text)) {
    const year = Number(text);
    return (year >= 1000 && year <= 2100) || (thai && year >= 2400 && year <= 2700);
  }
  if (/^\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?$/.test(text)) return true;
  if (/^(?:[01]?\d|2[0-3])h[0-5]\d$/i.test(text)) return true;
  if (/^(?:[01]?\d|2[0-3])\.[0-5]\d\s*Uhr$/i.test(text)) return true;
  return matchesWrittenDate(text);
}

/** Two halves of a range. The start may be shortened: a bare day or hour, or a bare two-digit year. */
function checkPair(left: string, right: string, thai: boolean): boolean {
  if (left === "" || right === "") return false;
  if (isSingle(left, thai) && isSingle(right, thai)) return true;
  if (/^\d{1,2}$/.test(left) && Number(left) >= 1 && Number(left) <= 31) {
    if (!/^\d+$/.test(right) && isSingle(right, thai)) return true;
  }
  if (isSingle(left, thai) && /^\d{1,2}[.,]?\s*\d{4}$/.test(right)) return true;
  return /^\d{4}$/.test(left) && isSingle(left, thai) && /^\d{2}$/.test(right);
}

/** Whether a cell holds one date, clock time or year, or a range of two of them, in any app language. */
export function isWrittenDate(text: string): boolean {
  if (text.length > 60) return false;
  const thai = /[\u0E50-\u0E59]/.test(text);
  const whole = trimmed(text);
  if (whole === "") return false;
  if (isSingle(whole, thai)) return true;
  for (const separator of whole.matchAll(SEPARATOR)) {
    const at = separator.index ?? 0;
    const left = trimmed(whole.slice(0, at));
    const right = trimmed(whole.slice(at + separator[0].length));
    if (checkPair(left, right, thai)) return true;
  }
  return false;
}

const YEAR_ALONE = regExpFor(captured("year", "\\d{4}"));

/** When a date in this pattern was, as a number that grows with time. Null if the pattern doesn't say. */
function timeIn(pattern: RegExp, text: string): number | null {
  const groups = pattern.exec(text)?.groups;
  if (!groups || groups.other) return null;
  return UNITS.reduce((time, unit) => {
    const value = groups[unit] ?? "0";
    return time * 100 + (/^\d+$/.test(value) ? Number(value) : (monthNumbers.get(withoutDot(value).toLowerCase()) ?? 0));
  }, 0);
}

/** Each way to read all of these texts in one pattern, as their times. */
function readings(texts: string[]): number[][] {
  const { dates, decades } = withDigits();
  return [YEAR_ALONE, ...dates, ...decades].flatMap((pattern) => {
    const times: number[] = [];
    for (const text of texts) {
      const time = timeIn(pattern, text);
      if (time === null) return [];
      times.push(time);
    }
    return [times];
  });
}

/** Whether these dates run from the newest to the oldest, however "3/4" is read. */
export function runsBackwards(texts: string[]): boolean {
  const ends = texts.map((text) => {
    const whole = trimmed(text);
    const [separator] = isSingle(whole, false) ? [] : whole.matchAll(SEPARATOR);
    if (!separator) return [whole, whole];
    return [whole.slice(0, separator.index), whole.slice(separator.index + separator[0].length)].map(trimmed);
  });
  // The start of "15–17 March" doesn't say when it was.
  const [found = []] = [0, 1].map((end) => readings(ends.map((both) => both[end]))).filter((all) => all.length > 0);
  return (
    found.length > 0 &&
    found.every((times) => {
      // "December, January" can go on in the next year.
      const known = texts.length > 2 || times.every((time) => time >= 100 ** (UNITS.length - 1));
      return known && times.slice(1).every((time, before) => time < times[before]);
    })
  );
}

/** Whether a number can be a year in the language: 1800 to 2100, and the older calendars of fa and th. */
export function isYearNumber(value: number, locale: string): boolean {
  if (!Number.isInteger(value)) return false;
  const [language = ""] = locale.split("-");
  if (value >= 1800 && value <= 2100) return true;
  if (language === "fa" && value >= 1300 && value <= 1500) return true;
  return language === "th" && value >= 2400 && value <= 2700;
}
