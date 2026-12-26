// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type DecimalMark = "." | ",";

export interface WrittenNumber {
  /** "" without one: "$5M" gives "$M", and "12 %" and "%12" give "%". */
  unit: string;
  /** The value under each decimal mark that the spelling allows. */
  values: Partial<Record<DecimalMark, number>>;
}

export interface WrittenColumn {
  unit: string;
  values: number[];
}

const MARKS: readonly DecimalMark[] = [".", ","];
const BIDI_CONTROL = /[\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g;
const DIGIT = /^\p{Nd}$/u;
const GROUP_SEPARATOR = /[.,'’ \u00A0\u2009\u202F]/;
const NUMBER_CHAR = /[\d.,'’ \u00A0\u2009\u202F]/;
const TRAILING_SPACE = /[ \u00A0\u2009\u202F]+$/;
const SEPARATOR_KIND: Record<string, string> = {
  ",": ",",
  ".": ".",
  "'": "'",
  "’": "'",
  " ": " ",
  "\u00A0": " ",
  "\u2009": " ",
  "\u202F": " ",
};
const CURRENCY_NAMES = new Set(["Rp", "kr", "Rs", "Rs.", "RM", "Fr.", "ریال"]);
const SUFFIX_START = /^(?:\p{L}|[%‰°′″]|\p{Sc}|\/\p{L})/u;
// The 2 or 3 of a square or cubic length unit, and the 2 of CO2, are part of the unit.
const UNIT_DIGITS = /(?<!\p{L})(?:[kcdm]?m|ft|yd|mi|in)[23]|(?<!\p{L})CO2/gu;
const REFUSED_SUFFIXES = new Set([
  "st",
  "nd",
  "rd",
  "th",
  "er",
  "e",
  "º",
  "ª",
  "am",
  "pm",
  "a.m.",
  "p.m.",
]);

let currencyCodes: Set<string> | undefined;

/** The value of a digit of any script: each script's digits run in tens from zero. */
function digitValue(digit: string): number {
  const code = digit.codePointAt(0) ?? 0;
  let start = code;
  while (start > 0 && DIGIT.test(String.fromCodePoint(start - 1))) start -= 1;
  return (code - start) % 10;
}

/** Digits of any script become 0 to 9, and bidi controls are dropped. */
export function asciiDigits(text: string): string {
  return text
    .replace(BIDI_CONTROL, "")
    .replace(/\p{Nd}/gu, (digit) => String(digitValue(digit)));
}

function isCurrencyCode(code: string): boolean {
  currencyCodes ??= new Set(Intl.supportedValuesOf("currency"));
  return currencyCodes.has(code);
}

/** A currency sign with up to three letters around it, a currency code, or a short name. */
function isPrefix(text: string): boolean {
  if (text === "" || text === "%") return true;
  if (/^\p{L}{0,3}\p{Sc}\p{L}{0,3}$/u.test(text)) return true;
  if (/^[A-Z]{3}$/.test(text) && isCurrencyCode(text)) return true;
  return CURRENCY_NAMES.has(text);
}

function isSuffix(text: string): boolean {
  if (text === "") return true;
  if (!SUFFIX_START.test(text) || /[+?]/.test(text)) return false;
  if (/\d/.test(text.replace(UNIT_DIGITS, ""))) return false;
  return !REFUSED_SUFFIXES.has(text.toLowerCase());
}

/** The digits of a spelling read with `mark` as its decimal mark, or null if no grouping fits. */
function digitsUnder(chunk: string, mark: DecimalMark): string | null {
  const at = chunk.indexOf(mark);
  if (at !== chunk.lastIndexOf(mark)) return null;
  const whole = at < 0 ? chunk : chunk.slice(0, at);
  const fraction = at < 0 ? "" : chunk.slice(at + 1);
  if (at >= 0 && !/^\d+$/.test(fraction)) return null;
  const kinds = new Set(
    [...whole].filter((char) => !/\d/.test(char)).map((char) => SEPARATOR_KIND[char]),
  );
  if (kinds.size > 1) return null;
  let digits = whole;
  if (kinds.size === 1) {
    const groups = whole.split(GROUP_SEPARATOR);
    const [first, ...rest] = groups;
    if (groups.some((group) => group === "") || first.length > 3 || first === "0") {
      return null;
    }
    const standard = rest.every((group) => group.length === 3);
    const indian =
      [...kinds][0] === "," &&
      groups.length >= 3 &&
      groups.slice(1, -1).every((group) => group.length === 2) &&
      groups[groups.length - 1].length === 3;
    if (!standard && !indian) return null;
    digits = groups.join("");
  }
  return at < 0 ? digits : `${digits || "0"}.${fraction}`;
}

/** The number that starts at `start`, with the text before it as its sign and prefix. */
function readFrom(text: string, start: number, arabic: boolean): WrittenNumber | null {
  let prefix = text.slice(0, start).replace(/[~≈]/g, "").trim();
  const signs: string[] = [];
  const leading = /^([+\-−])\s*/.exec(prefix);
  if (leading !== null) {
    signs.push(leading[1]);
    prefix = prefix.slice(leading[0].length);
  }
  const trailing = /\s*([+\-−])$/.exec(prefix);
  if (trailing !== null) {
    signs.push(trailing[1]);
    prefix = prefix.slice(0, trailing.index);
  }
  prefix = prefix.trim();
  if (signs.length > 1 || !isPrefix(prefix)) return null;

  let end = start;
  while (end < text.length && NUMBER_CHAR.test(text[end])) end += 1;
  const raw = text.slice(start, end);
  let tail = text.slice(end);
  let exponent: string | undefined;
  const power = /^[eE]([+\-−]?\d+)/.exec(tail);
  if (power !== null && /\d$/.test(raw)) {
    exponent = power[1].replace("−", "-");
    tail = tail.slice(power[0].length);
  }
  const chunk = raw.replace(TRAILING_SPACE, "");
  if (!/\d$/.test(chunk)) return null;
  const suffix = tail.replace(/\s+/g, " ").trim();
  if (!isSuffix(suffix)) return null;

  const negative = signs[0] === "-" || signs[0] === "−";
  const unit = (prefix + suffix).replace(/\uFFE5/g, "\u00A5");
  const values: Partial<Record<DecimalMark, number>> = {};
  for (const mark of MARKS) {
    const digits = digitsUnder(chunk, mark);
    if (digits === null) continue;
    const value = Number(exponent === undefined ? digits : `${digits}e${exponent}`);
    values[mark] = negative ? -value : value;
  }
  if (arabic) {
    const value = values["."];
    return value === undefined ? null : { unit, values: { ".": value, ",": value } };
  }
  return values["."] === undefined && values[","] === undefined ? null : { unit, values };
}

/** Reads a cell as exactly one number with its unit, or null. */
export function readWrittenNumber(text: string): WrittenNumber | null {
  const arabic = /[\u066B\u066C]/.test(text);
  const spelled = asciiDigits(text)
    .replace(/\u066A/g, "%")
    .replace(/\u066B/g, ".")
    .replace(/\u066C/g, ",")
    .trim();
  const first = spelled.search(/\d/);
  if (first < 0) return null;
  // A point before the digits can start the number (".5") or end a prefix ("Rs.").
  const starts = first > 0 && spelled[first - 1] === "." ? [first - 1, first] : [first];
  for (const start of starts) {
    const found = readFrom(spelled, start, arabic);
    if (found !== null) return found;
  }
  return null;
}

/** The marks that read every cell of a column. */
function fittingMarks(column: readonly (WrittenNumber | null)[]): DecimalMark[] {
  if (column.length === 0 || column.some((cell) => cell === null)) return [];
  return MARKS.filter((mark) => column.every((cell) => cell?.values[mark] !== undefined));
}

/** Reads whole columns of cells. A column with two marks left takes the mark the table's other columns agree on. */
export function readWrittenColumns(
  columns: readonly (readonly string[])[],
  fallback: DecimalMark,
): (WrittenColumn | null)[] {
  const cells = columns.map((column) => column.map((text) => readWrittenNumber(text)));
  const marks = cells.map((column) => fittingMarks(column));
  const votes = new Set(marks.filter((left) => left.length === 1).map((left) => left[0]));
  const settled = votes.size === 1 ? [...votes][0] : fallback;
  return cells.map((column, index) => {
    const numbers = column.filter((cell): cell is WrittenNumber => cell !== null);
    if (numbers.length === 0 || numbers.length !== column.length) return null;
    const unit = numbers[0].unit;
    if (numbers.some((number) => number.unit !== unit)) return null;
    const own = marks[index];
    if (own.length === 0) return null;
    const agree = numbers.every((number) => number.values["."] === number.values[","]);
    const mark = own.length === 1 || agree ? own[0] : settled;
    const values: number[] = [];
    for (const number of numbers) {
      const value = number.values[mark];
      if (value === undefined) return null;
      values.push(value);
    }
    return { unit, values };
  });
}

/** The decimal mark of a locale: a point, or else a comma. */
export function decimalMarkOf(locale: string): DecimalMark {
  let decimal: string | undefined;
  try {
    decimal = new Intl.NumberFormat(locale)
      .formatToParts(1.5)
      .find((part) => part.type === "decimal")?.value;
  } catch {
    return ".";
  }
  return decimal === undefined || decimal === "." ? "." : ",";
}
