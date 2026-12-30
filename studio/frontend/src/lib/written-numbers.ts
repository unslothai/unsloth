// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type DecimalMark = "." | ",";

interface WrittenNumber {
  unit: string;
  values: Partial<Record<DecimalMark, number>>;
}

interface WrittenColumn {
  unit: string;
  values: number[];
}

const MARKS: readonly DecimalMark[] = [".", ","];
const BIDI_CONTROL = /[\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g;
const DIGIT = /^\p{Nd}$/u;
const GROUP_SEPARATOR = /[.,'’ \u00A0\u2009\u202F]/;
const NUMBER_CHARS = /^[\d.,'’ \u00A0\u2009\u202F]*/;
const TRAILING_SPACE = /[ \u00A0\u2009\u202F]+$/;
const separatorKind = (char: string) => (/\s/.test(char) ? " " : char === "’" ? "'" : char);
const CURRENCY_NAMES = new Set(["Rp", "kr", "Rs", "Rs.", "RM", "Fr.", "ریال"]);
const SUFFIX_START = /^(?:\p{L}|[%‰°′″]|\p{Sc}|\/\p{L})/u;
const UNIT_DIGITS = /(?<!\p{L})(?:[kcdm]?m|ft|yd|mi|in)[23]|(?<!\p{L})CO2/gu;
const REFUSED_SUFFIXES = new Set([
  "st", "nd", "rd", "th", "er", "e", "º", "ª", "am", "pm", "a.m.", "p.m.",
]);

let currencyCodes: Set<string> | undefined;

function digitValue(digit: string): number {
  const code = digit.codePointAt(0) ?? 0;
  let start = code;
  while (start > 0 && DIGIT.test(String.fromCodePoint(start - 1))) start -= 1;
  return (code - start) % 10;
}

export function asciiDigits(text: string): string {
  return text
    .replace(BIDI_CONTROL, "")
    .replace(/\p{Nd}/gu, (digit) => String(digitValue(digit)));
}

function isPrefix(text: string): boolean {
  if (text === "" || text === "%") return true;
  if (/^\p{L}{0,3}\p{Sc}\p{L}{0,3}$/u.test(text)) return true;
  currencyCodes ??= new Set(Intl.supportedValuesOf("currency"));
  return currencyCodes.has(text) || CURRENCY_NAMES.has(text);
}

function isSuffix(text: string): boolean {
  if (text === "") return true;
  if (!SUFFIX_START.test(text) || /[+?]/.test(text)) return false;
  if (/\d/.test(text.replace(UNIT_DIGITS, ""))) return false;
  return !REFUSED_SUFFIXES.has(text.toLowerCase());
}

function digitsUnder(chunk: string, mark: DecimalMark): string | null {
  const at = chunk.indexOf(mark);
  if (at !== chunk.lastIndexOf(mark)) return null;
  const whole = at < 0 ? chunk : chunk.slice(0, at);
  const fraction = at < 0 ? "" : chunk.slice(at + 1);
  if (at >= 0 && !/^\d+$/.test(fraction)) return null;
  const kinds = new Set(whole.replace(/\d/g, "").split("").map(separatorKind));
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

function readFrom(text: string, start: number, arabic: boolean): WrittenNumber | null {
  let prefix = text.slice(0, start).replace(/[~≈]/g, "").trim();
  const signs: string[] = [];
  prefix = prefix
    .replace(/^([+\-−])\s*|\s*([+\-−])$/g, (_, leading, trailing) => {
      signs.push(leading ?? trailing);
      return "";
    })
    .trim();
  if (signs.length > 1 || !isPrefix(prefix)) return null;
  const [raw = ""] = NUMBER_CHARS.exec(text.slice(start)) ?? [];
  let tail = text.slice(start + raw.length);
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

  const negative = signs.length > 0 && signs[0] !== "+";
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

export function readWrittenNumber(text: string): WrittenNumber | null {
  const arabic = /[\u066B\u066C]/.test(text);
  const spelled = asciiDigits(text)
    .replace(/\u066A/g, "%")
    .replace(/\u066B/g, ".")
    .replace(/\u066C/g, ",")
    .trim();
  const first = spelled.search(/\d/);
  if (first < 0) return null;
  const starts = first > 0 && spelled[first - 1] === "." ? [first - 1, first] : [first];
  for (const start of starts) {
    const found = readFrom(spelled, start, arabic);
    if (found !== null) return found;
  }
  return null;
}

function fittingMarks(column: readonly (WrittenNumber | null)[]): DecimalMark[] {
  if (column.length === 0 || column.some((cell) => cell === null)) return [];
  return MARKS.filter((mark) => column.every((cell) => cell?.values[mark] !== undefined));
}

// "1,250" beside "980" is a thousand: as 1.25 it would hardly be seen next to it. Only thousands are found
// this way, since real counts can lie as far apart as 1,250 and 8. With a point only prices are, as "2.125"
// beside "64" is mostly a measured value.
function markOfThousands(column: readonly (WrittenNumber | null)[]): DecimalMark | undefined {
  if (fittingMarks(column).length < 2) return undefined;
  const [first, second] = MARKS.map((mark) => {
    const sizes = column.map((cell) => Math.abs(cell?.values[mark] ?? 0)).filter((size) => size > 0);
    const top = Math.max(0, ...sizes);
    return { mark, top, spread: top / Math.min(top, ...sizes) };
  }).sort((a, b) => b.top - a.top);
  const certain = first.mark === "." || /\p{Sc}/u.test(column[0]?.unit ?? "");
  return certain && first.spread * 2 < second.spread ? first.mark : undefined;
}

export function settledMark(
  columns: readonly (readonly (WrittenNumber | null)[])[],
  fallback: DecimalMark,
): DecimalMark {
  const agreed = (votes: DecimalMark[]) => (new Set(votes).size === 1 ? votes[0] : undefined);
  return (
    agreed(columns.map(fittingMarks).filter((left) => left.length === 1).flat()) ??
    agreed(columns.flatMap((column) => markOfThousands(column) ?? [])) ??
    fallback
  );
}

export function readWrittenColumns(
  columns: readonly (readonly string[])[],
  fallback: DecimalMark,
): (WrittenColumn | null)[] {
  const cells = columns.map((column) => column.map((text) => readWrittenNumber(text)));
  const marks = cells.map((column) => fittingMarks(column));
  const settled = settledMark(cells, fallback);
  return cells.map((column, index) => {
    const own = marks[index];
    const unit = column[0]?.unit;
    if (unit === undefined || own.length === 0 || column.some((cell) => cell?.unit !== unit)) return null;
    const agree = column.every((cell) => cell?.values["."] === cell?.values[","]);
    const mark = own.length === 1 || agree ? own[0] : settled;
    return { unit, values: column.map((cell) => cell?.values[mark] as number) };
  });
}

export function decimalMarkOf(locale: string): DecimalMark {
  try {
    const parts = new Intl.NumberFormat(locale).formatToParts(1.5);
    return parts.some(({ type, value }) => type === "decimal" && value !== ".") ? "," : ".";
  } catch {
    return ".";
  }
}

export function tickLabels(ticks: number[], locale: string, unit: string) {
  let { format } = new Intl.NumberFormat(locale, {
    maximumSignificantDigits: 6,
    notation: Math.max(-ticks[0], ticks[ticks.length - 1]) < 10_000 ? "standard" : "compact",
  });
  if (new Set(ticks.map(format)).size < ticks.length) {
    format = new Intl.NumberFormat(locale, { maximumSignificantDigits: 17 }).format;
  }
  return unit ? (value: number) => `${format(value)}\u00a0${unit}` : format;
}

export function ticksAround(values: number[]): number[] {
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const rough = (high - low || Math.abs(high) || 1) / 4;
  const size = 10 ** Math.floor(Math.log10(rough));
  const step = size * ([1, 2, 2.5, 5].find((times) => times * size >= rough) ?? 10);
  const first = Math.floor(low / step);
  const last = Math.max(first + 1, Math.ceil(high / step));
  return Array.from({ length: last - first + 1 }, (_, at) => (first + at) * step);
}
