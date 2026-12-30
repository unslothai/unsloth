// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { EASY_CAPS, EASY_NAMES, MEN, NOT_NAMES, TITLES, WOMEN } from "./story-lexicon.ts";

const UNITS: Readonly<Record<string, string>> = {
  "km/h": "kilometres an hour",
  kph: "kilometres an hour",
  mph: "miles an hour",
  km: "kilometres",
  cm: "centimetres",
  mm: "millimetres",
  m: "metres",
  mi: "miles",
  ft: "feet",
  yd: "yards",
  kg: "kilos",
  g: "grams",
  mg: "milligrams",
  lb: "pounds",
  lbs: "pounds",
  oz: "ounces",
  ml: "millilitres",
  l: "litres",
  "°c": "degrees Celsius",
  "°f": "degrees Fahrenheit",
  "°": "degrees",
  kw: "kilowatts",
  w: "watts",
  v: "volts",
  hz: "hertz",
  khz: "kilohertz",
  gb: "gigabytes",
  mb: "megabytes",
  hr: "hours",
  hrs: "hours",
  min: "minutes",
  mins: "minutes",
  sec: "seconds",
};
const MEASURE =
  "\\d[\\d.,]*\\s?(?:km\\/h|kph|mph|km|cm|mm|kg|mg|lbs?|oz|ft|yd|mi|ml|°[CF]?|kW|kHz|Hz|GB|MB|hrs?|mins?|secs?|[mglWV])(?![\\p{L}\\p{N}])";
const PIECE = new RegExp(`${MEASURE}|[\\p{L}\\p{M}]+(?:['’][\\p{L}\\p{M}]+)*`, "gu");
const COMMON = new Set(
  "the and of to a in was that he she it you his her with for on as had at be not is said they but have from".split(" "),
);
const SENTENCE_START = /(?:^|[.!?…:]["”’»)]*\s+|\n)["“«‘„(\s—–-]*$/u;

const ODD =
  /q(?!u)|^(?:mb|ng|nk|pt|ts|tz|gw|ll|sv|zh|dz|cz|sz|hv|hj|fj|bj|kv|vl|tl|dl|sr|lh|gj|cn)|[jvq]$|aa|uu(?!m)|ii|yy|cwm|[^e]llw|ddw|dzh|tzsch|eaux|oeu|ijk|cz|sz|zs|[^aeiouy]{6,}|(?:^|[^aeiou])wy[^aeiou]*$/;
const ROUGH = /gh|ough|augh|[^aeiouy]{4,}|^(?:x|kn|gn|ps)|eigh|ois|eau/;

export interface WordSense {
  small: ReadonlySet<string>;
  english: boolean;
}

export function wordSense(text: string): WordSense {
  const words = text.match(/[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*/gu) ?? [];
  const small = new Set(words.filter((word) => /^\p{Ll}/u.test(word)));
  const sample = words.slice(0, 4000);
  const hits = sample.filter((word) => COMMON.has(word.toLowerCase())).length;
  return { small, english: hits >= Math.max(1, sample.length * 0.08) };
}

function isOdd(word: string, starts: boolean, sense: WordSense): boolean {
  if (/^\d/.test(word)) return true;
  const bare = word.replace(/['’]s$/, "");
  const lower = bare.toLowerCase();
  if (/^\p{Lu}{2,5}$/u.test(bare))
    return (
      !EASY_CAPS.has(lower) &&
      !sense.small.has(lower) &&
      !/^[IVX]+$/.test(bare) &&
      !NOT_NAMES.has(lower) &&
      !(lower in TITLES) &&
      !WOMEN.has(lower) &&
      !MEN.has(lower) &&
      !EASY_NAMES.has(lower)
    );
  if (!sense.english || bare.length < 3 || bare === bare.toUpperCase()) return false;
  if (WOMEN.has(lower) || MEN.has(lower) || EASY_NAMES.has(lower) || NOT_NAMES.has(lower) || lower in TITLES) return false;
  if (ODD.test(lower)) return true;
  if (!/^\p{Lu}/u.test(bare) || starts || sense.small.has(lower)) return false;
  const beats = lower.match(/[aeiouy]+/g)?.length ?? 0;
  return beats > 1 || ROUGH.test(lower);
}

export interface WordPiece {
  text: string;
  odd: boolean;
  known: boolean;
}

export interface Saying {
  word: string;
  say: string;
}

const spaced = (text: string) => text.toLowerCase().split(/\s+/).filter(Boolean);

export function wordPieces(text: string, sense: WordSense, sayings: readonly Saying[]): WordPiece[] {
  const saved = new Set(sayings.filter(({ word }) => spaced(word).length === 1).map(({ word }) => word.toLowerCase()));
  const pieces: WordPiece[] = [];
  let at = 0;
  const push = (piece: WordPiece) => piece.text && pieces.push(piece);
  for (const match of text.matchAll(PIECE)) {
    const from = match.index ?? 0;
    const word = match[0].replace(/['’]s$/, "");
    const known = saved.has(word.toLowerCase());
    if (!known && !isOdd(match[0], SENTENCE_START.test(text.slice(Math.max(0, from - 12), from)), sense)) continue;
    push({ text: text.slice(at, from), odd: false, known: false });
    push({ text: word, odd: !known, known });
    at = from + word.length;
  }
  push({ text: text.slice(at), odd: false, known: false });
  return pieces;
}

const UNIT = /[aeiouy]+|qu|th|ch|sh|ph|ck|gh|wh|ng|./gu;

export function suggestSaying(word: string): string {
  const measure = /^(\d[\d.,]*)\s?(.+)$/.exec(word);
  if (measure) return `${measure[1].replace(/[.,]$/, "")} ${UNITS[measure[2].toLowerCase()] ?? measure[2]}`;
  if (/^\p{Lu}{2,5}$/u.test(word)) return word.split("").join(" ");
  const units = word.toLowerCase().match(UNIT) ?? [];
  const vowels = units.flatMap((unit, i) => (/^[aeiouy]/.test(unit) && !(i === units.length - 1 && unit === "e") ? [i] : []));
  let out = "";
  units.forEach((unit, i) => {
    const next = vowels.findIndex((at) => at > i - 1);
    const [from, to] = [vowels[next - 1], vowels[next]];
    const between = to - from - 1;
    if (from !== undefined && to !== undefined && i === from + 1 + Math.floor((between + (between > 2 ? 1 : 0)) / 2)) out += "-";
    out += unit;
  });
  return out;
}
