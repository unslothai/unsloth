// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type NameSpelling = { source: string; target: string };

const MAX_NAMES_PER_PASSAGE = 12;

const CAPITALISES_NOUNS = new Set(["de", "lb"]);

export function namesAreCapitalised(languageCode: string | null): boolean {
  return languageCode === null || !CAPITALISES_NOUNS.has(languageCode);
}

const CALENDAR_WORDS = new Set(
  "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December".split(
    " ",
  ),
);

const WORD = String.raw`\p{Lu}\p{Ll}[\p{Ll}\p{M}]*(?:[-'’]\p{Lu}?\p{Ll}[\p{Ll}\p{M}]*)*`;
const NAME = new RegExp(
  `(?<![\\p{L}\\p{M}\\p{N}])${WORD}(?: ${WORD})*(?![\\p{L}\\p{M}\\p{N}])`,
  "gu",
);
const SENTENCE_START =
  /(?:^\s*|[.!?…:;]["'”’)\]]*\s+|\n\s*|["“‘([]\s*)(?:[-–—♪♫#>]\s*|\[[^\]\n]*\]\s*|\([^)\n]*\)\s*|\{[^}\n]*\}\s*)*$/u;

// Only SRT/WebVTT tags; "<Alice>" is text.
const TAG = String.raw`<(?:[biuc]|ruby|rt)(?:\.[\w-]+)*>|<(?:v|lang)(?:\.[\w-]+)*[ \t][^<>\n]*>|<font(?:\s[^<>\n]*)?>|<\/(?:[biucv]|ruby|rt|lang|font)>|<\d+(?::\d+)+(?:\.\d+)?>`;
const TAGS = new RegExp(TAG, "gi");
const TAG_RUN = new RegExp(`(?:${TAG})*`, "iy");
const TRAILING_TAGS = new RegExp(`(?:${TAG})+$`, "i");

export function stripTags(text: string): string {
  return text.replace(TAGS, "");
}

export function findNames(source: string): string[] {
  const text = stripTags(source);
  const names: string[] = [];
  for (const match of text.matchAll(NAME)) {
    const name = match[0];
    if (
      !name.includes(" ") &&
      (CALENDAR_WORDS.has(name) ||
        SENTENCE_START.test(text.slice(0, match.index)))
    )
      continue;
    if (!names.includes(name)) names.push(name);
    if (names.length === MAX_NAMES_PER_PASSAGE) break;
  }
  return names;
}

export function nameInsideName(shorter: string, longer: string): boolean {
  const longWords = longer.split(" ");
  const shortWords = shorter.split(" ");
  if (shortWords.length >= longWords.length) return false;
  return longWords.some(
    (_, at) =>
      longWords.slice(at, at + shortWords.length).join(" ") === shorter,
  );
}

const UNSPACED =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
const WORD_CHAR = /[\p{L}\p{M}\p{N}]/u;

/** Also matches word or hyphen pieces; any run in unspaced scripts. */
export function spellingWithin(part: string, whole: string): boolean {
  const needle = part.trim();
  const haystack = whole.trim();
  if (!needle) return false;
  for (
    let at = haystack.indexOf(needle);
    at >= 0;
    at = haystack.indexOf(needle, at + 1)
  ) {
    const before = haystack.slice(0, at).slice(-1);
    const after = haystack.slice(at + needle.length, at + needle.length + 1);
    if (
      UNSPACED.test(needle) ||
      !(WORD_CHAR.test(before) || WORD_CHAR.test(after))
    )
      return true;
  }
  return false;
}

export function nameSpelling(
  source: string,
  translated: string,
): string | null {
  const target = translated
    .trim()
    .replace(/^["'“”‘’«»「」]+|["'“”‘’«»「」.,;:!?。、，！？।॥۔]+$/gu, "")
    .trim();
  if (!target || target.includes("\n") || target.includes(source)) return null;
  if (target.length > source.length * 4 + 8) return null;
  return target;
}

export function referenceBlock(
  names: readonly NameSpelling[] | undefined,
): string {
  if (!names || names.length === 0) return "";
  const lines = names.map(
    (name) => `${name.source} translates to ${name.target}`,
  );
  return `Reference the following translations:\n${lines.join("\n")}\n\n`;
}

/** Goes after the instruction, or may read as text to translate. */
export function nameGuide(names: readonly NameSpelling[] | undefined): string {
  if (!names || names.length === 0) return "";
  const pairs = names.map((name) => `${name.source} as ${name.target}`);
  return ` Write these names exactly like this: ${pairs.join("; ")}.`;
}

const LETTER = /[\p{L}\p{M}\p{N}]/u;
const WORD_TAIL = /[\p{L}\p{M}\p{N}]+$/u;
const PROCLITICS = /^(?:[وفبلكا]{1,3}|[בהוכלמש]{1,2}|[በከለየ]|ስለ|እንደ)$/u;

function startsWord(text: string, at: number): boolean {
  const lead = text.slice(0, at).replace(TRAILING_TAGS, "");
  const before = WORD_TAIL.exec(lead.slice(-4))?.[0];
  return !before || (before.length < 4 && PROCLITICS.test(before));
}

export function annotateNames(
  text: string,
  names: readonly NameSpelling[],
  annotated: Set<string>,
  unused: readonly string[] = [],
): string {
  // Longest first: surnames sit inside full names.
  const claimed: Array<[number, number]> = [];
  for (const tag of text.matchAll(TAGS)) {
    claimed.push([tag.index, tag.index + tag[0].length]);
  }
  const inserts: Array<[number, string]> = [];
  // Same-spelled names are ambiguous, so neither is annotated.
  const shared = (target: string) =>
    names.filter((name) => name.target === target).length +
      unused.filter((spelling) => spelling === target).length >
    1;
  const byLength = [
    ...names,
    ...unused.map((target) => ({ source: null, target })),
  ].sort((a, b) => b.target.length - a.target.length);
  for (const { source, target } of byLength) {
    for (
      let at = text.indexOf(target);
      at >= 0;
      at = text.indexOf(target, at + 1)
    ) {
      const end = at + target.length;
      TAG_RUN.lastIndex = end;
      TAG_RUN.exec(text);
      const after = TAG_RUN.lastIndex;
      if (LETTER.test(text[after] ?? "") || !startsWord(text, at)) continue;
      if (claimed.some(([from, to]) => at < to && end > from)) continue;
      claimed.push([at, end]);
      if (source === null || annotated.has(source) || shared(target)) continue;
      annotated.add(source);
      if (!text.slice(after).trimStart().startsWith(`(${source})`))
        inserts.push([end, ` (${source})`]);
    }
  }
  let out = text;
  for (const [end, note] of inserts.sort((a, b) => b[0] - a[0]))
    out = out.slice(0, end) + note + out.slice(end);
  return out;
}
