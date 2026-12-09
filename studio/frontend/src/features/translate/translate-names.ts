// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type NameSpelling = { source: string; target: string };

const MAX_NAMES_PER_PASSAGE = 12;

// German and Luxembourgish capitalise every noun, so capitals do not mark names there.
const CAPITALISES_NOUNS = new Set(["de", "lb"]);

export function namesAreCapitalised(languageCode: string | null): boolean {
  return languageCode === null || !CAPITALISES_NOUNS.has(languageCode);
}

// English capitalises these, but they are words to translate, not names to keep.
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
// Subtitle lines open with dashes, ♪, #, >>, [sound cues], (parentheticals) and {\an8} overrides.
const SENTENCE_START =
  /(?:^\s*|[.!?…:;]["'”’)\]]*\s+|\n\s*|["“‘([]\s*)(?:[-–—♪♫#>]\s*|\[[^\]\n]*\]\s*|\([^)\n]*\)\s*|\{[^}\n]*\}\s*)*$/u;

// SRT and WebVTT tag grammar only, one line: pasted "<Alice>" or "x<b and John>c" is text.
const TAG = String.raw`<(?:[biuc]|ruby|rt)(?:\.[\w-]+)*>|<(?:v|lang)(?:\.[\w-]+)*[ \t][^<>\n]*>|<font(?:\s[^<>\n]*)?>|<\/(?:[biucv]|ruby|rt|lang|font)>|<\d+(?::\d+)+(?:\.\d+)?>`;
const TAGS = new RegExp(TAG, "gi");
const TAG_RUN = new RegExp(`(?:${TAG})*`, "iy");
const TRAILING_TAGS = new RegExp(`(?:${TAG})+$`, "i");

export function stripTags(text: string): string {
  return text.replace(TAGS, "");
}

/** Runs of capitalised words; a lone capitalised word opening a sentence is ordinary text. */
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

/** True when `shorter` runs inside `longer` as whole words, never as the whole name. */
export function nameInsideName(shorter: string, longer: string): boolean {
  const longWords = longer.split(" ");
  const shortWords = shorter.split(" ");
  if (shortWords.length >= longWords.length) return false;
  return longWords.some(
    (_, at) =>
      longWords.slice(at, at + shortWords.length).join(" ") === shorter,
  );
}

/** The words of `longer` around `name` when `name` opens or closes it; null otherwise. */
export function restOfName(name: string, longer: string): string | null {
  if (longer.startsWith(`${name} `)) return longer.slice(name.length + 1);
  if (longer.endsWith(` ${name}`)) return longer.slice(0, -name.length - 1);
  return null;
}

/**
 * What is left of a longer name's spelling once the rest of the name's own
 * spelling is taken out. Word positions alone prove nothing: "Lake Victoria" is
 * "विक्टोरिया झील" in Hindi. Null unless the rest appears once, at either end,
 * and leaves as many words as the name has: "Puente de Londres" less "Puente"
 * is "de Londres", which carries grammar, not just London.
 */
export function spellingInsideName(
  longerTarget: string,
  restTarget: string,
  nameWords: number,
): string | null {
  const words = longerTarget.trim().split(/\s+/u);
  const rest = restTarget.trim().split(/\s+/u).join(" ");
  const restLength = rest.split(" ").length;
  if (restLength >= words.length) return null;
  const starts = words.flatMap((_, at) =>
    words.slice(at, at + restLength).join(" ") === rest ? [at] : [],
  );
  if (starts.length !== 1) return null;
  const at = starts[0];
  if (at !== 0 && at + restLength !== words.length) return null;
  if (words.length - restLength !== nameWords) return null;
  return [...words.slice(0, at), ...words.slice(at + restLength)].join(" ");
}

// Scripts written without spaces between words, where a name's spelling has no word boundary to check.
const UNSPACED =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
const WORD_CHAR = /[\p{L}\p{M}\p{N}]/u;

/**
 * True when `part` is `whole`, or is written inside it as its own word or
 * hyphenated piece (any run in unspaced scripts). Equal counts: Everest and
 * Mount Everest are both Эверест in Russian.
 */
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

/** The name as the model wrote it on its own; null when it kept the original or wrote more than a name. */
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

/** Hy-MT3's model-card Terminology prompt, which a general chat model follows too. */
export function referenceBlock(
  names: readonly NameSpelling[] | undefined,
): string {
  if (!names || names.length === 0) return "";
  const lines = names.map(
    (name) => `${name.source} translates to ${name.target}`,
  );
  return `Reference the following translations:\n${lines.join("\n")}\n\n`;
}

/** For a general chat model, after its instruction: a block ahead of it can read as the text to translate. */
export function nameGuide(names: readonly NameSpelling[] | undefined): string {
  if (!names || names.length === 0) return "";
  const pairs = names.map((name) => `${name.source} as ${name.target}`);
  return ` Write these names exactly like this: ${pairs.join("; ")}.`;
}

const LETTER = /[\p{L}\p{M}\p{N}]/u;
const WORD_TAIL = /[\p{L}\p{M}\p{N}]+$/u;
// Arabic, Hebrew and Amharic write short prepositions and articles onto the next word.
const PROCLITICS = /^(?:[وفبلكا]{1,3}|[בהוכלמש]{1,2}|[በከለየ]|ስለ|እንደ)$/u;

function startsWord(text: string, at: number): boolean {
  const lead = text.slice(0, at).replace(TRAILING_TAGS, "");
  const before = WORD_TAIL.exec(lead.slice(-4))?.[0];
  return !before || (before.length < 4 && PROCLITICS.test(before));
}

/** Adds "(original)" after the first mention of each name; a spelling the model did not use is left alone. */
export function annotateNames(
  text: string,
  names: readonly NameSpelling[],
  annotated: Set<string>,
): string {
  // Longest first, every mention claimed: a surname alone must not match inside its full name.
  const claimed: Array<[number, number]> = [];
  for (const tag of text.matchAll(TAGS)) {
    claimed.push([tag.index, tag.index + tag[0].length]);
  }
  const inserts: Array<[number, string]> = [];
  // Two names spelled alike cannot be told apart in the output, so neither is annotated.
  const shared = (target: string) =>
    names.filter((name) => name.target === target).length > 1;
  const byLength = [...names].sort((a, b) => b.target.length - a.target.length);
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
      if (annotated.has(source) || shared(target)) continue;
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
