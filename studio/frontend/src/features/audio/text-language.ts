// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


/** Each of these takes about as long to say as three letters. */
const SYLLABLE =
  /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/gu;
/** How long a text is to say, in letters of English. */
export const lettersToSay = (text: string) =>
  text.length + 2 * (text.match(SYLLABLE)?.length ?? 0);

const SCRIPTS: readonly [string, RegExp][] = [
  ["Japanese", /[\p{Script=Hiragana}\p{Script=Katakana}]/u],
  ["Korean", /\p{Script=Hangul}/u],
  ["Mandarin Chinese", /\p{Script=Han}/u],
  ["Hindi", /\p{Script=Devanagari}/u],
  ["Arabic", /\p{Script=Arabic}/u],
  ["Russian", /\p{Script=Cyrillic}/u],
  ["Greek", /\p{Script=Greek}/u],
];
const COMMON: readonly [string, readonly string[]][] = [
  [
    "Spanish",
    [
      "el",
      "la",
      "que",
      "los",
      "una",
      "por",
      "está",
      "con",
      "para",
      "muy",
      "pero",
      "del",
    ],
  ],
  [
    "French",
    [
      "le",
      "les",
      "des",
      "est",
      "une",
      "dans",
      "vous",
      "avec",
      "pour",
      "nous",
      "pas",
      "je",
    ],
  ],
  [
    "Italian",
    [
      "il",
      "che",
      "di",
      "una",
      "per",
      "sono",
      "non",
      "della",
      "con",
      "gli",
      "è",
      "ciao",
    ],
  ],
  [
    "German",
    [
      "der",
      "die",
      "und",
      "das",
      "ist",
      "nicht",
      "ein",
      "ich",
      "mit",
      "wir",
      "auf",
      "den",
    ],
  ],
  [
    "Portuguese",
    [
      "os",
      "uma",
      "não",
      "para",
      "com",
      "você",
      "que",
      "está",
      "do",
      "da",
      "em",
      "muito",
    ],
  ],
  [
    "English",
    [
      "the",
      "and",
      "is",
      "of",
      "to",
      "in",
      "it",
      "you",
      "that",
      "for",
      "was",
      "with",
    ],
  ],
];

export function languageOf(text: string): string | null {
  for (const [name, script] of SCRIPTS) if (script.test(text)) return name;
  const words = text.toLowerCase().match(/\p{L}+/gu) ?? [];
  if (words.length < 4) return null;
  const scored = COMMON.map(([name, common]) => ({
    name,
    hits: words.filter((word) => common.includes(word)).length,
  })).sort((a, b) => b.hits - a.hits);
  const [first, second] = scored;
  return first.hits >= 2 && first.hits > second.hits ? first.name : null;
}
