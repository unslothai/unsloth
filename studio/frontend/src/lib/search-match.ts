// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Not all of \p{M}: Japanese voicing, Devanagari and Thai marks make different words.
// biome-ignore lint/suspicious/noMisleadingCharacterClass: an escaped range of combining accents, not a glyph.
const ACCENTS = /[\u0300-\u036f]/g;
const WHITESPACE = /\s+/;
// "/" stays: it anchors an owner search ("Qwen/" lists Qwen's repos, not every repo naming Qwen).
const SEPARATORS = /[\s_.\-:]+/g;
const DOTS = /\./g;

// Normalizing costs ~10x a lowercase over a 4 MB chat index, and ASCII text needs none of it.
const NON_ASCII = /[^\x00-\x7f]/;

export function foldSearchText(text: string): string {
  if (!NON_ASCII.test(text)) {
    return text.toLowerCase();
  }
  return text
    .normalize("NFKD")
    .replace(ACCENTS, "")
    .normalize("NFC")
    .toLowerCase();
}

export function searchTerms(query: string): string[] {
  return foldSearchText(query).split(WHITESPACE).filter(Boolean);
}

type Field = string | null | undefined;

export function searchHaystack(...fields: Field[]): string {
  return foldSearchText(fields.filter(Boolean).join(" "));
}

export function haystackHasTerms(
  haystack: string,
  terms: readonly string[],
): boolean {
  for (const term of terms) {
    if (!haystack.includes(term)) {
      return false;
    }
  }
  return true;
}

export function matchesSearch(
  terms: readonly string[],
  ...fields: Field[]
): boolean {
  return (
    terms.length === 0 || haystackHasTerms(searchHaystack(...fields), terms)
  );
}

/** Keyed by identity: items must be replaced, not mutated, when their text changes. */
export function createHaystackCache<T extends object>(
  fields: (item: T) => Field[],
  build: (...fields: Field[]) => string = searchHaystack,
): (item: T) => string {
  const cache = new WeakMap<T, string>();
  return (item) => {
    let haystack = cache.get(item);
    if (haystack === undefined) {
      haystack = build(...fields(item));
      cache.set(item, haystack);
    }
    return haystack;
  };
}

export function compactSearchText(text: string): string {
  return foldSearchText(text).replace(SEPARATORS, "");
}

export function compactSearchTerms(query: string): string[] {
  return searchTerms(query)
    .map((term) => term.replace(SEPARATORS, ""))
    .filter(Boolean);
}

/** Suffixes start at word and number starts, dots dropped: "Qwen3-14B" gives "14b", never "4b". */
export function compactSearchHaystack(...fields: Field[]): string {
  const present = fields.filter((field): field is string => Boolean(field));
  const tails: string[] = [];
  for (const field of present) {
    const words = foldSearchText(field)
      .replace(DOTS, "")
      .split(SEPARATORS)
      .filter(Boolean);
    const joined = words.join("");
    let at = 0;
    for (const word of words) {
      for (let i = 0; i < word.length; i += 1) {
        if (i === 0 || (isDigitAt(word, i) && !isDigitAt(word, i - 1))) {
          tails.push(joined.slice(at + i));
        }
      }
      at += word.length;
    }
  }
  return `${present.map(compactSearchText).join(" ")}\n ${tails.join(" ")}`;
}

function isDigitAt(text: string, index: number): boolean {
  const code = text.charCodeAt(index);
  return code >= 48 && code <= 57;
}

/** A digit-led word must start at a number: "4b" finds Qwen3-4B, not Qwen3-14B. */
export function compactHaystackHasTerms(
  haystack: string,
  terms: readonly string[],
): boolean {
  const tailsFrom = haystack.indexOf("\n") + 1;
  for (const term of terms) {
    const found = isDigitAt(term, 0)
      ? haystack.includes(` ${term}`, tailsFrom)
      : haystack.includes(term);
    if (!found) {
      return false;
    }
  }
  return true;
}
