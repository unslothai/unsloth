// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Latin, Greek and Cyrillic accents only: all of \p{M} would also strip Japanese voicing marks,
// Devanagari vowel signs and Thai tone marks, which make different words there.
// biome-ignore lint/suspicious/noMisleadingCharacterClass: an escaped range of combining accents, not a glyph.
const ACCENTS = /[\u0300-\u036f]/g;
const WHITESPACE = /\s+/;
// "/" stays: it anchors an owner search ("Qwen/" lists Qwen's repos, not every repo naming Qwen).
const SEPARATORS = /[\s_.\-:]+/g;
const DOTS = /\./g;

/** Case-, accent- and width-insensitive: "cafe" finds "Café", "ｑｗｅｎ" finds "qwen". */
export function foldSearchText(text: string): string {
  return text
    .normalize("NFKD")
    .replace(ACCENTS, "")
    .normalize("NFC")
    .toLowerCase();
}

/** The query's words, folded. Every matcher here takes them in any order. */
export function searchTerms(query: string): string[] {
  return foldSearchText(query).split(WHITESPACE).filter(Boolean);
}

type Field = string | null | undefined;

/** Build once per item and reuse it across keystrokes; folding is the expensive part. */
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

/** For small lists; large ones should keep a haystack per item (createHaystackCache). */
export function matchesSearch(
  terms: readonly string[],
  ...fields: Field[]
): boolean {
  return (
    terms.length === 0 || haystackHasTerms(searchHaystack(...fields), terms)
  );
}

/**
 * Per-item haystacks keyed by object identity, so typing never re-folds an item.
 * Items must be replaced, not mutated, when their text changes (React state already is).
 */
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

/**
 * Model ids and names: separators dropped too, so "llama3.1 8b" finds "Llama-3.1-8B"
 * and "qwen 4b" finds "Qwen3-4B" (each word is matched on its own).
 */
export function compactSearchText(text: string): string {
  return foldSearchText(text).replace(SEPARATORS, "");
}

export function compactSearchTerms(query: string): string[] {
  return searchTerms(query)
    .map((term) => term.replace(SEPARATORS, ""))
    .filter(Boolean);
}

/**
 * Each field compacted; then (after a newline) a copy that keeps where words and numbers start,
 * dots dropped so a decimal stays one number ("Qwen3-0.6B" -> "qwen3 06b"); then (after another)
 * the compacted rest of each field from every word start ("82mgguf" for "Kokoro-82M-GGUF").
 * Fields are kept apart, so a word never matches across the seam of two fields.
 */
export function compactSearchHaystack(...fields: Field[]): string {
  const present = fields.filter((field): field is string => Boolean(field));
  const words = present.map((field) =>
    foldSearchText(field).replace(DOTS, "").split(SEPARATORS).filter(Boolean),
  );
  const tails = words.flatMap((list) =>
    list.map((_, start) => list.slice(start).join("")),
  );
  return `${present.map(compactSearchText).join(" ")}\n${words.map((list) => list.join(" ")).join(" ")}\n ${tails.join(" ")}`;
}

function isDigitAt(text: string, index: number): boolean {
  const code = text.charCodeAt(index);
  return code >= 48 && code <= 57;
}

/**
 * Like haystackHasTerms, but a word starting with a digit is a size or version: it must start a
 * number in the bounded copy or begin a word's tail, so "4b" finds Qwen3-4B but not Qwen3-14B, and "0.6b" finds Qwen3-0.6B.
 */
export function compactHaystackHasTerms(
  haystack: string,
  terms: readonly string[],
): boolean {
  const boundedFrom = haystack.indexOf("\n") + 1;
  const tailsFrom = haystack.indexOf("\n", boundedFrom) + 1;
  for (const term of terms) {
    if (!isDigitAt(term, 0)) {
      if (!haystack.includes(term)) {
        return false;
      }
      continue;
    }
    if (haystack.includes(` ${term}`, tailsFrom)) {
      continue;
    }
    let at = haystack.indexOf(term, boundedFrom);
    while (at !== -1 && at < tailsFrom && isDigitAt(haystack, at - 1)) {
      at = haystack.indexOf(term, at + 1);
    }
    if (at === -1 || at >= tailsFrom) {
      return false;
    }
  }
  return true;
}
