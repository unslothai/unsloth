// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MARKS = /\p{M}/gu;
const WHITESPACE = /\s+/;
const SEPARATORS = /[\s_.\-/:]+/g;

/** Case-, accent- and width-insensitive: "cafe" finds "Café", "ｑｗｅｎ" finds "qwen". */
export function foldSearchText(text: string): string {
  return text.normalize("NFKD").replace(MARKS, "").toLowerCase();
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

/** Fields compacted one by one, so a word never matches across the seam of two fields. */
export function compactSearchHaystack(...fields: Field[]): string {
  return fields
    .filter((field): field is string => Boolean(field))
    .map(compactSearchText)
    .join(" ");
}
