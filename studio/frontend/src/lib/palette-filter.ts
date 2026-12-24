// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { defaultFilter } from "cmdk";
import {
  haystackHasTerms,
  searchHaystack,
  searchTerms,
} from "./search-match.ts";

const FUZZY_KEYWORD_LIMIT = 8;

const paletteHaystacks = new Map<string, string>();
function paletteHaystack(value: string, keywords: readonly string[]): string {
  const key = `${value}\n${keywords.join("\n")}`;
  let haystack = paletteHaystacks.get(key);
  if (haystack === undefined) {
    if (paletteHaystacks.size > 500) {
      paletteHaystacks.clear();
    }
    haystack = searchHaystack(value, ...keywords);
    paletteHaystacks.set(key, haystack);
  }
  return haystack;
}

export function paletteFilter(
  value: string,
  search: string,
  keywords?: string[],
) {
  const terms = searchTerms(search);
  if (terms.length === 0) {
    return 1;
  }
  if (haystackHasTerms(paletteHaystack(value, keywords ?? []), terms)) {
    return defaultFilter(value, search, keywords) || 0.001;
  }
  // Typos of a short alias list still match; a settings tab's long keyword list would match nearly anything.
  return defaultFilter(
    value,
    search,
    keywords && keywords.length <= FUZZY_KEYWORD_LIMIT ? keywords : undefined,
  );
}
