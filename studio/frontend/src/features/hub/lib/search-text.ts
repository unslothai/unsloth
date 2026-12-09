// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  compactHaystackHasTerms,
  compactSearchHaystack,
  compactSearchTerms,
  compactSearchText,
} from "../../../lib/search-match.ts";

export const normalizeForSearch = compactSearchText;
export const tokenizeQuery = compactSearchTerms;

export interface OwnerSearchQuery {
  owner: string;
  query: string;
}

const OWNER_SEARCH_RE = /^([^/\s]+)\/([^/\s]*)$/;

/** Split an exact Hugging Face owner search, including the useful `owner/` form. */
export function parseOwnerSearchQuery(value: string): OwnerSearchQuery | null {
  const match = OWNER_SEARCH_RE.exec(value.trim());
  if (!match) return null;
  return { owner: match[1], query: match[2] };
}

export function matchTokens(
  haystack: string,
  tokens: readonly string[],
): boolean {
  return (
    tokens.length === 0 ||
    compactHaystackHasTerms(compactSearchHaystack(haystack), tokens)
  );
}
