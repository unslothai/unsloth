// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  compactHaystackHasTerms,
  compactSearchHaystack,
  compactSearchTerms,
  compactSearchText,
} from "../../../lib/search-match.ts";

const HUB_URL_RE =
  /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([^/\s?#]+(?:\/[^/\s?#]+)?)/i;
const QUANT_TAG_RE =
  /^([^/\s:]+\/[^/\s:]+):(?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|TQ\d+_\d+|(?:MX|NV)FP\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)$/i;

export function modelSearchText(value: string): string {
  const text = value.trim();
  const id = HUB_URL_RE.exec(text)?.[1] ?? text;
  return QUANT_TAG_RE.exec(id)?.[1] ?? id;
}

export const normalizeForSearch = compactSearchText;
export const tokenizeQuery = compactSearchTerms;

export function modelSearchQuery(
  query: string,
  matchesAny: (query: string) => boolean,
): string {
  const id = modelSearchText(query);
  return id === query.trim() || matchesAny(query) ? query : id;
}

export function modelSearchTerms(
  query: string,
  matchesAny: (terms: string[]) => boolean,
): string[] {
  return compactSearchTerms(
    modelSearchQuery(query, (typed) => matchesAny(compactSearchTerms(typed))),
  );
}

export function modelSearchTermsFor<T>(
  query: string,
  items: readonly T[],
  haystack: (item: T) => string,
): string[] {
  return modelSearchTerms(query, (terms) =>
    items.some((item) => compactHaystackHasTerms(haystack(item), terms)),
  );
}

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
