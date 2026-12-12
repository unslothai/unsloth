// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { foldSearchText, searchTerms } from "../../../lib/search-match.ts";

/** Sorted, merged [start, end) spans of `text` that the query's terms match. */
export function matchRanges(text: string, query: string): [number, number][] {
  const terms = searchTerms(query);
  const folded = foldSearchText(text);
  // Folding can change the length (ligatures, some scripts): then offsets no longer line up.
  if (!terms.length || folded.length !== text.length) return [];
  const spans: [number, number][] = [];
  for (const term of terms) {
    for (
      let at = folded.indexOf(term);
      at !== -1;
      at = folded.indexOf(term, at + term.length)
    ) {
      spans.push([at, at + term.length]);
    }
  }
  spans.sort((a, b) => a[0] - b[0]);
  const merged: [number, number][] = [];
  for (const span of spans) {
    const last = merged.at(-1);
    if (last && span[0] <= last[1]) last[1] = Math.max(last[1], span[1]);
    else merged.push([...span]);
  }
  return merged;
}
