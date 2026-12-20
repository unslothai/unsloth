// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SEARCH_ENGINES, type SearchEngineId, resolveAddress } from "./address";

export type AddressSuggestion =
  | {
      kind: "tab";
      tabId: string;
      title: string;
      url: string;
      icon: string | null;
    }
  | { kind: "search"; query: string; url: string }
  | { kind: "go"; url: string }
  | { kind: "page"; title: string; url: string; icon?: string };

export type SuggestionTab = {
  id: string;
  title: string;
  url: string;
  icon: string | null;
};
export type SuggestionPage = {
  url: string;
  title: string;
  icon?: string;
  visitedAt?: number;
};

const MAX_TABS = 3;
const MAX_TOTAL = 8;

/** The address without its scheme or leading www, as people type it. */
export function bareUrl(url: string): string {
  return url.replace(/^[a-z][a-z0-9+.-]*:\/\//i, "").replace(/^www\./i, "");
}

function tokens(query: string): string[] {
  return query.toLowerCase().split(/\s+/).filter(Boolean);
}

/** Higher is better; null when some word of the query is in neither the title nor the address. */
function score(words: string[], title: string, url: string): number | null {
  const haystackTitle = title.toLowerCase();
  const haystackUrl = bareUrl(url).toLowerCase();
  if (
    !words.every(
      (word) => haystackTitle.includes(word) || haystackUrl.includes(word),
    )
  )
    return null;
  const first = words[0];
  return (
    (haystackUrl.startsWith(first) ? 4 : 0) +
    (haystackTitle.startsWith(first) ? 2 : 0) +
    (haystackUrl.split("/")[0].includes(first) ? 1 : 0)
  );
}

/** What the new tab's search offers while typing: open tabs, the typed address or search, then pages
 *  from bookmarks and history, best match first, each address once. */
export function addressSuggestions(
  query: string,
  {
    tabs,
    bookmarks,
    history,
    engine,
  }: {
    tabs: readonly SuggestionTab[];
    bookmarks: readonly SuggestionPage[];
    history: readonly SuggestionPage[];
    engine: SearchEngineId;
  },
): AddressSuggestion[] {
  const text = query.trim();
  const words = tokens(text);
  if (words.length === 0) return [];
  const out: AddressSuggestion[] = [];
  const seen = new Set<string>();
  const ranked = <T extends { title: string; url: string }>(
    items: readonly T[],
  ) =>
    items
      .flatMap((item) => {
        const value = score(words, item.title, item.url);
        return value === null ? [] : [{ item, value }];
      })
      .sort((a, b) => b.value - a.value);
  for (const { item } of ranked(tabs).slice(0, MAX_TABS)) {
    out.push({
      kind: "tab",
      tabId: item.id,
      title: item.title,
      url: item.url,
      icon: item.icon,
    });
    seen.add(bareUrl(item.url));
  }
  const resolved = resolveAddress(text, engine);
  if (resolved && resolved !== SEARCH_ENGINES[engine].searchUrl(text))
    out.push({ kind: "go", url: resolved });
  else if (resolved) out.push({ kind: "search", query: text, url: resolved });
  // Bookmarks win ties: someone kept them on purpose.
  const recent = [...history].sort(
    (a, b) => (b.visitedAt ?? 0) - (a.visitedAt ?? 0),
  );
  const pages = ranked(
    [
      ...bookmarks.map((page) => ({ ...page, bonus: 1 })),
      ...recent.map((page) => ({ ...page, bonus: 0 })),
    ].map((page) => ({ ...page, title: page.title || bareUrl(page.url) })),
  );
  pages.sort((a, b) => b.value + b.item.bonus - (a.value + a.item.bonus));
  for (const { item } of pages) {
    if (out.length >= MAX_TOTAL) break;
    const key = bareUrl(item.url);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      kind: "page",
      title: item.title,
      url: item.url,
      ...(item.icon ? { icon: item.icon } : {}),
    });
  }
  return out;
}

/** The query's words in `text`, for bolding: [plain, match, plain, ...]. */
export function splitMatches(text: string, query: string): string[] {
  const words = tokens(query).map((word) =>
    word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
  );
  if (words.length === 0) return [text];
  return text.split(new RegExp(`(${words.join("|")})`, "i"));
}
