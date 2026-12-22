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
const MAX_UNTYPED = 6;

export function bareUrl(url: string): string {
  return url.replace(/^[a-z][a-z0-9+.-]*:\/\//i, "").replace(/^www\./i, "");
}

function sameAddress(url: string): string {
  return bareUrl(url).replace(/\/$/, "").toLowerCase();
}

function tokens(query: string): string[] {
  return query.toLowerCase().split(/\s+/).filter(Boolean);
}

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

/** Before anything is typed: open tabs, then the latest pages, then bookmarks. */
export function untypedSuggestions({
  tabs,
  bookmarks,
  history,
  current,
}: {
  tabs: readonly SuggestionTab[];
  bookmarks: readonly SuggestionPage[];
  history: readonly SuggestionPage[];
  current: string;
}): AddressSuggestion[] {
  const seen = new Set([sameAddress(current)]);
  const fresh = ({ url }: { url: string }) => {
    const key = sameAddress(url);
    return !seen.has(key) && seen.add(key);
  };
  const recent = [...history].sort(
    (a, b) => (b.visitedAt ?? 0) - (a.visitedAt ?? 0),
  );
  return [
    ...tabs
      .filter(fresh)
      .slice(0, MAX_TABS)
      .map(({ id, ...tab }) => ({ kind: "tab" as const, tabId: id, ...tab })),
    ...[...recent, ...bookmarks].filter(fresh).map(({ url, title, icon }) => ({
      kind: "page" as const,
      title: title || bareUrl(url),
      url,
      ...(icon ? { icon } : {}),
    })),
  ].slice(0, MAX_UNTYPED);
}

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
    seen.add(sameAddress(item.url));
  }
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
  const resolved = resolveAddress(text, engine);
  if (resolved && resolved !== SEARCH_ENGINES[engine].searchUrl(text)) {
    const key = sameAddress(resolved);
    const known = seen.has(key)
      ? undefined
      : pages.find(({ item }) => sameAddress(item.url) === key && item.title !== bareUrl(item.url))?.item;
    seen.add(key);
    out.push(
      known
        ? { kind: "page", title: known.title, url: resolved, ...(known.icon ? { icon: known.icon } : {}) }
        : { kind: "go", url: resolved },
    );
  } else if (resolved) out.push({ kind: "search", query: text, url: resolved });
  for (const { item } of pages) {
    if (out.length >= MAX_TOTAL) break;
    const key = sameAddress(item.url);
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

export function splitMatches(text: string, query: string): string[] {
  const words = tokens(query).map((word) =>
    word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
  );
  if (words.length === 0) return [text];
  return text.split(new RegExp(`(${words.join("|")})`, "i"));
}
