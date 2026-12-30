// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PromptEntry, PromptKind } from "@/features/chat/api/prompts-api";
import type { LibraryItem } from "@/features/library";
import { matchesSearch, searchTerms } from "@/lib/search-match";

const NAME_LENGTH = 60;

export function nameFor(text: string): string {
  const start = text.trim().replace(/\s+/g, " ");
  if (start.length <= NAME_LENGTH) return start;
  const cut = start.slice(0, NAME_LENGTH);
  const space = cut.lastIndexOf(" ");
  return `${space > NAME_LENGTH / 2 ? cut.slice(0, space) : cut}…`;
}

const TILE_LENGTH = 500;
const inOneLine = (text: string) => text.trim().split(/\s+/).join(" ");
const asListed = (text: string) =>
  [...inOneLine(text)].slice(0, TILE_LENGTH).join("").trimEnd();

export const savedAs = (
  entries: readonly PromptEntry[],
  text: string,
  itemId?: string,
) => {
  const wanted = inOneLine(text);
  if (!wanted) return undefined;
  const same = entries.find((entry) => inOneLine(entry.text) === wanted);
  // Only a text as long as a tile's (one less where the cut fell on a space) may be a shortened one.
  const length = [...wanted].length;
  if (same || length < TILE_LENGTH - 1 || length > TILE_LENGTH) return same;
  // Prompts that differ only after the cut look the same here: the one saved from this item wins.
  const alike = entries.filter((entry) => asListed(entry.text) === wanted);
  return alike.find((entry) => itemId && entry.itemId === itemId) ?? alike[0];
};

export function savedFor(
  entries: readonly PromptEntry[],
  kind: PromptKind,
  query: string,
): { own: PromptEntry[]; others: PromptEntry[] } {
  const terms = searchTerms(query);
  const found = entries.filter((entry) =>
    matchesSearch(terms, entry.name, entry.text),
  );
  return {
    own: found.filter((entry) => entry.kind === kind),
    others: found.filter((entry) => entry.kind !== kind),
  };
}

export function pictureOf(
  entry: PromptEntry,
  items: readonly LibraryItem[],
): LibraryItem | undefined {
  const own = items.find(({ id }) => id === entry.itemId);
  if (own) return own;
  const text = asListed(entry.text);
  return items
    .filter((item) => !item.archived && item.media?.prompt?.trim() === text)
    .sort((a, b) => b.createdAt - a.createdAt)[0];
}
