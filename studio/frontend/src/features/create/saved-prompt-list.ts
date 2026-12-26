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
/** As the Library lists a prompt, so a long one that was saved whole is still known by its tile. */
const asListed = (text: string) =>
  [...text.trim().split(/\s+/).join(" ")]
    .slice(0, TILE_LENGTH)
    .join("")
    .trimEnd();

export const savedAs = (entries: readonly PromptEntry[], text: string) => {
  const wanted = asListed(text);
  return wanted
    ? entries.find((entry) => asListed(entry.text) === wanted)
    : undefined;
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
