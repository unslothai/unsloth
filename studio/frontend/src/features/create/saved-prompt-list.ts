// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PromptEntry, PromptKind } from "@/features/chat/api/prompts-api";
import type { LibraryItem } from "@/features/library";
import { matchesSearch, searchTerms } from "@/lib/search-match";

const NAME_LENGTH = 60;

/** A name for a prompt nobody named: how it starts, cut between words. */
export function nameFor(text: string): string {
  const start = text.trim().replace(/\s+/g, " ");
  if (start.length <= NAME_LENGTH) return start;
  const cut = start.slice(0, NAME_LENGTH);
  const space = cut.lastIndexOf(" ");
  return `${space > NAME_LENGTH / 2 ? cut.slice(0, space) : cut}…`;
}

export const savedAs = (entries: readonly PromptEntry[], text: string) => {
  const wanted = text.trim();
  return wanted
    ? entries.find((entry) => entry.text.trim() === wanted)
    : undefined;
};

/** What this page makes comes first; everything else saved stays within reach under it. */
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

/** The picture beside a saved prompt: the one it was saved from, or the latest made with it. */
export function pictureOf(
  entry: PromptEntry,
  items: readonly LibraryItem[],
): LibraryItem | undefined {
  const own = items.find(({ id }) => id === entry.itemId);
  if (own) return own;
  const text = entry.text.trim();
  return items
    .filter((item) => !item.archived && item.media?.prompt?.trim() === text)
    .sort((a, b) => b.createdAt - a.createdAt)[0];
}
