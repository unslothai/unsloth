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

const inOneLine = (text: string) => text.trim().split(/\s+/).join(" ");

// Older listings may have a shortened preview without a key. Never delete on a prefix.
const knownPrompt = (media: LibraryItem["media"]) =>
  !media?.promptCut || media.promptKey || media.originalPromptKey;

export const savedAs = (entries: readonly PromptEntry[], text: string, item?: LibraryItem) => {
  const media = item?.media;
  if (!knownPrompt(media)) return undefined;
  if (media?.promptKey)
    return entries.find((entry) => entry.promptKey === media.promptKey);
  const wanted = inOneLine(text);
  if (!wanted) return undefined;
  return entries.find((entry) => inOneLine(entry.text) === wanted);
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
  const text = inOneLine(entry.text);
  return items
    .filter((item) => {
      const media = item.media;
      if (item.archived || !media?.prompt || !knownPrompt(media)) return false;
      return media.promptKey ? media.promptKey === entry.promptKey : media.prompt.trim() === text;
    })
    .sort((a, b) => b.createdAt - a.createdAt)[0];
}
