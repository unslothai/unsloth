// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PromptEntry, PromptKind } from "@/features/chat/api/prompts-api";
import type { LibraryItem } from "@/features/library";
import { matchesSearch, searchTerms } from "@/lib/search-match";

import { promptIdentity } from "./wall-items";

const NAME_LENGTH = 60;

export function nameFor(text: string): string {
  const start = text.trim().replace(/\s+/g, " ");
  if (start.length <= NAME_LENGTH) return start;
  const cut = start.slice(0, NAME_LENGTH);
  const space = cut.lastIndexOf(" ");
  return `${space > NAME_LENGTH / 2 ? cut.slice(0, space) : cut}…`;
}

const inOneLine = (text: string) => text.trim().split(/\s+/).join(" ");

export const savedAs = (entries: readonly PromptEntry[], text: string, item?: LibraryItem) => {
  const wanted = item ? promptIdentity(item) : inOneLine(text);
  if (!wanted) return undefined;
  return entries.find((entry) => entry.promptKey === wanted || inOneLine(entry.text) === wanted);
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
  const wanted = entry.promptKey ?? inOneLine(entry.text);
  return items
    .filter((item) => !item.archived && promptIdentity(item) === wanted)
    .sort((a, b) => b.createdAt - a.createdAt)[0];
}
