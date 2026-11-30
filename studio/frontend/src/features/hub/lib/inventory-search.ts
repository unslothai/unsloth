// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  compactHaystackHasTerms,
  compactSearchHaystack,
} from "../../../lib/search-match.ts";
import type { CachedInventoryRow, LocalInventoryRow } from "../types";
import { normalizeForSearch, tokenizeQuery } from "./search-text.ts";

export { tokenizeQuery };

function inventoryRowName(row: CachedInventoryRow | LocalInventoryRow): string {
  return row.kind === "cache" ? row.repoId : row.title;
}

function inventoryRowHaystack(
  row: CachedInventoryRow | LocalInventoryRow,
): string {
  if (row.kind === "cache")
    return [
      row.repoId,
      row.modelFormat,
      row.pipelineTag ?? "",
      row.libraryName ?? "",
      ...(row.tags ?? []),
    ].join(" ");
  return [
    row.title,
    row.owner,
    row.sourceLabel,
    row.path,
    row.loadId,
    row.modelFormat,
    row.repoId ?? "",
  ].join(" ");
}

type InventoryRow = CachedInventoryRow | LocalInventoryRow;

// Folded once per row object, so a keystroke never re-folds the inventory.
const compactRows = new WeakMap<
  InventoryRow,
  { name: string; haystack: string }
>();

function compactRow(row: InventoryRow): { name: string; haystack: string } {
  let compact = compactRows.get(row);
  if (compact === undefined) {
    compact = {
      name: normalizeForSearch(inventoryRowName(row)),
      haystack: compactSearchHaystack(inventoryRowHaystack(row)),
    };
    compactRows.set(row, compact);
  }
  return compact;
}

export function inventoryRowMatches(
  row: CachedInventoryRow | LocalInventoryRow,
  tokens: readonly string[],
): boolean {
  return (
    tokens.length === 0 ||
    compactHaystackHasTerms(compactRow(row).haystack, tokens)
  );
}

export function scoreInventoryRow(
  row: CachedInventoryRow | LocalInventoryRow,
  tokens: readonly string[],
): number {
  if (tokens.length === 0) return 0;
  const { name, haystack } = compactRow(row);
  let score = 0;
  for (const token of tokens) {
    if (name.startsWith(token)) score += 3;
    else if (name.includes(token)) score += 2;
    else if (haystack.includes(token)) score += 1;
    else return 0;
  }
  return score;
}
