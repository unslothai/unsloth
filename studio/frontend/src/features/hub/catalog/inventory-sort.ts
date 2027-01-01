// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type FormatFilterModelFormat,
  namedOrTaggedMlx,
} from "../lib/format-filters";
import { scoreInventoryRow } from "../lib/inventory-search";
import type { CachedInventoryRow, LocalInventoryRow } from "../types";
import type { InventorySort } from "./models-table";

export type InventoryItem =
  | { variant: "cached"; row: CachedInventoryRow }
  | { variant: "local"; row: LocalInventoryRow };

/** Sort by the displayed personal name, falling back to the original inventory title. */
export function inventoryItemTitle(item: InventoryItem): string {
  return item.row.annotation?.display_name ||
    (item.variant === "cached" ? item.row.repo : item.row.title);
}

export function inventoryItemSize(item: InventoryItem): number {
  return item.row.totalBytes ?? item.row.bytes ?? 0;
}

/** The scan never reports "mlx"; it is inferred from name, library, tags or oMLX source. */
export function inventoryRowFormat(
  row: CachedInventoryRow | LocalInventoryRow,
): FormatFilterModelFormat {
  if (row.modelFormat === "gguf") {
    return "gguf";
  }
  const mlx = namedOrTaggedMlx({
    names:
      row.kind === "local"
        ? [row.path, row.title, row.modelId ?? ""]
        : [row.repoId],
    tags: row.tags,
    libraryName: row.libraryName,
    omlx: row.kind === "local" && row.source === "omlx",
  });
  return mlx ? "mlx" : row.modelFormat;
}

const FORMAT_RANK: Record<FormatFilterModelFormat, number> = {
  gguf: 0,
  safetensors: 1,
  checkpoint: 1,
  mlx: 2,
  adapter: 3,
  unknown: 4,
};

export function inventoryItemFormatRank(item: InventoryItem): number {
  return FORMAT_RANK[inventoryRowFormat(item.row)];
}

export function inventoryItemUpdatedAt(item: InventoryItem): number | null {
  return item.variant === "cached"
    ? (item.row.lastModified ?? null)
    : item.row.updatedAt;
}

export function compareInventoryItemsByRecent(
  a: InventoryItem,
  b: InventoryItem,
): number {
  const aUpdatedAt = inventoryItemUpdatedAt(a);
  const bUpdatedAt = inventoryItemUpdatedAt(b);
  if (aUpdatedAt === bUpdatedAt) {
    return 0;
  }
  if (aUpdatedAt == null) {
    return 1;
  }
  if (bUpdatedAt == null) {
    return -1;
  }
  return bUpdatedAt - aUpdatedAt;
}

/** The On Device list from top to bottom. */
export function orderInventoryItems({
  cachedRows,
  localRows,
  pinRank,
  tokens,
  sort,
}: {
  cachedRows: readonly CachedInventoryRow[];
  localRows: readonly LocalInventoryRow[];
  pinRank: (item: InventoryItem) => number;
  tokens: readonly string[];
  sort: InventorySort;
}): InventoryItem[] {
  const byTitle = (a: InventoryItem, b: InventoryItem) =>
    inventoryItemTitle(a).localeCompare(inventoryItemTitle(b));
  const bySort: Record<
    InventorySort,
    (a: InventoryItem, b: InventoryItem) => number
  > = {
    recent: compareInventoryItemsByRecent,
    size: (a, b) =>
      inventoryItemSize(b) - inventoryItemSize(a) || byTitle(a, b),
    format: (a, b) =>
      inventoryItemFormatRank(a) - inventoryItemFormatRank(b) || byTitle(a, b),
    name: byTitle,
  };
  return [
    ...cachedRows.map((row) => ({ variant: "cached" as const, row })),
    ...localRows.map((row) => ({ variant: "local" as const, row })),
  ]
    .map((item) => ({
      item,
      pin: pinRank(item),
      score: scoreInventoryRow(item.row, tokens),
    }))
    .sort(
      (a, b) =>
        a.pin - b.pin ||
        b.score - a.score ||
        (tokens.length > 0 ? 0 : bySort[sort](a.item, b.item)),
    )
    .map(({ item }) => item);
}
