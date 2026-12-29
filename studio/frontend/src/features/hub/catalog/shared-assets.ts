// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InventoryItem } from "./inventory-sort.ts";

/** The repo id of the cache folder a row's files sit in; a base stored as its mirror is listed by another id. */
function storedRepoId(item: InventoryItem): string | null {
  if (item.variant !== "cached") return null;
  const folder = item.row.cachePath
    ?.split(/[\\/]/)
    .find((part) => part.startsWith("models--"));
  return folder ? folder.slice("models--".length).replace("--", "/") : null;
}

/** Name the models using shared assets as their own rows do. */
export function withListedUserNames(items: InventoryItem[]): InventoryItem[] {
  const listedAs = new Map<string, string>();
  for (const item of items) {
    const stored = storedRepoId(item)?.toLowerCase();
    const repoId = item.row.repoId;
    if (stored && repoId && stored !== repoId.toLowerCase()) {
      listedAs.set(stored, repoId);
    }
  }
  if (listedAs.size === 0) return items;
  const rename = <T extends InventoryItem["row"]>(row: T): T =>
    row.companionPrefetch && row.sharedBy?.length
      ? {
          ...row,
          sharedBy: [
            ...new Set(row.sharedBy.map((id) => listedAs.get(id.toLowerCase()) ?? id)),
          ],
        }
      : row;
  return items.map((item) =>
    item.variant === "cached"
      ? { ...item, row: rename(item.row) }
      : { ...item, row: rename(item.row) },
  );
}

export type NestableInventoryItem = InventoryItem & { nestedUnder?: string };

/** Move each shared-assets row directly under the first listed model that uses it. */
export function nestSharedAssets(items: InventoryItem[]): NestableInventoryItem[] {
  const listed = new Set(
    items.map((item) => item.row.repoId?.toLowerCase()).filter(Boolean),
  );
  const parentOf = (item: InventoryItem): string | null => {
    if (!item.row.companionPrefetch) return null;
    const parent = (item.row.sharedBy ?? []).find((id) =>
      listed.has(id.toLowerCase()),
    );
    return parent ? parent.toLowerCase() : null;
  };
  const children = new Map<string, InventoryItem[]>();
  const roots: InventoryItem[] = [];
  for (const item of items) {
    const parent = parentOf(item);
    if (parent && parent !== item.row.repoId?.toLowerCase()) {
      children.set(parent, [...(children.get(parent) ?? []), item]);
    } else {
      roots.push(item);
    }
  }
  if (children.size === 0) return items;
  const out: NestableInventoryItem[] = [];
  const place = (item: InventoryItem, parent: string | null) => {
    out.push(parent ? { ...item, nestedUnder: parent } : item);
    const key = item.row.repoId?.toLowerCase();
    const kids = key ? children.get(key) : undefined;
    if (!kids) return;
    children.delete(key!);
    for (const kid of kids) place(kid, item.row.repoId);
  };
  for (const item of roots) place(item, null);
  // Unreachable only through a cycle; keep those rows rather than drop them.
  for (const kids of children.values()) out.push(...kids);
  return out;
}

/** Split at the pin boundary, moving unpinned shared-assets rows up when a model using them is pinned. */
export function splitPinnedWithSharedAssets(
  items: InventoryItem[],
  pinnedCount: number,
): { pinned: NestableInventoryItem[]; unpinned: NestableInventoryItem[] } {
  const pinned = items.slice(0, pinnedCount);
  const pinnedIds = new Set(
    pinned.map((item) => item.row.repoId?.toLowerCase()).filter(Boolean),
  );
  const unpinned: InventoryItem[] = [];
  for (const item of items.slice(pinnedCount)) {
    const follows =
      item.row.companionPrefetch &&
      (item.row.sharedBy ?? []).some((id) => pinnedIds.has(id.toLowerCase()));
    (follows ? pinned : unpinned).push(item);
  }
  return { pinned: nestSharedAssets(pinned), unpinned: nestSharedAssets(unpinned) };
}
