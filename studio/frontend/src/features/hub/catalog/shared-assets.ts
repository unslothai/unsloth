// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InventoryItem } from "./inventory-sort.ts";

function shortRepoName(repoId: string): string {
  return repoId.includes("/") ? repoId.slice(repoId.indexOf("/") + 1) : repoId;
}

/** "Shared assets · used by X" for a row holding only files other models borrow. */
export function sharedAssetsLabel(sharedBy: string[]): string {
  const names = sharedBy.map(shortRepoName);
  const shown =
    names.length > 2
      ? `${names.slice(0, 2).join(", ")} and ${names.length - 2} more`
      : names.join(" and ");
  return `Shared assets · used by ${shown}`;
}

export type NestableInventoryItem = InventoryItem & { nested?: boolean };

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
  const place = (item: InventoryItem, nested: boolean) => {
    out.push(nested ? { ...item, nested: true } : item);
    const key = item.row.repoId?.toLowerCase();
    const kids = key ? children.get(key) : undefined;
    if (!kids) return;
    children.delete(key!);
    for (const kid of kids) place(kid, true);
  };
  for (const item of roots) place(item, false);
  // Unreachable only through a cycle; keep those rows rather than drop them.
  for (const kids of children.values()) out.push(...kids);
  return out;
}

