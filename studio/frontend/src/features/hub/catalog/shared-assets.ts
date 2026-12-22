// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DeleteImpact } from "../inventory/api.ts";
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

/** Bytes a "delete these too" frees, and the other shared assets that end up orphaned once every user is gone. */
export function planDeleteWithUsers(
  impact: DeleteImpact,
  userImpacts: DeleteImpact[],
): { bytes: number; extra: string[] } {
  const self = impact.repo_id.toLowerCase();
  const leaving = new Set(impact.blocked_by.map((id) => id.toLowerCase()));
  const extra = new Map<string, number>();
  for (const u of userImpacts) {
    // Retained only because another model in this same list still needs it: orphaned once all go.
    const orphaned = u.retained_companions.filter((c) =>
      c.needed_by.every((id) => leaving.has(id.toLowerCase())),
    );
    const multiCopy = new Set((u.multi_copy_companions ?? []).map((id) => id.toLowerCase()));
    for (const c of [...u.freeable_companions, ...orphaned]) {
      // One unscoped delete removes one copy; a repo in several cache folders stays for Free up space.
      if (c.repo_id.toLowerCase() !== self && !multiCopy.has(c.repo_id.toLowerCase())) {
        extra.set(c.repo_id, c.size_bytes);
      }
    }
  }
  const bytes =
    impact.reclaimed_bytes +
    userImpacts.reduce((sum, u) => sum + u.reclaimed_bytes, 0) +
    Array.from(extra.values()).reduce((sum, n) => sum + n, 0);
  return { bytes, extra: Array.from(extra.keys()) };
}
