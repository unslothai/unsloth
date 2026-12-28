// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type SortBy = "updated" | "name" | "size";

export interface MediaSort {
  by: SortBy;
  ascending: boolean;
}

export const NEWEST_FIRST: MediaSort = { by: "updated", ascending: false };

export const isNewestFirst = ({ by, ascending }: MediaSort) =>
  by === "updated" && !ascending;

export const sortedBy = (now: MediaSort, by: SortBy): MediaSort =>
  now.by === by ? now : { by, ascending: by === "name" };

export const sizeOf = (files: readonly { sizeBytes?: number | null }[]) =>
  files.reduce((sum, { sizeBytes }) => sum + (sizeBytes ?? 0), 0);

const names = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

export function inOrder<T>(
  list: readonly T[],
  { by, ascending }: MediaSort,
  nameOf: (one: T) => string,
  sizeOf: (one: T) => number,
): T[] {
  if (by === "updated") return ascending ? [...list].reverse() : [...list];
  const keyed = list.map((one) => ({
    one,
    name: by === "name" ? nameOf(one) : "",
    size: by === "size" ? sizeOf(one) : 0,
  }));
  const way = ascending ? 1 : -1;
  return keyed
    .sort((a, b) =>
      by === "name"
        ? way * names.compare(a.name, b.name)
        : way * (a.size - b.size),
    )
    .map(({ one }) => one);
}
