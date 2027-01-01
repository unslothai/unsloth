// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const STORAGE_KEY = "unsloth_picker_hub_sizes_v1";
const STORAGE_LIMIT = 400;

type SizeStorage = Pick<Storage, "getItem" | "setItem">;

export interface ListedHubRepo {
  id: string;
  private?: boolean;
  gated?: false | "auto" | "manual";
  updatedAt?: string;
}

/** The version a size may be kept for. Only public repos: another account may use this browser. */
export function sizeStamp(repo: ListedHubRepo): string {
  return repo.private === false && repo.gated === false
    ? (repo.updatedAt ?? "")
    : "";
}

function browserStorage(): SizeStorage {
  return {
    getItem: (key) => localStorage.getItem(key),
    setItem: (key, value) => localStorage.setItem(key, value),
  };
}

function readAll(storage: SizeStorage): Map<string, [string, number]> {
  try {
    const raw: unknown = JSON.parse(storage.getItem(STORAGE_KEY) ?? "{}");
    return new Map(
      Object.entries(raw as Record<string, [string, number]>).filter(
        ([, entry]) =>
          Array.isArray(entry) &&
          typeof entry[0] === "string" &&
          Number.isSafeInteger(entry[1]) &&
          entry[1] >= 0,
      ),
    );
  } catch {
    return new Map();
  }
}

/** Sizes kept for exactly the versions in `stamps` (key to stamp); 0 is a repo without weights. */
export function keptSizes(
  stamps: ReadonlyMap<string, string>,
  storage: SizeStorage = browserStorage(),
): Map<string, number> {
  const kept = new Map<string, number>();
  const all = readAll(storage);
  for (const [key, stamp] of stamps) {
    const entry = all.get(key);
    if (stamp && entry?.[0] === stamp) {
      kept.set(key, entry[1]);
    }
  }
  return kept;
}

export function keepSize(
  key: string,
  stamp: string,
  bytes: number,
  storage: SizeStorage = browserStorage(),
): void {
  if (!stamp) {
    return;
  }
  // Read again: another tab may have added sizes.
  const all = readAll(storage);
  all.delete(key);
  all.set(key, [stamp, bytes]);
  try {
    storage.setItem(
      STORAGE_KEY,
      JSON.stringify(Object.fromEntries([...all].slice(-STORAGE_LIMIT))),
    );
  } catch {
    // Storage blocked or full.
  }
}
