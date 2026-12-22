// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Where each file was left, so it opens there again. Stored under a hash: the list names no file.

import type { FilePlace } from "@/components/file-viewer";
import { accountDatabaseName } from "@/lib/account-transition";

const MAX_PLACES = 200;
const STORAGE_KEY = accountDatabaseName("unsloth_file_places");

function store(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

/** FNV-1a, twice over for 64 bits: short, and no way back to the name. */
export function placeHash(key: string): string {
  const half = (seed: number) => {
    let hash = seed;
    for (let at = 0; at < key.length; at++) hash = Math.imul(hash ^ key.charCodeAt(at), 0x01000193) >>> 0;
    return hash.toString(36);
  };
  return half(0x811c9dc5) + half(0x9747b28c);
}

const isPlace = (value: unknown): value is FilePlace => typeof value === "object" && value !== null;

function stored(): Map<string, FilePlace> {
  try {
    const saved: unknown = JSON.parse(store()?.getItem(STORAGE_KEY) ?? "[]");
    if (!Array.isArray(saved)) return new Map();
    return new Map(
      saved.filter((entry): entry is [string, FilePlace] => Array.isArray(entry) && typeof entry[0] === "string" && isPlace(entry[1])),
    );
  } catch {
    return new Map();
  }
}

// A temporary chat's, and those of files with no name to find them by again.
const passing = new Map<string, FilePlace>();

export function filePlace(key: string): FilePlace | undefined {
  return passing.get(key) ?? stored().get(placeHash(key));
}

/** `lasting` places outlive this window. */
export function keepFilePlace(key: string, place: FilePlace, lasting: boolean): void {
  if (!lasting) {
    passing.set(key, place);
    return;
  }
  // Read again each time: another window may have written since.
  const places = stored();
  const id = placeHash(key);
  places.delete(id);
  places.set(id, place);
  try {
    store()?.setItem(STORAGE_KEY, JSON.stringify([...places].slice(-MAX_PLACES)));
  } catch {
    passing.set(key, place);
  }
}
