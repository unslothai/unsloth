// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  EMPTY_MEDIA_CATALOG,
  type MergedMediaCatalog,
  mergeMediaCatalog,
} from "./media-catalog.ts";

let merged: MergedMediaCatalog = mergeMediaCatalog(EMPTY_MEDIA_CATALOG);
const listeners = new Set<() => void>();

export function subscribeMediaCatalog(listener: () => void): () => void {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

export function currentMediaCatalog(): MergedMediaCatalog {
  return merged;
}

export function setMediaCatalog(next: MergedMediaCatalog): void {
  merged = next;
  for (const listener of listeners) listener();
}
