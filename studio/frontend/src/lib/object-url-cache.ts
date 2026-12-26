// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Auth-fetched blobs bypass the browser cache; entries still shown are never evicted.

const MAX_CACHED_URLS = 300;
const MAX_CACHED_BYTES = 128 * 1024 * 1024;

interface Entry {
  url: Promise<string>;
  bytes: number;
  users: number;
  resolved?: string;
  request: AbortController;
}

const objectUrls = new Map<string, Entry>();
let cachedBytes = 0;

function revoke(entry: Entry): void {
  void entry.url.then((url) => URL.revokeObjectURL(url), () => {});
}

export function clearCachedObjectUrls(): void {
  objectUrls.forEach(revoke);
  objectUrls.clear();
  cachedBytes = 0;
}

function evict(key: string): void {
  const entry = objectUrls.get(key);
  if (!entry) return;
  objectUrls.delete(key);
  cachedBytes -= entry.bytes;
  revoke(entry);
}

function trim(): void {
  for (const [key, entry] of objectUrls) {
    if (objectUrls.size <= MAX_CACHED_URLS && cachedBytes <= MAX_CACHED_BYTES) return;
    if (entry.users === 0) evict(key);
  }
}

export function acquireObjectUrl(
  key: string,
  load: (signal: AbortSignal) => Promise<Blob>,
): { url: Promise<string>; release: () => void } {
  let entry = objectUrls.get(key);
  if (entry) {
    objectUrls.delete(key);
  } else {
    const created: Entry = { url: Promise.resolve(""), bytes: 0, users: 0, request: new AbortController() };
    created.url = load(created.request.signal).then((blob) => {
      if (objectUrls.get(key) === created) {
        created.bytes = blob.size;
        cachedBytes += blob.size;
      }
      created.resolved = URL.createObjectURL(blob);
      return created.resolved;
    });
    created.url.then(trim, () => objectUrls.get(key) === created && evict(key));
    entry = created;
  }
  objectUrls.set(key, entry);
  const held = entry;
  held.users += 1;
  trim();
  let released = false;
  return {
    url: held.url,
    release: () => {
      if (released) return;
      released = true;
      held.users -= 1;
      if (held.users > 0) return;
      // Nobody waits for it any more: a fast scroll would queue hundreds before the ones in view.
      if (held.resolved === undefined && objectUrls.get(key) === held) {
        evict(key);
        held.request.abort();
      } else trim();
    },
  };
}

export function peekObjectUrl(key: string): string | undefined {
  return objectUrls.get(key)?.resolved;
}

export function cachedObjectUrlCount(): number {
  return objectUrls.size;
}
