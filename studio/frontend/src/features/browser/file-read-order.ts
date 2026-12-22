// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A link, tool refresh and Reload can all read the same file concurrently.
// Keep the issue order on the returned blob, including reads shared by HTML cards.
let sequence = 0;
const reads = new WeakMap<Blob | Promise<Blob>, number>();

export function nextFileReadId(): number {
  return ++sequence;
}

// An earlier open can create a tab after the refresh has already landed and
// its original tab has closed. Keep the latest successful response only while
// requests for this sandbox path overlap. A later open always reads afresh.
type PendingReads = { count: number; latest?: { id: number; blob: Blob } };
const pending = new Map<string, PendingReads>();

export function readFileBlob(fetchBlob: () => Promise<Blob>, path?: string): Promise<Blob> {
  const id = nextFileReadId();
  const request = readInOrder(id, fetchBlob, path);
  // An older open may borrow a newer response. A refresh keeps its own place
  // in the queue even when its result is shared with another request.
  reads.set(request, id);
  return request;
}

async function readInOrder(id: number, fetchBlob: () => Promise<Blob>, path?: string): Promise<Blob> {
  const group: PendingReads = (path && pending.get(path)) || { count: 0 };
  if (path) pending.set(path, group);
  group.count++;
  try {
    const blob = await fetchBlob();
    if (group.latest && group.latest.id > id) return group.latest.blob;
    reads.set(blob, id);
    group.latest = { id, blob };
    return blob;
  } finally {
    group.count--;
    if (path && group.count === 0) pending.delete(path);
  }
}

export function fileReadId(read: Blob | Promise<Blob>): number | undefined {
  return reads.get(read);
}

/** A diff captured for this request cannot describe a newer response it borrowed. */
export function borrowedNewerFile(request: Promise<Blob>, blob: Blob): boolean {
  const started = reads.get(request);
  const received = reads.get(blob);
  return started !== undefined && received !== undefined && received > started;
}
