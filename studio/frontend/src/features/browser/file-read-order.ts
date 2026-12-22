// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A link, tool refresh and Reload can all read the same file concurrently.
// Keep the issue order on the returned blob, including reads shared by HTML cards.
let sequence = 0;
const reads = new WeakMap<Blob, number>();

export function nextFileReadId(): number {
  return ++sequence;
}

export async function readFileBlob(fetchBlob: () => Promise<Blob>): Promise<Blob> {
  const id = nextFileReadId();
  const blob = await fetchBlob();
  reads.set(blob, id);
  return blob;
}

export function fileReadId(blob: Blob): number | undefined {
  return reads.get(blob);
}
