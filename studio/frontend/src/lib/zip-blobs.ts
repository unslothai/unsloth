// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Stream named blobs into one stored (uncompressed) zip, for handing a set of files over as a
// single download instead of one browser download per file.

import { Zip, ZipPassThrough } from "fflate";

export function uniqueFileNames(names: readonly string[]): string[] {
  const taken = new Set<string>();
  return names.map((name) => {
    let candidate = name;
    const dot = name.lastIndexOf(".");
    const stem = dot > 0 ? name.slice(0, dot) : name;
    const ext = dot > 0 ? name.slice(dot) : "";
    for (let n = 2; taken.has(candidate.toLowerCase()); n += 1)
      candidate = `${stem} (${n})${ext}`;
    taken.add(candidate.toLowerCase());
    return candidate;
  });
}

// Zip output is moved into Blob parts at this size, so it leaves the JS heap as it is written.
const ZIP_FLUSH_BYTES = 32 * 1024 * 1024;

/** Streams blobs in one at a time and flushes output to Blob parts, keeping the heap small.
 *  Stored, not compressed: the set is usually already-compressed media or archives. */
export async function zipBlobs(
  files: readonly { name: string; blob: Blob | (() => Promise<Blob>) }[],
): Promise<Blob> {
  const names = uniqueFileNames(files.map((file) => file.name));
  const parts: Blob[] = [];
  let pending: Uint8Array[] = [];
  let pendingBytes = 0;
  const flush = () => {
    if (pending.length === 0) return;
    parts.push(new Blob(pending as BlobPart[]));
    pending = [];
    pendingBytes = 0;
  };
  await new Promise<void>((resolve, reject) => {
    const zip = new Zip((error, data, final) => {
      if (error) {
        reject(error);
        return;
      }
      pending.push(data);
      pendingBytes += data.byteLength;
      if (pendingBytes >= ZIP_FLUSH_BYTES) flush();
      if (final) resolve();
    });
    const write = async () => {
      for (const [index, file] of files.entries()) {
        const blob =
          typeof file.blob === "function" ? await file.blob() : file.blob;
        const entry = new ZipPassThrough(names[index]);
        zip.add(entry);
        const reader = blob.stream().getReader();
        for (;;) {
          const { done: end, value } = await reader.read();
          if (end) break;
          entry.push(value, false);
        }
        entry.push(new Uint8Array(0), true);
      }
      zip.end();
    };
    write().catch(reject);
  });
  flush();
  return new Blob(parts, { type: "application/zip" });
}
