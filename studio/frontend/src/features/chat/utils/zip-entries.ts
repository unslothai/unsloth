// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Unzip, UnzipInflate } from "fflate";

export interface ZipEntry {
  name: string;
  data: AsyncGenerator<Uint8Array>;
}

type ZipEvent =
  | { kind: "file"; name: string }
  | { kind: "data"; chunk: Uint8Array; final: boolean };

/**
 * The wanted entries of a zip as it streams in, one at a time: a data export with photos can be
 * gigabytes, and only its conversation files are read. Consume each entry before asking for the next.
 */
export async function* zipEntries(
  bytes: AsyncIterable<Uint8Array>,
  want: (name: string) => boolean,
): AsyncGenerator<ZipEntry> {
  const events: ZipEvent[] = [];
  let failure: unknown;
  const unzip = new Unzip((file) => {
    if (!want(file.name)) return;
    events.push({ kind: "file", name: file.name });
    file.ondata = (error, chunk, final) => {
      if (error) failure = error;
      else events.push({ kind: "data", chunk, final });
    };
    file.start();
  });
  unzip.register(UnzipInflate);
  const input = bytes[Symbol.asyncIterator]();
  let ended = false;
  const next = async (): Promise<ZipEvent | undefined> => {
    while (events.length === 0) {
      if (failure) throw failure;
      if (ended) return undefined;
      const read = await input.next();
      if (read.done) {
        ended = true;
        unzip.push(new Uint8Array(0), true);
      } else {
        unzip.push(read.value, false);
      }
    }
    if (failure) throw failure;
    return events.shift();
  };

  for (let event = await next(); event; event = await next()) {
    // Leftover data of an entry the reader stopped early.
    if (event.kind !== "file") continue;
    const state = { done: false };
    const readEntry = async function* (): AsyncGenerator<Uint8Array> {
      while (!state.done) {
        const item = await next();
        if (!item) break;
        if (item.kind === "file") {
          events.unshift(item);
          break;
        }
        if (item.chunk.length > 0) yield item.chunk;
        if (item.final) break;
      }
      state.done = true;
    };
    yield { name: event.name, data: readEntry() };
    state.done = true;
  }
}
