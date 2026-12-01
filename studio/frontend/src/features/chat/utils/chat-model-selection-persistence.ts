// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThreadRecord } from "../types";
import { shouldPersistRunModel } from "./queued-chat-run-settings";

type ReadThread = (
  threadId: string,
) => Promise<ThreadRecord | null | undefined>;
type WriteThread = (
  threadId: string,
  patch: { modelId: string; modelGgufVariant: string | null },
) => Promise<unknown>;

const THREAD_CREATION_WAIT_MS = 10_000;

async function readStoredThread(
  threadId: string,
): Promise<ThreadRecord | null | undefined> {
  const { awaitStoredChatThreadWrites, getStoredChatThreadReadResult } =
    await import("./chat-history-storage");
  // A first send may still be creating the row; without waiting the pick reads no row and is dropped.
  await Promise.race([
    awaitStoredChatThreadWrites(threadId).catch(() => undefined),
    new Promise((resolve) => setTimeout(resolve, THREAD_CREATION_WAIT_MS)),
  ]);
  // Bounded: a stalled read would hold every later pick for this thread behind it.
  return (await getStoredChatThreadReadResult(threadId, { bounded: true }))
    .thread;
}

async function writeStoredThread(
  threadId: string,
  patch: { modelId: string; modelGgufVariant: string | null },
): Promise<unknown> {
  const { updateStoredChatThread } = await import("./chat-history-storage");
  return updateStoredChatThread(threadId, patch);
}

export function createChatModelSelectionPersistence(
  readThread: ReadThread = readStoredThread,
  writeThread: WriteThread = writeStoredThread,
): ((
  threadId: string,
  modelId: string,
  modelGgufVariant: string | null,
  read?: ReadThread,
) => Promise<void>) & {
  isPending: (threadId: string) => boolean;
  whenSettled: (threadId: string) => Promise<void>;
} {
  const tickets = new Map<string, number>();
  const chains = new Map<string, Promise<void>>();

  const persist = (
    threadId: string,
    modelId: string,
    modelGgufVariant: string | null,
    read: ReadThread = readThread,
  ): Promise<void> => {
    const ticket = (tickets.get(threadId) ?? 0) + 1;
    tickets.set(threadId, ticket);
    const previous = chains.get(threadId) ?? Promise.resolve();
    const next = previous
      .catch(() => undefined)
      .then(async () => {
        if (tickets.get(threadId) !== ticket) {
          return;
        }
        const thread = await read(threadId);
        if (tickets.get(threadId) !== ticket) {
          return;
        }
        if (!shouldPersistRunModel(thread, modelId, modelGgufVariant)) {
          return;
        }
        await writeThread(threadId, { modelId, modelGgufVariant });
      })
      .catch(() => undefined)
      .finally(() => {
        if (chains.get(threadId) === next) {
          chains.delete(threadId);
          tickets.delete(threadId);
        }
      });
    chains.set(threadId, next);
    return next;
  };
  return Object.assign(persist, {
    isPending: (threadId: string) => chains.has(threadId),
    whenSettled: (threadId: string) => chains.get(threadId) ?? Promise.resolve(),
  });
}

export const persistChatModelSelection = createChatModelSelectionPersistence();
