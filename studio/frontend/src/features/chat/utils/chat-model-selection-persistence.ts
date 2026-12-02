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
  intent?: number,
) => Promise<void>) & {
  /** Orders a save by when it was decided: a send takes one before its preflight awaits. */
  intent: () => number;
  /** The newest save decided after `intent` for this chat, or null. */
  supersededBy: (
    threadId: string,
    intent: number,
  ) => { modelId: string; modelGgufVariant: string | null } | null;
  isPending: (threadId: string) => boolean;
  whenSettled: (threadId: string) => Promise<void>;
} {
  let sequence = 0;
  // Kept after the queue drains, so a late save from an older intent still loses.
  const latest = new Map<string, number>();
  // A pick on a chat whose row does not exist yet is kept for the first send's correction to write.
  const latestModel = new Map<
    string,
    { modelId: string; modelGgufVariant: string | null }
  >();
  const chains = new Map<string, Promise<void>>();

  const persist = (
    threadId: string,
    modelId: string,
    modelGgufVariant: string | null,
    intent: number = ++sequence,
  ): Promise<void> => {
    if (intent < (latest.get(threadId) ?? 0)) {
      return Promise.resolve();
    }
    latest.set(threadId, intent);
    latestModel.set(threadId, { modelId, modelGgufVariant });
    const previous = chains.get(threadId) ?? Promise.resolve();
    const next = previous
      .catch(() => undefined)
      .then(async () => {
        if (latest.get(threadId) !== intent) {
          return;
        }
        const thread = await readThread(threadId);
        if (latest.get(threadId) !== intent) {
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
        }
      });
    chains.set(threadId, next);
    return next;
  };
  return Object.assign(persist, {
    intent: () => ++sequence,
    supersededBy: (threadId: string, intent: number) =>
      (latest.get(threadId) ?? 0) > intent
        ? (latestModel.get(threadId) ?? null)
        : null,
    isPending: (threadId: string) => chains.has(threadId),
    whenSettled: (threadId: string) => chains.get(threadId) ?? Promise.resolve(),
  });
}

export const persistChatModelSelection = createChatModelSelectionPersistence();
