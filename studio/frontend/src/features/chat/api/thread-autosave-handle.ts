// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Registry of in-flight thread autosaves, so a durable-run creation can wait for
 * the user message it references to actually be persisted.
 *
 * Previously only the FIRST save per thread was tracked (and only for 250ms),
 * so on an existing thread `awaitFirstSave` returned immediately while the
 * message save was still queued behind the autosave chain. The run POST then
 * hit `create_run`'s `userMessageId must identify a user message in the thread`
 * 400 and silently fell back to the non-durable legacy stream.
 */
export const FIRST_THREAD_SAVE_TIMEOUT_MS = 250;
export const PENDING_SAVES_TIMEOUT_MS = 2000;

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

type SaveRunningReply = (threadId: string) => Promise<void> | undefined;

export type ThreadAutosaveHandle = {
  registerSave(threadId: string, promise: Promise<void>): Promise<void>;
  registerFirstSave(threadId: string, promise: Promise<void>): Promise<void>;
  awaitFirstSave(threadId: string | undefined): Promise<void>;
  awaitPendingSaves(
    threadId: string | undefined,
    budgetMs?: number,
  ): Promise<void>;
  registerReplySave(save: SaveRunningReply): () => void;
  saveReply(threadId: string | undefined): Promise<void>;
};

const pendingThreadSaves = new Map<string, Set<Promise<void>>>();
const replySavers = new Set<SaveRunningReply>();

export const ThreadAutosaveHandle: ThreadAutosaveHandle = {
  registerSave(threadId, promise) {
    // Swallow rejections at registration: a failed save is reported by the
    // autosave caller, and waiters must not throw on it.
    const trackedPromise = promise.catch(() => {});
    let set = pendingThreadSaves.get(threadId);
    if (!set) {
      set = new Set();
      pendingThreadSaves.set(threadId, set);
    }
    set.add(trackedPromise);
    void trackedPromise.finally(() => {
      set.delete(trackedPromise);
      if (set.size === 0 && pendingThreadSaves.get(threadId) === set) {
        pendingThreadSaves.delete(threadId);
      }
    });
    return trackedPromise;
  },

  registerFirstSave(threadId, promise) {
    // Close over the exported handle, not `this`: callers may detach these.
    return ThreadAutosaveHandle.registerSave(threadId, promise);
  },

  async awaitFirstSave(threadId) {
    await ThreadAutosaveHandle.awaitPendingSaves(
      threadId,
      FIRST_THREAD_SAVE_TIMEOUT_MS,
    );
  },

  registerReplySave(save) {
    replySavers.add(save);
    return () => {
      replySavers.delete(save);
    };
  },

  async saveReply(threadId) {
    if (!threadId) {
      return;
    }
    await Promise.all([...replySavers].map((save) => save(threadId)));
  },

  async awaitPendingSaves(threadId, budgetMs = PENDING_SAVES_TIMEOUT_MS) {
    if (!threadId) {
      return;
    }
    const pending = pendingThreadSaves.get(threadId);
    if (!pending || pending.size === 0) {
      return;
    }
    // Snapshot: saves queued while waiting are the next run's problem, not this one's.
    await Promise.race([
      Promise.allSettled([...pending]),
      wait(budgetMs),
    ]);
  },
};

export function useThreadAutosaveHandle(): ThreadAutosaveHandle {
  return ThreadAutosaveHandle;
}
