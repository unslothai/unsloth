// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const REMOTE_HISTORY_POLL_MS = 4_000;
/** The server answers 400 above this many ids (`_REVISION_THREADS_MAX`). */
const REVISION_IDS_PER_REQUEST = 50;

export type RemoteHistoryRevision = {
  revision: number;
  threads: Record<string, number>;
};

export type RemoteHistoryWatcher = {
  threadId?: () => string | null | undefined;
  /** False defers the change. */
  isIdle?: () => boolean;
  /** False keeps the change pending. */
  onThreadChanged?: () => Promise<boolean> | undefined;
};

export type RemoteHistorySyncDeps = {
  fetchRevision: (
    threadIds: readonly string[],
  ) => Promise<RemoteHistoryRevision | null>;
  onHistoryChanged: () => void;
  isVisible: () => boolean;
};

export type OwnHistoryWrite = {
  threadId: string;
  thread: readonly [before: number, after: number];
  history: readonly [before: number, after: number];
};

export type RemoteHistorySync = {
  watch: (watcher: RemoteHistoryWatcher) => () => void;
  poll: () => Promise<void>;
  watching: () => boolean;
  noteOwnWrite: (write: OwnHistoryWrite) => void;
};

type OwnSteps = Map<number, number>;

function addStep(steps: OwnSteps, [before, after]: readonly [number, number]) {
  if (after > before) steps.set(before, after);
}

function advance(steps: OwnSteps | undefined, from: number): number {
  let at = from;
  for (let next = steps?.get(at); next !== undefined; next = steps?.get(at)) {
    at = next;
  }
  if (steps) {
    for (const before of steps.keys()) if (before < at) steps.delete(before);
  }
  return at;
}

// Opened chats stay mounted and watched, so a long session exceeds one request.
async function fetchRevisions(
  fetchRevision: RemoteHistorySyncDeps["fetchRevision"],
  ids: readonly string[],
): Promise<RemoteHistoryRevision | null> {
  const requests = [fetchRevision(ids.slice(0, REVISION_IDS_PER_REQUEST))];
  for (
    let at = REVISION_IDS_PER_REQUEST;
    at < ids.length;
    at += REVISION_IDS_PER_REQUEST
  ) {
    requests.push(fetchRevision(ids.slice(at, at + REVISION_IDS_PER_REQUEST)));
  }
  // No prototype, so a chat id such as "__proto__" is stored like any other.
  const merged: RemoteHistoryRevision = {
    revision: 0,
    threads: Object.create(null),
  };
  for (const part of await Promise.all(requests)) {
    if (part === null) return null;
    merged.revision = Math.max(merged.revision, part.revision);
    Object.assign(merged.threads, part.threads);
  }
  return merged;
}

export function createRemoteHistorySync(
  deps: RemoteHistorySyncDeps,
): RemoteHistorySync {
  const watchers = new Map<
    RemoteHistoryWatcher,
    {
      threadId: string | null;
      revision: number | null;
      reading?: number;
      // Own writes skip re-reads only after sync: baselines may hold unseen writes.
      synced?: boolean;
    }
  >();
  let historyRevision: number | null = null;
  let historySynced = false;
  const historySteps: OwnSteps = new Map();
  const threadSteps = new Map<string, OwnSteps>();
  // Polls sent before an own write may return counters already passed.
  let ownWrites = 0;
  let inFlight: Promise<void> | null = null;
  let unsupported = false;

  const run = async () => {
    const ids = new Set<string>();
    for (const watcher of watchers.keys()) {
      const id = watcher.threadId?.();
      if (id) ids.add(id);
    }
    const writesAtSend = ownWrites;
    let result: RemoteHistoryRevision | null;
    try {
      result = await fetchRevisions(deps.fetchRevision, [...ids]);
    } catch {
      return;
    }
    if (result === null) {
      unsupported = true;
      return;
    }
    const overtaken = ownWrites !== writesAtSend;
    if (historyRevision !== null && historySynced) {
      historyRevision = advance(historySteps, historyRevision);
    }
    if (
      overtaken &&
      historyRevision !== null &&
      result.revision < historyRevision
    ) {
      // Stale: an own write passed it.
    } else {
      if (historyRevision !== null && result.revision !== historyRevision) {
        historySynced = true;
        deps.onHistoryChanged();
      }
      historyRevision = result.revision;
    }
    for (const [watcher, read] of watchers) {
      let seen = read;
      const id = watcher.threadId?.() ?? null;
      const revision = id ? result.threads[id] : undefined;
      if (!id || revision === undefined) {
        watchers.set(watcher, { threadId: id, revision: null });
        continue;
      }
      if (seen.threadId !== id || seen.revision === null) {
        watchers.set(watcher, { threadId: id, revision });
        continue;
      }
      const own = seen.synced
        ? advance(threadSteps.get(id), seen.revision)
        : seen.revision;
      if (own !== seen.revision) {
        seen = { ...seen, revision: own };
        watchers.set(watcher, seen);
      }
      if (seen.revision === revision) continue;
      if (overtaken && revision < own) continue;
      if (watcher.isIdle && !watcher.isIdle()) continue;
      const before = seen.revision;
      watchers.set(watcher, {
        threadId: id,
        revision,
        reading: revision,
        synced: seen.synced,
      });
      const applied = watcher.onThreadChanged?.();
      // No await: hung reads must not stall sidebar polls.
      void applied
        ?.catch(() => false)
        .then((ok) => {
          const now = watchers.get(watcher);
          if (now?.threadId !== id || now.reading !== revision) return;
          watchers.set(watcher, {
            threadId: id,
            revision: ok ? now.revision : before,
            synced: ok || now.synced,
          });
        });
    }
  };

  const poll = () => {
    if (unsupported || watchers.size === 0 || !deps.isVisible()) {
      return Promise.resolve();
    }
    inFlight ??= run().finally(() => {
      inFlight = null;
    });
    return inFlight;
  };

  return {
    watch(watcher) {
      watchers.set(watcher, { threadId: null, revision: null });
      return () => {
        watchers.delete(watcher);
        if (watchers.size === 0) {
          historyRevision = null;
          historySynced = false;
          historySteps.clear();
          threadSteps.clear();
        }
      };
    },
    poll,
    watching: () => watchers.size > 0 && !unsupported,
    noteOwnWrite({ threadId, thread, history }) {
      if (watchers.size === 0) return;
      ownWrites++;
      addStep(historySteps, history);
      if (historyRevision !== null && historySynced) {
        historyRevision = advance(historySteps, historyRevision);
      }
      const open = new Set<string>();
      for (const watcher of watchers.keys()) {
        const id = watcher.threadId?.();
        if (id) open.add(id);
      }
      for (const id of threadSteps.keys()) {
        if (!open.has(id)) threadSteps.delete(id);
      }
      if (!open.has(threadId)) return;
      let steps = threadSteps.get(threadId);
      if (!steps) threadSteps.set(threadId, (steps = new Map()));
      addStep(steps, thread);
      for (const [watcher, seen] of watchers) {
        if (
          seen.threadId !== threadId ||
          seen.revision === null ||
          !seen.synced
        ) {
          continue;
        }
        watchers.set(watcher, {
          ...seen,
          revision: advance(steps, seen.revision),
        });
      }
    },
  };
}
