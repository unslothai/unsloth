// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CHAT_HISTORY_UPDATED_EVENT,
  type ChatHistoryUpdatedDetail,
  getChatHistoryRevision,
  subscribeOwnChatHistoryWrites,
} from "../api/chat-api";
import { watchChatRevisions } from "../api/chat-watch-api";
import {
  REMOTE_HISTORY_POLL_MS,
  type RemoteHistoryRevision,
  type RemoteHistorySync,
  type RemoteHistoryWatcher,
  createRemoteHistorySync,
} from "./remote-history-sync";

/** The watch route rejects more ids than this with 400, which is not an "unsupported" server. */
const WATCH_THREAD_LIMIT = 50;
/** The server's keepalive comment is 15 s; a dead socket must resolve well after a live idle one. */
const WATCH_STALL_TIMEOUT_MS = 45_000;

let sync: RemoteHistorySync | null = null;
let timer: ReturnType<typeof setInterval> | null = null;
let detach: (() => void) | null = null;
let lastLocalEventAt = Number.NEGATIVE_INFINITY;
let dispatching = false;
// The stream cursor is the global revision, kept verbatim: a reset database may send one lower.
let watchCursor = 0;
// An older server has no watch route: stop asking for the rest of this page's life.
let watchUnsupported = false;
const activeWatchers = new Set<RemoteHistoryWatcher>();

function dispatchRemoteChange(): void {
  // This tab's own writes move the counter too; while it is busy, a chunk-style event is enough.
  const coalesce = Date.now() - lastLocalEventAt < 2 * REMOTE_HISTORY_POLL_MS;
  dispatching = true;
  try {
    window.dispatchEvent(
      new CustomEvent<ChatHistoryUpdatedDetail>(CHAT_HISTORY_UPDATED_EVENT, {
        detail: { coalesce },
      }),
    );
  } finally {
    dispatching = false;
  }
}

/** The ids the sync engine would ask for on its next poll, in registration order, capped. */
function watchedThreadIds(): string[] {
  const ids = new Set<string>();
  for (const watcher of activeWatchers) {
    const id = watcher.threadId?.();
    if (id) ids.add(id);
  }
  return [...ids].slice(0, WATCH_THREAD_LIMIT);
}

function start(current: RemoteHistorySync): void {
  let controller: AbortController | null = null;
  let attachedKey: string | null = null;
  let attached = false;
  let generation = 0;
  let stall: ReturnType<typeof setTimeout> | null = null;

  const clearStall = () => {
    if (stall !== null) {
      clearTimeout(stall);
      stall = null;
    }
  };

  const stopWatch = () => {
    clearStall();
    generation += 1;
    controller?.abort();
    controller = null;
  };

  const ensureWatch = () => {
    if (watchUnsupported) return;
    const ids = watchedThreadIds();
    const key = ids.join("\n");
    if (controller !== null) {
      if (key === attachedKey) return;
      stopWatch();
    } else if (attached && key === attachedKey) {
      // A finished stream stays finished until the ids change; Task 6 adds the reconnect.
      return;
    }
    attached = true;
    attachedKey = key;
    const abort = new AbortController();
    controller = abort;
    const mine = ++generation;
    const alive = () => generation === mine && !abort.signal.aborted;
    const armStall = () => {
      clearStall();
      stall = setTimeout(() => {
        if (generation === mine) abort.abort();
      }, WATCH_STALL_TIMEOUT_MS);
    };
    armStall();
    void watchChatRevisions({
      threadIds: ids,
      after: watchCursor,
      signal: abort.signal,
      onFrame: (frame: RemoteHistoryRevision) => {
        if (!alive()) return;
        // The stream is a trigger only: the existing engine still owns fetching and suppression.
        watchCursor = frame.revision;
        armStall();
        void current.poll();
      },
    })
      .then((result) => {
        if (!alive()) return;
        clearStall();
        controller = null;
        if (result === "unsupported") watchUnsupported = true;
      })
      .catch(() => {
        if (!alive()) return;
        clearStall();
        controller = null;
      });
  };

  const poll = () => {
    ensureWatch();
    void current.poll();
  };
  const onVisible = () => {
    if (document.visibilityState === "visible") poll();
  };
  const onLocal = () => {
    if (!dispatching) lastLocalEventAt = Date.now();
  };
  window.addEventListener("focus", poll);
  window.addEventListener("online", poll);
  window.addEventListener("pageshow", poll);
  window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, onLocal);
  document.addEventListener("visibilitychange", onVisible);
  const unsubscribeOwn = subscribeOwnChatHistoryWrites(current.noteOwnWrite);
  timer = setInterval(poll, REMOTE_HISTORY_POLL_MS);
  detach = () => {
    stopWatch();
    unsubscribeOwn();
    window.removeEventListener("focus", poll);
    window.removeEventListener("online", poll);
    window.removeEventListener("pageshow", poll);
    window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, onLocal);
    document.removeEventListener("visibilitychange", onVisible);
    if (timer !== null) clearInterval(timer);
    timer = null;
  };
  poll();
}

/** Picks up chat writes made on another device: the sidebar refreshes, the open thread re-reads. */
export function watchRemoteHistory(watcher: RemoteHistoryWatcher): () => void {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return () => {};
  }
  sync ??= createRemoteHistorySync({
    fetchRevision: (threadIds) => getChatHistoryRevision(threadIds),
    onHistoryChanged: dispatchRemoteChange,
    isVisible: () => document.visibilityState !== "hidden",
  });
  const current = sync;
  const unwatch = current.watch(watcher);
  activeWatchers.add(watcher);
  if (detach === null) start(current);
  return () => {
    activeWatchers.delete(watcher);
    unwatch();
    if (!current.watching()) {
      detach?.();
      detach = null;
    }
  };
}
