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
/** A stream we did not stop gets retried, backing off from this delay. */
const WATCH_RECONNECT_MIN_MS = 15_000;
const WATCH_RECONNECT_MAX_MS = 60_000;

type StopReason = "hidden" | "detach" | "ids";

type AttachCause = {
  abortedByUs: boolean;
  stopReason: StopReason | null;
};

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
  let generation = 0;
  let stall: ReturnType<typeof setTimeout> | null = null;
  let reconnect: ReturnType<typeof setTimeout> | null = null;
  let reconnectDelayMs = 0;
  // Per generation: a stream this module aborted is not a dead stream to retry.
  let cause: AttachCause = { abortedByUs: false, stopReason: null };

  const hidden = () => document.visibilityState === "hidden";

  const clearStall = () => {
    if (stall !== null) {
      clearTimeout(stall);
      stall = null;
    }
  };

  const clearReconnect = () => {
    if (reconnect !== null) {
      clearTimeout(reconnect);
      reconnect = null;
    }
  };

  /** The one teardown path: hide, detach and an id change all stop here. */
  const stopWatch = (reason: StopReason) => {
    clearStall();
    clearReconnect();
    cause.abortedByUs = true;
    cause.stopReason = reason;
    generation += 1;
    const abort = controller;
    controller = null;
    attachedKey = null;
    abort?.abort();
  };

  const scheduleReconnect = () => {
    if (watchUnsupported || reconnect !== null) return;
    reconnectDelayMs =
      reconnectDelayMs === 0
        ? WATCH_RECONNECT_MIN_MS
        : Math.min(reconnectDelayMs * 2, WATCH_RECONNECT_MAX_MS);
    // Never reopen from the settle handler itself: the interval keeps polling meanwhile.
    reconnect = setTimeout(() => {
      reconnect = null;
      ensureWatch();
    }, reconnectDelayMs);
  };

  const ensureWatch = () => {
    if (watchUnsupported || hidden()) return;
    const ids = watchedThreadIds();
    const key = ids.join("\n");
    if (reconnect !== null) {
      // The same ids wait out the backoff; new ids are worth attaching at once.
      if (key === attachedKey) return;
      clearReconnect();
      reconnectDelayMs = 0;
    }
    if (controller !== null) {
      if (key === attachedKey) return;
      stopWatch("ids");
    }
    attachedKey = key;
    const abort = new AbortController();
    controller = abort;
    const mine = ++generation;
    const mineCause: AttachCause = { abortedByUs: false, stopReason: null };
    cause = mineCause;
    const alive = () => generation === mine && !abort.signal.aborted;
    const armStall = () => {
      clearStall();
      stall = setTimeout(() => {
        stall = null;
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
        reconnectDelayMs = 0;
        armStall();
        void current.poll();
      },
    })
      .then(
        (result) => {
          if (generation !== mine || mineCause.abortedByUs) return;
          if (result === "unsupported") {
            watchUnsupported = true;
            return;
          }
          scheduleReconnect();
        },
        () => {
          if (generation !== mine || mineCause.abortedByUs) return;
          scheduleReconnect();
        },
      )
      .finally(() => {
        // A stall abort makes alive() false; its state must still be cleared.
        if (generation !== mine) return;
        clearStall();
        if (controller === abort) controller = null;
      });
  };

  const poll = () => {
    ensureWatch();
    void current.poll();
  };
  const onVisible = () => {
    if (hidden()) {
      stopWatch("hidden");
      return;
    }
    poll();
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
    stopWatch("detach");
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
