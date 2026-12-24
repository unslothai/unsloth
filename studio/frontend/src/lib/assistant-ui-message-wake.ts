// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ThreadRuntimeImpl } from "@assistant-ui/core/internal";

type Message = { readonly id: string };
type Thread = {
  getState(): { readonly messages: readonly Message[]; getBranches(id: string): readonly string[] };
  subscribe(callback: () => void): () => void;
};
type MessagePath = { messageSelector: { type: string; messageId?: string } };
type Runtime = {
  _threadBinding: Thread;
  _getMessageRuntime(path: MessagePath, read: () => unknown): unknown;
};

/** True when `now` is `was` with a new version of its last message, which is all a streamed token does. */
export function onlyLastReplaced(was: readonly Message[], now: readonly Message[]): boolean {
  const last = now.length - 1;
  if (last < 0 || was.length !== now.length || was[last] === now[last] || was[last].id !== now[last].id) return false;
  for (let at = 0; at < last; at++) if (was[at] !== now[at]) return false;
  return true;
}

/**
 * Upstream, every message listens to its thread and rebuilds its state on each notification, so a
 * streamed token costs O(messages). Here one listener per thread wakes the last message alone when
 * only that one changed, and every message for anything else.
 */
export function wakeByMessage(thread: Thread): (id: string, wake: () => void) => () => void {
  const listeners = new Map<string, Set<() => void>>();
  let seen: readonly Message[] = [];
  let seenBranches: readonly string[] | undefined;
  let stop: (() => void) | null = null;
  const onThread = () => {
    const [was, wasBranches, core] = [seen, seenBranches, thread.getState()];
    seen = core.messages;
    const last = seen.at(-1)?.id;
    // A new array whenever a branch was added or removed there, or the whole history was imported again.
    seenBranches = last === undefined ? undefined : core.getBranches(last);
    if (last !== undefined && seenBranches === wasBranches && onlyLastReplaced(was, seen))
      for (const wake of listeners.get(last) ?? []) wake();
    else for (const own of listeners.values()) for (const wake of own) wake();
  };
  return (id, wake) => {
    const own = listeners.get(id) ?? new Set();
    listeners.set(id, own.add(wake));
    // It may have missed a change since it read its state: the next notification wakes everyone.
    seen = [];
    stop ??= thread.subscribe(onThread);
    return () => {
      own.delete(wake);
      if (own.size > 0 || listeners.get(id) !== own) return;
      listeners.delete(id);
      if (listeners.size > 0) return;
      stop?.();
      stop = null;
    };
  };
}

const wakers = new WeakMap<Thread, ReturnType<typeof wakeByMessage>>();

/** `thread` as the message `id` sees it: the same, except that it hears only what concerns it. */
function threadFor(thread: Thread, id: string): Thread {
  let waker = wakers.get(thread);
  if (!waker) wakers.set(thread, (waker = wakeByMessage(thread)));
  const subscribe = waker;
  return Object.create(thread, { subscribe: { value: (wake: () => void) => subscribe(id, wake) } });
}

const runtime = ThreadRuntimeImpl.prototype as unknown as Runtime;
const upstream = runtime._getMessageRuntime;
runtime._getMessageRuntime = function (path, read) {
  const id = path.messageSelector.messageId;
  if (id === undefined) return upstream.call(this, path, read);
  const own = Object.create(this, { _threadBinding: { value: threadFor(this._threadBinding, id) } });
  return upstream.call(own, path, read);
};
