// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import * as eventShare from "../src/features/claw/event-share.ts";
import * as events from "../src/features/claw/events.ts";
import { createTellOnce } from "../src/features/claw/tell-once.ts";
import type { ClawEvent, ClawStatus } from "../src/features/claw/types.ts";
import { openStreamResponse } from "../src/lib/open-stream-response.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();
const settle = (ms = 5) => new Promise((resolve) => setTimeout(resolve, ms));

class FakeChannel {
  static all = new Set<FakeChannel>();
  onmessage: ((event: MessageEvent) => void) | null = null;
  constructor() {
    FakeChannel.all.add(this);
  }
  postMessage(data: unknown) {
    const copy = structuredClone(data);
    for (const other of FakeChannel.all) {
      if (other !== this) queueMicrotask(() => other.onmessage?.({ data: copy } as MessageEvent));
    }
  }
  close() {
    FakeChannel.all.delete(this);
  }
}

function fakeLocks() {
  const held = new Set<string>();
  const waiting: { name: string; start: () => void }[] = [];
  const request = async (name: string, options: LockOptions, run: (lock: unknown) => unknown) => {
    if (held.has(name)) {
      if (options.ifAvailable) return run(null);
      await new Promise<void>((start, stop) => {
        const entry = { name, start };
        waiting.push(entry);
        options.signal?.addEventListener("abort", () => {
          if (!waiting.includes(entry)) return;
          waiting.splice(waiting.indexOf(entry), 1);
          stop(options.signal?.reason);
        });
      });
    }
    held.add(name);
    try {
      return await run({ name });
    } finally {
      held.delete(name);
      const next = waiting.findIndex((entry) => entry.name === name);
      if (next >= 0) waiting.splice(next, 1)[0].start();
    }
  };
  return { request } as unknown as Pick<LockManager, "request">;
}

type Store = typeof import("../src/features/claw/store.ts");

function browser({ shared = true } = {}) {
  const locks = fakeLocks();
  const server = { seq: 3, configured: true, log: [] as ClawEvent[], streams: 0, opened: [] as number[], wake: new Set<() => void>() };
  const status = () =>
    ({ configured: server.configured, running: false, events_seq: server.seq, approvals: [], queue: [], notices: [], turn: {} }) as unknown as ClawStatus;
  const emit = (type: string) => {
    server.log.push({ seq: ++server.seq, type, text: type });
    for (const wake of server.wake) wake();
  };
  const tab = () => {
    const stop = new AbortController();
    const { useClawStore, followClawEvents, onClawEffect, refreshClawStatus } = loadWithStubs<Store>(
      new URL("../src/features/claw/store.ts", import.meta.url),
      {
        zustand,
        "@/features/auth": {
          AUTH_SESSION_CLEARED_EVENT: "cleared",
          getAuthSessionEpoch: () => 1,
          authFetch: async (url: string, { method, signal }: { method: string; signal: AbortSignal }) => {
            assert.equal(method, "POST");
            const after = Number(url.split("after=")[1]);
            server.opened.push(after);
            return { ok: true, body: { after, signal } };
          },
        },
        "@/lib/open-stream-response": { openStreamResponse },
        "@/lib/sse-json-events": {
          readSseJsonEvents: async function* ({ after, signal }: { after: number; signal: AbortSignal }) {
            let sent = after;
            server.streams += 1;
            try {
              while (!signal.aborted) {
                for (const event of server.log.filter((one) => (one.seq as number) > sent)) {
                  sent = event.seq as number;
                  yield event;
                }
                await new Promise<void>((resolve) => {
                  server.wake.add(resolve);
                  signal.addEventListener("abort", () => resolve());
                });
              }
            } finally {
              server.streams -= 1;
            }
          },
        },
        "@/lib/thread-open-prefetch": { expectThreadOpen: () => undefined },
        "./api": { CLAW_API: "/api/claw", getClawStatus: async () => status() },
        "./event-share": {
          ...eventShare,
          createEventShare: (receive: (message: eventShare.SharedMessage) => void) =>
            eventShare.createEventShare(
              receive,
              shared ? { channel: new FakeChannel() as unknown as BroadcastChannel, locks } : { channel: null, locks: null },
            ),
        },
        "./events": events,
      },
    );
    const got: number[] = [];
    onClawEffect((_, event) => event && got.push(event.seq as number));
    void followClawEvents(stop.signal);
    return { got, close: () => stop.abort(), store: useClawStore, refresh: refreshClawStatus };
  };
  return { server, emit, tab };
}

test("one tab holds the stream, every tab hears each event once, and the next takes over where it ended", async () => {
  const { server, emit, tab } = browser();
  const tabs = [tab(), tab(), tab()];
  await settle();
  assert.equal(server.streams, 1);
  emit("jobs_changed");
  await settle();
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4], [4]]);
  assert.deepEqual(tabs.map(({ store }) => store.getState().connection), ["open", "open", "open"]);

  tabs[0].close();
  emit("jobs_changed");
  await settle();
  emit("jobs_changed");
  await settle();
  assert.equal(server.streams, 1);
  assert.deepEqual(server.opened, [3, 4]);
  assert.deepEqual(tabs.slice(1).map(({ got }) => got), [[4, 5, 6], [4, 5, 6]]);
  for (const { close } of tabs) close();
  await settle();
  assert.equal(server.streams, 0);
});

test("an agent that was never started opens no stream, and starting it in one tab opens one for all", async () => {
  const { server, emit, tab } = browser();
  server.configured = false;
  const tabs = [tab(), tab()];
  await settle();
  assert.deepEqual([server.streams, server.opened], [0, []]);
  server.configured = true;
  await tabs[1].refresh();
  await settle();
  assert.equal(server.streams, 1);
  emit("jobs_changed");
  await settle();
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4]]);
  server.configured = false;
  await Promise.all(tabs.map(({ refresh }) => refresh()));
  await settle();
  assert.equal(server.streams, 0);
  for (const { close } of tabs) close();
});

test("without Web Locks each tab has its own stream", async () => {
  const { server, emit, tab } = browser({ shared: false });
  const tabs = [tab(), tab()];
  await settle();
  assert.equal(server.streams, 2);
  emit("jobs_changed");
  await settle();
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4]]);
  for (const { close } of tabs) close();
});

test("the cursor skips a repeat, reports a gap and starts over with the server", () => {
  const cursor = eventShare.createEventCursor();
  const take = (seq: number) => cursor.take({ type: "status", seq });
  assert.equal(cursor.align(10), false);
  assert.deepEqual([take(11), take(11), take(14), take(12)], ["new", "seen", "missed", "seen"]);
  assert.equal(cursor.take({ type: "ping", seq: 2 }), "new");
  assert.equal(cursor.align(20), false);
  assert.equal(cursor.seq, 14);
  assert.equal(cursor.align(1), true);
  assert.equal(take(2), "new");
});

test("one tab tells the owner: the one in focus, or any one when none is", async () => {
  const locks = fakeLocks();
  const told: string[] = [];
  const tab = (name: string, rank: number) => {
    const { tell } = createTellOnce({ channel: new FakeChannel() as unknown as BroadcastChannel, locks }, () => rank);
    return (key: string) => tell(key, () => told.push(`${name} ${key}`));
  };
  const hidden = [tab("a", 2), tab("b", 2)];
  const focused = tab("c", 0);
  for (const tell of [...hidden, focused]) tell("one");
  for (const tell of hidden) tell("two");
  await settle(400);
  assert.deepEqual(told, ["c one", "a two"]);
});
