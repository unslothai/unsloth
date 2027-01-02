// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import * as eventShare from "../src/features/claw/event-share.ts";
import * as eventState from "../src/features/claw/event-state.ts";
import { createTellOnce } from "../src/features/claw/tell-once.ts";
import type { ClawEvent } from "../src/features/claw/types.ts";
import { openStreamResponse } from "../src/lib/open-stream-response.ts";
import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();
registerBundlerResolver();
const events = await import("../src/features/claw/events.ts");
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
  const last = new Map<string, Promise<unknown>>();
  const request = (name: string, options: LockOptions, run: (lock: unknown) => unknown) => {
    const before = last.get(name);
    if (before && options.ifAvailable) return run(null);
    const turn = (async () => {
      await before;
      options.signal?.throwIfAborted();
      return run({ name });
    })();
    const done: Promise<unknown> = turn.catch(() => undefined).then(() => last.get(name) === done && last.delete(name));
    last.set(name, done);
    return turn;
  };
  return { request } as unknown as Pick<LockManager, "request">;
}

type Store = typeof import("../src/features/claw/store.ts");
type Follow = typeof import("../src/features/claw/follow-events.ts");

function browser({ shared = true } = {}) {
  const locks = fakeLocks();
  const server = {
    seq: 3,
    configured: true,
    log: [] as ClawEvent[],
    streams: 0,
    opened: [] as number[],
    changed: new EventTarget(),
  };
  const status = async () =>
    ({ configured: server.configured, events_seq: server.seq, approvals: [], queue: [], notices: [] });
  const emit = async () => {
    server.log.push({ seq: ++server.seq, type: "jobs_changed" });
    server.changed.dispatchEvent(new Event("event"));
    await settle();
  };
  const tab = () => {
    const stop = new AbortController();
    const api = { CLAW_API: "/api/claw", getClawStatus: status };
    const auth = { AUTH_SESSION_CLEARED_EVENT: "cleared", getAuthSessionEpoch: () => 1 };
    const store = loadWithStubs<Store>(new URL("../src/features/claw/store.ts", import.meta.url), {
      zustand,
      "@/features/auth": auth,
      "./status-api": api,
      "./event-state": eventState,
    });
    const { useClawStore, onClawEffect, refreshClawStatus } = store;
    const { followClawEvents } = loadWithStubs<Follow>(
      new URL("../src/features/claw/follow-events.ts", import.meta.url),
      {
        "@/features/auth": {
          ...auth,
          authFetch: async (url: string, { signal }: { signal: AbortSignal }) => {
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
                await new Promise((resolve) => {
                  server.changed.addEventListener("event", resolve, { once: true });
                  signal.addEventListener("abort", resolve);
                });
              }
            } finally {
              server.streams -= 1;
            }
          },
        },
        "@/lib/thread-open-prefetch": { expectThreadOpen: () => undefined },
        "./status-api": api,
        "./events": events,
        "./event-share": {
          ...eventShare,
          createEventShare: (receive: (message: eventShare.SharedMessage) => void) =>
            eventShare.createEventShare(receive, {
              channel: shared ? (new FakeChannel() as unknown as BroadcastChannel) : null,
              locks: shared ? locks : null,
            }),
        },
        "./store": store,
      },
    );
    const got: number[] = [];
    onClawEffect((_, event) => event && got.push(event.seq as number));
    void followClawEvents(stop.signal);
    return { got, close: () => stop.abort(), store: useClawStore, refresh: refreshClawStatus };
  };
  const open = async (count: number) => {
    const tabs = Array.from({ length: count }, tab);
    await settle();
    return tabs;
  };
  return { server, emit, open };
}

test("one tab holds the stream, all hear each event once, the next takes over where it ended", async () => {
  const { server, emit, open } = browser();
  const tabs = await open(3);
  assert.equal(server.streams, 1);
  await emit();
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4], [4]]);
  assert.deepEqual(tabs.map(({ store }) => store.getState().connection), ["open", "open", "open"]);

  tabs[0].close();
  await emit();
  await emit();
  assert.deepEqual([server.streams, server.opened], [1, [3, 4]]);
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4, 5, 6], [4, 5, 6]]);
  for (const { close } of tabs) close();
  await settle();
  assert.equal(server.streams, 0);
});

test("an agent that was never started opens no stream, and starting it in one tab opens one", async () => {
  const { server, emit, open } = browser();
  server.configured = false;
  const tabs = await open(2);
  assert.deepEqual(server.opened, []);
  server.configured = true;
  await tabs[1].refresh();
  await settle();
  assert.equal(server.streams, 1);
  await emit();
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4]]);
  for (const { close } of tabs) close();
});

test("without Web Locks each tab has its own stream", async () => {
  const { server, emit, open } = browser({ shared: false });
  const tabs = await open(2);
  assert.equal(server.streams, 2);
  await emit();
  assert.deepEqual(tabs.map(({ got }) => got), [[4], [4]]);
  for (const { close } of tabs) close();
});

test("the cursor skips a repeat, reports a gap and starts over with the server", () => {
  const cursor = eventShare.createEventCursor();
  const take = (seq: number) => cursor.take({ type: "status", seq });
  assert.equal(cursor.align(10), false);
  assert.deepEqual([take(11), take(11), take(14), take(12)], ["new", "seen", "missed", "seen"]);
  assert.equal(cursor.take({ type: "ping", seq: 2 }), "new");
  assert.equal(cursor.align(1), true);
  assert.equal(take(2), "new");
});

test("one tab tells the owner: the one in focus, or any one when none is", async () => {
  const locks = fakeLocks();
  const told: string[] = [];
  const tab = (name: string, rank: number) => {
    const channel = new FakeChannel() as unknown as BroadcastChannel;
    const { tell } = createTellOnce({ channel, locks }, () => rank);
    return (key: string) => tell(key, () => told.push(`${name} ${key}`));
  };
  const [a, b, focused] = [tab("a", 2), tab("b", 2), tab("c", 0)];
  for (const tell of [a, b, focused]) tell("one");
  for (const tell of [a, b]) tell("two");
  await settle(400);
  assert.deepEqual(told, ["c one", "a two"]);
});
