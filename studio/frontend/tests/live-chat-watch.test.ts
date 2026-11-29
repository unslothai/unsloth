// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { afterEach } from "node:test";

import * as sseJsonEvents from "../src/lib/sse-json-events.ts";
import type { RemoteHistoryRevision } from "../src/features/chat/utils/remote-history-sync.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type ChatWatchApi = {
  watchChatRevisions: (opts: {
    threadIds: string[];
    after: number;
    signal: AbortSignal;
    onFrame: (frame: RemoteHistoryRevision) => void;
  }) => Promise<"closed" | "unsupported">;
};

const { watchChatRevisions } = loadWithStubs<ChatWatchApi>(
  new URL("../src/features/chat/api/chat-watch-api.ts", import.meta.url),
  {
    "@/features/auth": {
      authFetch: (input: RequestInfo | URL, init?: RequestInit) =>
        globalThis.fetch(input, init),
    },
    "@/lib/sse-json-events": sseJsonEvents,
  },
);

type SeenRequest = {
  url: string;
  method: string | undefined;
  headers: Headers;
  signal: AbortSignal | null | undefined;
};

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

function installFetch(
  handler: (request: SeenRequest) => Response,
): SeenRequest[] {
  const seen: SeenRequest[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const request: SeenRequest = {
      url: String(input),
      method: init?.method,
      headers: new Headers(init?.headers),
      signal: init?.signal,
    };
    seen.push(request);
    return handler(request);
  }) as typeof fetch;
  return seen;
}

function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) controller.enqueue(encoder.encode(frame));
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

test("forwards each frame in order and asks for every thread id after the cursor", async () => {
  const seen = installFetch(() =>
    sseResponse([
      'data: {"revision":8,"threads":{"a":8,"b":3}}\n\n',
      'data: {"revision":9,"threads":{"a":9,"b":3}}\n\n',
    ]),
  );
  const frames: RemoteHistoryRevision[] = [];
  const controller = new AbortController();

  const result = await watchChatRevisions({
    threadIds: ["a", "b"],
    after: 7,
    signal: controller.signal,
    onFrame: (frame) => frames.push(frame),
  });

  assert.equal(result, "closed");
  assert.deepEqual(frames, [
    { revision: 8, threads: { a: 8, b: 3 } },
    { revision: 9, threads: { a: 9, b: 3 } },
  ]);
  assert.equal(seen.length, 1);
  const url = new URL(seen[0].url, "http://studio.test");
  assert.equal(url.pathname, "/api/chat/watch");
  assert.deepEqual(url.searchParams.getAll("threadId"), ["a", "b"]);
  assert.equal(url.searchParams.get("after"), "7");
  assert.equal(seen[0].method, "POST");
  assert.equal(seen[0].headers.get("accept"), "text/event-stream");
  assert.equal(seen[0].signal, controller.signal);
});

test("an empty thread list watches globally, without a threadId param", async () => {
  const seen = installFetch(() =>
    sseResponse(['data: {"revision":4,"threads":{}}\n\n']),
  );
  const frames: RemoteHistoryRevision[] = [];

  const result = await watchChatRevisions({
    threadIds: [],
    after: -1,
    signal: new AbortController().signal,
    onFrame: (frame) => frames.push(frame),
  });

  assert.equal(result, "closed");
  assert.deepEqual(frames, [{ revision: 4, threads: {} }]);
  assert.equal(seen.length, 1);
  const url = new URL(seen[0].url, "http://studio.test");
  assert.equal(url.pathname, "/api/chat/watch");
  assert.deepEqual(url.searchParams.getAll("threadId"), []);
  // A negative sentinel cursor must not reach the server, which would 422.
  assert.equal(url.searchParams.get("after"), "0");
});

test("a server error resolves closed instead of throwing", async () => {
  const seen = installFetch(() => new Response(null, { status: 500 }));
  let frames = 0;

  const result = await watchChatRevisions({
    threadIds: ["a"],
    after: 1,
    signal: new AbortController().signal,
    onFrame: () => {
      frames += 1;
    },
  });

  assert.equal(result, "closed");
  assert.equal(frames, 0);
  assert.equal(seen.length, 1);
});

test("a transport failure resolves closed instead of throwing", async () => {
  globalThis.fetch = (async () => {
    throw new TypeError("fetch failed");
  }) as typeof fetch;

  const result = await watchChatRevisions({
    threadIds: ["a"],
    after: 1,
    signal: new AbortController().signal,
    onFrame: () => {},
  });

  assert.equal(result, "closed");
});

test("a fetch rejected by an abort resolves closed", async () => {
  const controller = new AbortController();
  controller.abort();
  globalThis.fetch = (async () => {
    throw new DOMException("Aborted", "AbortError");
  }) as typeof fetch;

  const result = await watchChatRevisions({
    threadIds: ["a"],
    after: 1,
    signal: controller.signal,
    onFrame: () => {},
  });

  assert.equal(result, "closed");
});

test("an older hub answers 404 or 405, so the watch reports unsupported", async () => {
  for (const status of [404, 405]) {
    const seen = installFetch(() => new Response(null, { status }));
    let frames = 0;

    const result = await watchChatRevisions({
      threadIds: ["a"],
      after: 1,
      signal: new AbortController().signal,
      onFrame: () => {
        frames += 1;
      },
    });

    assert.equal(result, "unsupported", `status ${status}`);
    assert.equal(frames, 0, `status ${status} must not forward frames`);
    assert.equal(seen.length, 1);
  }
});

type WatchOptions = {
  threadIds: string[];
  after: number;
  signal: AbortSignal;
  onFrame: (frame: RemoteHistoryRevision) => void;
};

type Attach = WatchOptions & {
  resolve: (result: "closed" | "unsupported") => void;
};

type RemoteWatchModule = {
  watchRemoteHistory: (watcher: {
    threadId?: () => string | null | undefined;
  }) => () => void;
};

type WatchEnv = {
  listeners: Map<string, () => void>;
  interval: (() => void) | null;
  intervalMs: number;
  intervalCleared: boolean;
  timeoutDelays: number[];
};

const nativeSetInterval = globalThis.setInterval;
const nativeClearInterval = globalThis.clearInterval;
const nativeSetTimeout = globalThis.setTimeout;
const nativeClearTimeout = globalThis.clearTimeout;
const hadWindow = "window" in globalThis;
const hadDocument = "document" in globalThis;
const originalWindow = (globalThis as unknown as Record<string, unknown>)
  .window;
const originalDocument = (globalThis as unknown as Record<string, unknown>)
  .document;

let watchCleanups: (() => void)[] = [];

afterEach(() => {
  for (const cleanup of watchCleanups.splice(0)) cleanup();
  globalThis.setInterval = nativeSetInterval;
  globalThis.clearInterval = nativeClearInterval;
  globalThis.setTimeout = nativeSetTimeout;
  globalThis.clearTimeout = nativeClearTimeout;
  const globals = globalThis as unknown as Record<string, unknown>;
  if (hadWindow) globals.window = originalWindow;
  else delete globals.window;
  if (hadDocument) globals.document = originalDocument;
  else delete globals.document;
});

function installDom(): WatchEnv {
  const env: WatchEnv = {
    listeners: new Map(),
    interval: null,
    intervalMs: 0,
    intervalCleared: false,
    timeoutDelays: [],
  };
  const globals = globalThis as unknown as Record<string, unknown>;
  globals.window = {
    addEventListener: (type: string, listener: () => void) => {
      env.listeners.set(type, listener);
    },
    removeEventListener: (type: string) => {
      env.listeners.delete(type);
    },
    dispatchEvent: () => true,
  };
  globals.document = {
    visibilityState: "visible",
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  globalThis.setInterval = ((listener: () => void, ms?: number) => {
    env.interval = listener;
    env.intervalMs = Number(ms);
    return 1 as unknown as ReturnType<typeof setInterval>;
  }) as typeof setInterval;
  globalThis.clearInterval = (() => {
    env.intervalCleared = true;
  }) as typeof clearInterval;
  globalThis.setTimeout = ((_listener: () => void, ms?: number) => {
    env.timeoutDelays.push(Number(ms));
    return env.timeoutDelays.length as unknown as ReturnType<typeof setTimeout>;
  }) as typeof setTimeout;
  globalThis.clearTimeout = (() => {}) as typeof clearTimeout;
  return env;
}

function loadRemoteWatch() {
  const attaches: Attach[] = [];
  const polls = { count: 0 };
  const watched = new Set<unknown>();
  const sync = {
    watch(watcher: unknown) {
      watched.add(watcher);
      return () => {
        watched.delete(watcher);
      };
    },
    poll: async () => {
      polls.count += 1;
    },
    watching: () => watched.size > 0,
    noteOwnWrite: () => {},
  };
  const mod = loadWithStubs<RemoteWatchModule>(
    new URL("../src/features/chat/utils/remote-history-watch.ts", import.meta.url),
    {
      "../api/chat-api": {
        CHAT_HISTORY_UPDATED_EVENT: "chat-history-updated",
        getChatHistoryRevision: async () => null,
        subscribeOwnChatHistoryWrites: () => () => {},
      },
      "../api/chat-watch-api": {
        watchChatRevisions: (opts: WatchOptions) =>
          new Promise<"closed" | "unsupported">((resolve) => {
            attaches.push({ ...opts, resolve });
          }),
      },
      "./remote-history-sync": {
        REMOTE_HISTORY_POLL_MS: 4_000,
        createRemoteHistorySync: () => sync,
      },
    },
  );
  return { mod, attaches, polls };
}

function watch(
  mod: RemoteWatchModule,
  watcher: { threadId?: () => string | null | undefined },
): () => void {
  const unwatch = mod.watchRemoteHistory(watcher);
  watchCleanups.push(unwatch);
  return unwatch;
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

test("each pushed frame runs the existing poll exactly once", () => {
  installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  assert.equal(attaches.length, 1);
  assert.equal(polls.count, 1, "the start still takes its own baseline read");

  attaches[0].onFrame({ revision: 3, threads: { a: 3 } });
  assert.equal(polls.count, 2);
  attaches[0].onFrame({ revision: 4, threads: { a: 4 } });
  assert.equal(polls.count, 3);
});

test("an unsupported watch stops trying for the session", async () => {
  const env = installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  attaches[0].resolve("unsupported");
  await settle();
  const before = polls.count;
  env.interval?.();
  await settle();

  assert.equal(attaches.length, 1, "an older server was asked again");
  assert.ok(polls.count > before, "the fallback interval stopped");
});

test("a closed stream leaves the fallback interval running", async () => {
  const env = installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  attaches[0].resolve("closed");
  await settle();
  assert.equal(env.intervalCleared, false);
  assert.ok(env.interval !== null, "the interval was registered");
  assert.equal(env.intervalMs, 4_000);

  const before = polls.count;
  env.interval?.();
  await settle();
  assert.equal(polls.count, before + 1);
  assert.equal(attaches.length, 1, "a closed stream reopened without a new id");
});

test("an unchanged attach seeds the cursor from the last frame, so it stays silent", async () => {
  const env = installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  let open = "a";
  watch(mod, { threadId: () => open });

  attaches[0].onFrame({ revision: 5, threads: { a: 5 } });
  assert.equal(polls.count, 2);

  open = "b";
  env.interval?.();
  await settle();

  assert.equal(attaches.length, 2);
  assert.deepEqual(attaches[1].threadIds, ["b"]);
  assert.equal(attaches[1].after, 5);
  assert.equal(polls.count, 3, "the attach added a poll of its own");
  assert.ok(attaches[0].signal.aborted, "the old watch outlived its ids");
});

test("the cursor adopts a lower frame revision verbatim", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  let open = "a";
  watch(mod, { threadId: () => open });

  attaches[0].onFrame({ revision: 9, threads: { a: 9 } });
  attaches[0].onFrame({ revision: 4, threads: { a: 4 } });
  open = "b";
  env.interval?.();
  await settle();

  assert.equal(attaches.length, 2);
  assert.equal(
    attaches[1].after,
    4,
    "a reset database's lower revision must not be raised to the old cursor",
  );
});

test("more than fifty watched ids are truncated to the server's cap", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  watch(mod, { threadId: () => "t0" });
  for (let i = 1; i < 51; i += 1) {
    watch(mod, { threadId: () => `t${i}` });
  }

  env.interval?.();
  await settle();

  const last = attaches.at(-1);
  assert.ok(last);
  assert.equal(last.threadIds.length, 50);
  assert.equal(last.threadIds[0], "t0");
  assert.equal(last.threadIds.at(-1), "t49");
});

test("a watcher with no thread id opens the global watch with no ids", () => {
  installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  watch(mod, {});

  assert.equal(attaches.length, 1);
  assert.deepEqual(attaches[0].threadIds, []);
  assert.equal(attaches[0].after, 0);
  assert.equal(polls.count, 1);
});

test("the stall timeout sits well above the server's keepalive", () => {
  const env = installDom();
  const { mod } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  assert.deepEqual(env.timeoutDelays, [45_000]);
});

test("detaching aborts the open stream and clears the interval", () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  const unwatch = watch(mod, { threadId: () => "a" });

  unwatch();
  assert.equal(attaches[0].signal.aborted, true);
  assert.equal(env.intervalCleared, true);
});

test("aborting stops the read and resolves without throwing", async () => {
  const controller = new AbortController();
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(stream) {
      stream.enqueue(
        encoder.encode(
          'data: {"revision":2,"threads":{"a":2}}\n\n' +
            'data: {"revision":3,"threads":{"a":3}}\n\n',
        ),
      );
      // A real fetch errors the response body when its request signal aborts.
      controller.signal.addEventListener(
        "abort",
        () => stream.error(new DOMException("Aborted", "AbortError")),
        { once: true },
      );
    },
  });
  installFetch(
    () =>
      new Response(body, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
  );

  const frames: RemoteHistoryRevision[] = [];
  const result = await watchChatRevisions({
    threadIds: ["a"],
    after: 1,
    signal: controller.signal,
    onFrame: (frame) => {
      frames.push(frame);
      controller.abort();
    },
  });

  assert.equal(result, "closed");
  assert.deepEqual(frames, [{ revision: 2, threads: { a: 2 } }]);
});
