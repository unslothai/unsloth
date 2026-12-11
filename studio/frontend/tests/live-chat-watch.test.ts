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
  // The connect deadline links the caller's signal by hand, so the fetch sees the linked
  // signal; it is live until the caller aborts or the deadline fires.
  assert.equal(seen[0].signal?.aborted, false);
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

test("a deterministic rejection (400 or 422) reports unsupported, so the caller stops retrying", async () => {
  for (const status of [400, 422]) {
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

test("the stream cap (429) is transient and resolves closed, so the caller retries", async () => {
  const seen = installFetch(() => new Response(null, { status: 429 }));

  const result = await watchChatRevisions({
    threadIds: ["a"],
    after: 1,
    signal: new AbortController().signal,
    onFrame: () => {},
  });

  assert.equal(result, "closed");
  assert.equal(seen.length, 1);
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

type FakeTimeout = {
  id: number;
  ms: number;
  listener: () => void;
  cleared: boolean;
};

type WatchEnv = {
  listeners: Map<string, () => void>;
  documentListeners: Map<string, () => void>;
  interval: (() => void) | null;
  intervalMs: number;
  intervalCleared: boolean;
  timeoutDelays: number[];
  timeouts: FakeTimeout[];
  setVisibility: (state: "visible" | "hidden") => void;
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

const watchCleanups: (() => void)[] = [];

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
    documentListeners: new Map(),
    interval: null,
    intervalMs: 0,
    intervalCleared: false,
    timeoutDelays: [],
    timeouts: [],
    setVisibility: () => {},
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
  const documentStub = {
    visibilityState: "visible",
    addEventListener: (type: string, listener: () => void) => {
      env.documentListeners.set(type, listener);
    },
    removeEventListener: (type: string) => {
      env.documentListeners.delete(type);
    },
  };
  globals.document = documentStub;
  env.setVisibility = (state) => {
    documentStub.visibilityState = state;
    env.documentListeners.get("visibilitychange")?.();
  };
  globalThis.setInterval = ((listener: () => void, ms?: number) => {
    env.interval = listener;
    env.intervalMs = Number(ms);
    return 1 as unknown as ReturnType<typeof setInterval>;
  }) as typeof setInterval;
  globalThis.clearInterval = (() => {
    env.intervalCleared = true;
  }) as typeof clearInterval;
  globalThis.setTimeout = ((listener: () => void, ms?: number) => {
    const id = env.timeouts.length + 1;
    env.timeoutDelays.push(Number(ms));
    env.timeouts.push({ id, ms: Number(ms), listener, cleared: false });
    return id as unknown as ReturnType<typeof setTimeout>;
  }) as typeof setTimeout;
  globalThis.clearTimeout = ((id: unknown) => {
    const timer = env.timeouts.find((entry) => entry.id === id);
    if (timer) timer.cleared = true;
  }) as typeof clearTimeout;
  return env;
}

function pendingTimeouts(env: WatchEnv, ms: number): FakeTimeout[] {
  return env.timeouts.filter((timer) => !timer.cleared && timer.ms === ms);
}

function fireTimeout(timer: FakeTimeout): void {
  timer.cleared = true;
  timer.listener();
}

function loadRemoteWatch() {
  const attaches: Attach[] = [];
  const polls = { count: 0 };
  const watched = new Set<unknown>();
  const ownWrites: {
    handler: ((write: unknown) => void) | null;
    notes: number;
  } = { handler: null, notes: 0 };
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
    noteOwnWrite: () => {
      ownWrites.notes += 1;
    },
  };
  const mod = loadWithStubs<RemoteWatchModule>(
    new URL("../src/features/chat/utils/remote-history-watch.ts", import.meta.url),
    {
      "../api/chat-api": {
        CHAT_HISTORY_UPDATED_EVENT: "chat-history-updated",
        getChatHistoryRevision: async () => null,
        subscribeOwnChatHistoryWrites: (handler: (write: unknown) => void) => {
          ownWrites.handler = handler;
          return () => {};
        },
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
  return { mod, attaches, polls, sync, ownWrites };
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

type ClockTimer = {
  id: number;
  due: number;
  ms: number;
  listener: () => void;
  cleared: boolean;
};

/** A controllable clock for the reader's per-read deadline, so 45 s passes instantly. */
function installClock() {
  let now = 0;
  let nextId = 1;
  const timers: ClockTimer[] = [];
  globalThis.setTimeout = ((listener: () => void, ms?: number) => {
    const msNumber = Number(ms ?? 0);
    const timer = {
      id: nextId++,
      due: now + msNumber,
      ms: msNumber,
      listener,
      cleared: false,
    };
    timers.push(timer);
    return timer.id as unknown as ReturnType<typeof setTimeout>;
  }) as typeof setTimeout;
  globalThis.clearTimeout = ((id: unknown) => {
    const timer = timers.find((entry) => entry.id === id);
    if (timer) timer.cleared = true;
  }) as typeof clearTimeout;
  return {
    pending: () => timers.filter((timer) => !timer.cleared),
    advance: (ms: number) => {
      now += ms;
      for (const timer of timers) {
        if (timer.cleared || timer.due > now) continue;
        timer.cleared = true;
        timer.listener();
      }
    },
  };
}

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

test("the watch hands the reader a 45 s read stall instead of timing liveness itself", async () => {
  const stalls: (number | undefined)[] = [];
  const api = loadWithStubs<ChatWatchApi>(
    new URL("../src/features/chat/api/chat-watch-api.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: (input: RequestInfo | URL, init?: RequestInit) =>
          globalThis.fetch(input, init),
      },
      "@/lib/sse-json-events": {
        // Inspect the argument: the reader must see raw chunks (keepalive comments
        // included), which a watch-level timer above the parser could never do.
        readSseJsonEvents: (_body: unknown, stallMs?: number) => {
          stalls.push(stallMs);
          return (async function* () {})();
        },
      },
    },
  );
  installFetch(() => sseResponse([]));

  const result = await api.watchChatRevisions({
    threadIds: ["a"],
    after: 0,
    signal: new AbortController().signal,
    onFrame: () => {},
  });

  assert.equal(result, "closed");
  assert.deepEqual(
    stalls,
    [45_000],
    "the reader did not receive the 45 s stall, so a dead socket has no deadline",
  );
});

test("detaching aborts the open stream, clears the interval, and never retries", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  const unwatch = watch(mod, { threadId: () => "a" });

  unwatch();
  assert.equal(attaches[0].signal.aborted, true);
  assert.equal(env.intervalCleared, true);

  attaches[0].resolve("closed");
  await settle();
  assert.equal(
    pendingTimeouts(env, 15_000).length,
    0,
    "a stream we aborted was retried",
  );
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

test(
  "a keepalive-only chunk stream stays alive, and only real silence ends the watch",
  { timeout: 5_000 },
  async () => {
    const clock = installClock();
    let pending!: ReadableStreamDefaultController<Uint8Array>;
    const body = new ReadableStream<Uint8Array>({
      start(stream) {
        pending = stream;
      },
    });
    installFetch(
      () =>
        new Response(body, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        }),
    );
    const encoder = new TextEncoder();
    const frames: RemoteHistoryRevision[] = [];
    let settledWith: "closed" | "unsupported" | null = null;
    const watchDone = watchChatRevisions({
      threadIds: ["a"],
      after: 0,
      signal: new AbortController().signal,
      onFrame: (frame) => frames.push(frame),
    }).then((result) => {
      settledWith = result;
      return result;
    });

    // 160 s of keepalives, each one well inside the 45 s deadline: no stall may fire.
    for (let i = 0; i < 4; i += 1) {
      await settle();
      clock.advance(40_000);
      pending.enqueue(encoder.encode(": keep-alive\n\n"));
      await settle();
    }
    assert.equal(settledWith, null, "an idle but live stream was ended");
    assert.deepEqual(frames, [], "a keepalive comment became a data frame");
    const armed = clock.pending();
    assert.equal(armed.length, 1, "the read left no fresh stall armed");
    assert.equal(armed[0].ms, 45_000);

    // Real silence: the reader's own deadline ends the stream, which drives the reconnect.
    clock.advance(45_000);
    assert.equal(await watchDone, "closed");
    assert.equal(
      frames.length,
      0,
      "ending a keepalive-only stream fabricated a frame",
    );
  },
);

test("a fetch that never delivers headers ends the watch at the connect deadline", async () => {
  const clock = installClock();
  const forwarded: AbortSignal[] = [];
  globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) => {
    const signal = init?.signal;
    assert.ok(signal);
    forwarded.push(signal);
    // A buffering proxy: the connection is accepted, but headers never arrive.
    return new Promise<Response>((_resolve, reject) => {
      signal.addEventListener(
        "abort",
        () => reject(new DOMException("Aborted", "AbortError")),
        { once: true },
      );
    });
  }) as typeof fetch;

  let settledWith: "closed" | "unsupported" | null = null;
  const done = watchChatRevisions({
    threadIds: ["a"],
    after: 0,
    signal: new AbortController().signal,
    onFrame: () => {},
  }).then((result) => {
    settledWith = result;
    return result;
  });

  await settle();
  assert.equal(settledWith, null, "the watch settled before any deadline fired");
  assert.equal(forwarded.length, 1);
  assert.equal(forwarded[0].aborted, false);
  assert.deepEqual(
    clock.pending().map((timer) => timer.ms),
    [45_000],
    "the connect phase armed no deadline",
  );

  clock.advance(45_000);
  assert.equal(await done, "closed");
});

test("the caller's signal aborts an unresponsive connect immediately", async () => {
  const clock = installClock();
  const controller = new AbortController();
  let forwarded: AbortSignal | null | undefined;
  globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) => {
    forwarded = init?.signal;
    return new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener(
        "abort",
        () => reject(new DOMException("Aborted", "AbortError")),
        { once: true },
      );
    });
  }) as typeof fetch;

  const done = watchChatRevisions({
    threadIds: ["a"],
    after: 0,
    signal: controller.signal,
    onFrame: () => {},
  });

  await settle();
  const signal = forwarded;
  assert.ok(signal);
  assert.equal(signal.aborted, false);

  controller.abort();
  assert.equal(signal.aborted, true, "the caller's abort did not reach the fetch");
  assert.equal(await done, "closed");
  assert.deepEqual(
    clock.pending(),
    [],
    "the connect timer outlived the fetch it guarded",
  );
});

test("detaching after headers aborts the open body instead of waiting out the stall", { timeout: 5_000 }, async () => {
  const clock = installClock();
  const controller = new AbortController();
  let pending!: ReadableStreamDefaultController<Uint8Array>;
  let requestSignal: AbortSignal | undefined;
  const body = new ReadableStream<Uint8Array>({
    start(stream) {
      pending = stream;
    },
  });
  installFetch((request) => {
    requestSignal = request.signal ?? undefined;
    // A real fetch errors an open body when its request signal aborts.
    request.signal?.addEventListener(
      "abort",
      () => pending.error(new DOMException("Aborted", "AbortError")),
      { once: true },
    );
    return new Response(body, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  });

  const done = watchChatRevisions({
    threadIds: ["a"],
    after: 0,
    signal: controller.signal,
    onFrame: () => {},
  });

  await settle();
  // Only the reader's stall is left: the connect deadline was cleared at the headers.
  assert.deepEqual(
    clock.pending().map((timer) => timer.ms),
    [45_000],
  );

  controller.abort();
  // Fails fast if the caller link were released with the connect timer: without it
  // the request signal never aborts and the stream never settles.
  assert.equal(requestSignal?.aborted, true);
  assert.equal(await done, "closed");
  assert.deepEqual(clock.pending(), [], "the read stall outlived the aborted body");
});

test("a non-ok response has its body cancelled, not just 404 and 405", async () => {
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>({
    start(stream) {
      stream.enqueue(new TextEncoder().encode("error"));
    },
    cancel() {
      cancelled = true;
    },
  });
  installFetch(() => new Response(body, { status: 500 }));

  const result = await watchChatRevisions({
    threadIds: ["a"],
    after: 1,
    signal: new AbortController().signal,
    onFrame: () => {},
  });

  assert.equal(result, "closed");
  assert.equal(cancelled, true);
});

test("a frame arriving after detach does not poll", () => {
  installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  const unwatch = watch(mod, { threadId: () => "a" });

  const before = polls.count;
  unwatch();
  attaches[0].onFrame({ revision: 2, threads: { a: 2 } });

  assert.equal(polls.count, before, "a detached frame still ran a poll");
  assert.equal(attaches.length, 1);
});

test("an interval tick with a live stream does not attach again", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  env.interval?.();
  await settle();

  assert.equal(attaches.length, 1);
});

test("the watch itself arms no liveness timer, even across frames", () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  assert.deepEqual(
    env.timeoutDelays,
    [],
    "a watch-level stall timer is back above the parser",
  );
  attaches[0].onFrame({ revision: 2, threads: { a: 2 } });
  assert.deepEqual(
    env.timeoutDelays,
    [],
    "a frame armed a watch-level stall, which keepalives cannot reset",
  );
});

test("the own-write subscription receives the sync's noteOwnWrite", () => {
  installDom();
  const { mod, ownWrites, sync } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  ownWrites.handler?.({
    threadId: "a",
    thread: [1, 2],
    history: [1, 2],
  });
  assert.equal(ownWrites.notes, 1);
  assert.equal(ownWrites.handler, sync.noteOwnWrite);
});

test("a watch started while the tab is hidden attaches nothing until it shows", async () => {
  const env = installDom();
  // The tab is already hidden when the component mounts and registers its watcher.
  env.setVisibility("hidden");
  const { mod, attaches, polls } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  assert.equal(attaches.length, 0, "a hidden start attached a stream");
  assert.equal(polls.count, 1, "the hidden start still took its baseline poll");

  env.interval?.();
  await settle();
  assert.equal(attaches.length, 0, "an interval tick attached while hidden");

  env.setVisibility("visible");
  await settle();
  assert.equal(attaches.length, 1, "showing the tab did not attach the stream");
  assert.deepEqual(attaches[0].threadIds, ["a"]);
});

test("hiding the tab stops the stream; showing it resumes from the last frame", async () => {
  const env = installDom();
  const { mod, attaches, polls } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });
  attaches[0].onFrame({ revision: 5, threads: { a: 5 } });

  env.setVisibility("hidden");
  assert.equal(attaches[0].signal.aborted, true);
  assert.equal(pendingTimeouts(env, 15_000).length, 0);

  // A real aborted stream still settles; it must not schedule a reconnect.
  attaches[0].resolve("closed");
  await settle();
  assert.equal(pendingTimeouts(env, 15_000).length, 0);

  const before = polls.count;
  env.interval?.();
  await settle();
  assert.equal(attaches.length, 1, "a hidden tab reattached");
  assert.equal(polls.count, before + 1);

  env.setVisibility("visible");
  await settle();
  assert.equal(attaches.length, 2);
  assert.deepEqual(attaches[1].threadIds, ["a"]);
  assert.equal(attaches[1].after, 5, "the resume did not use the last frame");
  assert.equal(polls.count, before + 2);
});

test("the reconnect backoff doubles to a minute and resets on a frame", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  const closeAndWait = async (attach: Attach, ms: number) => {
    attach.resolve("closed");
    await settle();
    const timers = pendingTimeouts(env, ms);
    assert.equal(timers.length, 1, `no ${ms} ms retry`);
    fireTimeout(timers[0]);
    await settle();
  };

  await closeAndWait(attaches[0], 15_000);
  assert.equal(attaches.length, 2);
  await closeAndWait(attaches[1], 30_000);
  assert.equal(attaches.length, 3);
  await closeAndWait(attaches[2], 60_000);
  assert.equal(attaches.length, 4);
  await closeAndWait(attaches[3], 60_000);
  assert.equal(attaches.length, 5);

  attaches[4].onFrame({ revision: 1, threads: { a: 1 } });
  attaches[4].resolve("closed");
  await settle();
  assert.equal(
    pendingTimeouts(env, 15_000).length,
    1,
    "a frame did not reset the backoff",
  );
});

test("a superseded stream settling later leaves the new stream attached", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  let open = "a";
  watch(mod, { threadId: () => open });

  open = "b";
  env.interval?.();
  await settle();

  assert.equal(attaches.length, 2);
  assert.ok(attaches[0].signal.aborted, "the old stream outlived its ids");

  // The superseded promise settles only now, after the new stream is attached.
  attaches[0].resolve("closed");
  await settle();

  assert.equal(
    attaches[1].signal.aborted,
    false,
    "the stale settle aborted the new stream",
  );
  assert.equal(
    pendingTimeouts(env, 15_000).length,
    0,
    "the stale settle scheduled a reconnect",
  );
  assert.equal(attaches.length, 2, "the stale settle attached another stream");
});

test("detaching clears a pending retry, so it never reattaches", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  const unwatch = watch(mod, { threadId: () => "a" });

  attaches[0].resolve("closed");
  await settle();
  const [retry] = pendingTimeouts(env, 15_000);
  assert.ok(retry, "the closed stream armed no retry");

  unwatch();
  assert.equal(retry.cleared, true, "detach left the retry armed");

  // A real clock only fires a timer that is still armed.
  if (!retry.cleared) fireTimeout(retry);
  await settle();
  assert.equal(attaches.length, 1, "a detached retry attached a stream");
});

test("a changed id set clears a pending retry and attaches immediately", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  let open = "a";
  watch(mod, { threadId: () => open });

  attaches[0].resolve("closed");
  await settle();
  const [retry] = pendingTimeouts(env, 15_000);
  assert.ok(retry, "the closed stream armed no retry");

  open = "b";
  env.interval?.();
  await settle();

  assert.equal(retry.cleared, true, "the new id set kept the pending retry");
  assert.equal(attaches.length, 2, "the new id set waited out the retry");
  assert.deepEqual(attaches[1].threadIds, ["b"]);
  assert.equal(attaches[1].after, 0);
});

test("a visible resume restarts the backoff instead of keeping the hidden ceiling", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  watch(mod, { threadId: () => "a" });

  // Climb to a 30 s delay, then let the next close arm a 60 s retry.
  for (const ms of [15_000, 30_000]) {
    const attach = attaches.at(-1);
    assert.ok(attach);
    attach.resolve("closed");
    await settle();
    const [timer] = pendingTimeouts(env, ms);
    assert.ok(timer, `no ${ms} ms retry`);
    fireTimeout(timer);
    await settle();
  }
  const climbed = attaches.at(-1);
  assert.ok(climbed);
  climbed.resolve("closed");
  await settle();
  assert.equal(pendingTimeouts(env, 60_000).length, 1);

  env.setVisibility("hidden");
  assert.equal(pendingTimeouts(env, 60_000).length, 0, "hide kept the retry");
  env.setVisibility("visible");
  await settle();
  assert.equal(attaches.length, 4);

  const resumed = attaches.at(-1);
  assert.ok(resumed);
  resumed.resolve("closed");
  await settle();
  assert.equal(
    pendingTimeouts(env, 15_000).length,
    1,
    "the resume carried the hidden 60 s ceiling",
  );
  assert.equal(pendingTimeouts(env, 60_000).length, 0);
});

test("a fresh id set on a retained ceiling retries at the base delay", async () => {
  const env = installDom();
  const { mod, attaches } = loadRemoteWatch();
  let open = "a";
  watch(mod, { threadId: () => open });

  for (const ms of [15_000, 30_000, 60_000]) {
    const attach = attaches.at(-1);
    assert.ok(attach);
    attach.resolve("closed");
    await settle();
    const [timer] = pendingTimeouts(env, ms);
    assert.ok(timer, `no ${ms} ms retry`);
    fireTimeout(timer);
    await settle();
  }
  // The live stream reattached from a 60 s retry, so its ceiling is retained.
  open = "b";
  env.interval?.();
  await settle();
  assert.equal(attaches.length, 5);

  attaches[4].resolve("closed");
  await settle();
  assert.equal(
    pendingTimeouts(env, 15_000).length,
    1,
    "the new id set inherited the 60 s ceiling",
  );
  assert.equal(pendingTimeouts(env, 60_000).length, 0);
});
