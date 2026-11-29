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
    "@/lib/api-base": { apiUrl: (path: string) => `http://studio.test${path}` },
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

  const result = await watchChatRevisions({
    threadIds: ["a", "b"],
    after: 7,
    signal: new AbortController().signal,
    onFrame: (frame) => frames.push(frame),
  });

  assert.equal(result, "closed");
  assert.deepEqual(frames, [
    { revision: 8, threads: { a: 8, b: 3 } },
    { revision: 9, threads: { a: 9, b: 3 } },
  ]);
  assert.equal(seen.length, 1);
  const url = new URL(seen[0].url);
  assert.equal(url.origin + url.pathname, "http://studio.test/api/chat/watch");
  assert.deepEqual(url.searchParams.getAll("threadId"), ["a", "b"]);
  assert.equal(url.searchParams.get("after"), "7");
  assert.equal(seen[0].method, "POST");
  assert.equal(seen[0].headers.get("accept"), "text/event-stream");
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
