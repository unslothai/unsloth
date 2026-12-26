// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LivePageChanges, LivePageRow, LivePageSaveFailure } from "../src/features/chat/api/live-pages-api.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const ROW: LivePageRow = { messageId: "m 1", pageKey: "k", startMark: false, height: 90, data: { best: "7" } };

function load(answer: () => Promise<Response> | Response, reserve: (() => void) | null = () => undefined) {
  const requests: { url: string; init: RequestInit }[] = [];
  const api = loadWithStubs<{
    readLivePages: (threadId: string) => Promise<LivePageRow[] | null>;
    saveLivePage: (
      threadId: string,
      messageId: string,
      pageKey: string,
      changes: LivePageChanges,
      options?: { keepalive?: boolean },
    ) => Promise<LivePageRow | LivePageSaveFailure>;
  }>(new URL("../src/features/chat/api/live-pages-api.ts", import.meta.url), {
    "@/features/auth": {
      authFetch: async (url: string, init: RequestInit) => {
        requests.push({ url, init });
        return answer();
      },
    },
    "@/lib/keepalive-budget": { reserveKeepaliveBody: () => reserve },
  });
  return { ...api, requests };
}

test("a chat's rows are read, a missing chat has none, and no answer is an error", async () => {
  const { readLivePages, requests } = load(() => Response.json({ pages: [ROW] }));
  assert.deepEqual(await readLivePages("c/1"), [ROW]);
  assert.equal(requests[0].url, "/api/chat/threads/c%2F1/live-pages");
  assert.equal(await load(() => new Response("{}", { status: 404 })).readLivePages("c"), null);
  await assert.rejects(load(() => new Response("", { status: 500 })).readLivePages("c"));
});

test("a save says why it failed", async () => {
  const save = (answer: () => Response) => load(answer).saveLivePage("c", "m", "k", { startMark: true });
  assert.deepEqual(await save(() => Response.json(ROW)), ROW);
  for (const [status, failure] of [
    [404, "notSaved"],
    [413, "tooLarge"],
    [422, "tooLarge"],
    [500, "noAnswer"],
    [401, "noAnswer"],
  ] as const) {
    assert.equal(await save(() => new Response("{}", { status })), failure);
  }
  assert.equal(await save(() => { throw new TypeError("offline"); }), "noAnswer");
  assert.equal(await save(() => new Response("not json")), "noAnswer");
});

test("only a save on closing takes from the browser's small limit for that, and gives it back", async () => {
  let given = 0;
  const { saveLivePage, requests } = load(() => Response.json(ROW), () => void (given += 1));
  await saveLivePage("c", "m 1", "k", { height: 90, data: { best: "7" } });
  assert.equal(given, 0);
  await saveLivePage("c", "m 1", "k", { startMark: false }, { keepalive: true });
  assert.equal(given, 1);
  assert.deepEqual(
    requests.map(({ url, init }) => [url, init.method, init.body, init.keepalive]),
    [
      ["/api/chat/threads/c/messages/m%201/live-pages/k", "PUT", '{"height":90,"data":{"best":"7"}}', false],
      ["/api/chat/threads/c/messages/m%201/live-pages/k", "PUT", '{"startMark":false}', true],
    ],
  );
  // With the limit used up an ordinary request may still get through.
  const full = load(() => Response.json(ROW), null);
  await full.saveLivePage("c", "m", "k", { startMark: false }, { keepalive: true });
  assert.equal(full.requests[0].init.keepalive, false);
});
