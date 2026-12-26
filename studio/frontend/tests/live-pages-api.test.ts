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
