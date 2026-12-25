// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { mock } from "node:test";

import { open, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Feed = { results: { id: string }[]; isLoading: boolean };
type Options = { accessToken?: string; online: boolean; enabled: boolean; deviceType: string | null };

/** The hook as hub-page.tsx mounts it, with the Hub answering from `replies` (an Error rejects). */
function feedView(options: Options, replies: (unknown[] | Error)[], cached?: { results: unknown[]; fresh: boolean }) {
  const requests: { accessToken?: string; signal: AbortSignal; pageSize: number }[] = [];
  const store = zustandCreate((set, get) => ({
    channels: cached ? { "unsloth-trending": cached } : {},
    tokenFingerprint: "hf::anon",
    setChannelEntry: (id: string, results: unknown[], tokenFingerprint: string) =>
      set({ tokenFingerprint, channels: { ...get().channels, [id]: { results, fresh: true } } }),
    clearForToken: (tokenFingerprint: string) => set({ tokenFingerprint, channels: {} }),
  }));
  const { useHubFeed } = loadWithStubs<{ useHubFeed: (options: Options) => Feed }>(
    new URL("../src/features/hub/hooks/use-hub-feed.ts", import.meta.url),
    {
      react,
      "@/lib/hf-endpoint": { useHfEndpoint: () => "hf" },
      "../lib/channels": { findChannel: () => ({ owner: "unsloth", tags: ["gguf"], sort: "trendingScore" }) },
      "../stores/hub-feed-store": {
        feedIdentity: (endpoint: string, token?: string) => `${endpoint}::${token ?? "anon"}`,
        isChannelEntryFresh: (entry?: { fresh: boolean }) => entry?.fresh === true,
        useHubFeedStore: store,
      },
      "./use-hub-model-search": {
        fetchChannelFirstPage: async (request: (typeof requests)[number]) => {
          requests.push(request);
          const reply = replies.shift() ?? [];
          if (reply instanceof Error) throw reply;
          return { results: reply };
        },
      },
    },
  );
  const view = open(() => ({ type: "Feed", props: useHubFeed(options) }));
  return { ...view, requests, feed: () => view.find("Feed")[0].props as Feed };
}

test("the first page is asked for once and then shown", async () => {
  const view = feedView({ online: true, enabled: true, deviceType: null }, [[{ id: "a" }]]);
  await view.settle();
  assert.deepEqual(view.feed(), { results: [{ id: "a" }], isLoading: false });
  await view.settle();
  assert.equal(view.requests.length, 1);
  assert.equal(view.requests[0].pageSize, 24);
});

test("a fresh cached page asks for nothing, a stale one stays on screen while it refreshes", async () => {
  const fresh = feedView({ online: true, enabled: true, deviceType: null }, [], { results: [{ id: "a" }], fresh: true });
  await fresh.settle();
  assert.equal(fresh.requests.length, 0);
  const stale = feedView({ online: true, enabled: true, deviceType: null }, [[]], { results: [{ id: "a" }], fresh: false });
  await stale.settle();
  assert.equal(stale.requests.length, 1);
  assert.deepEqual(stale.feed(), { results: [{ id: "a" }], isLoading: false });
});

test("a failed page is retried five times, loading all the while, then given up", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const view = feedView({ online: true, enabled: true, deviceType: null }, Array.from({ length: 9 }, () => new Error("503")));
    await view.settle();
    for (let sent = 1; sent <= 5; sent += 1) {
      assert.equal(view.requests.length, sent);
      assert.equal(view.feed().isLoading, true);
      mock.timers.tick(15_000);
      await view.settle();
    }
    mock.timers.tick(60_000);
    await view.settle();
    assert.equal(view.requests.length, 6);
    assert.equal(view.feed().isLoading, false);
  } finally {
    mock.timers.reset();
  }
});

test("going offline ends the retries, and coming back or another token starts over", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const options: Options = { online: true, enabled: true, deviceType: null };
    const view = feedView(options, [new Error("reset"), [{ id: "b" }], [{ id: "c" }]]);
    await view.settle();
    options.online = false;
    await view.settle();
    assert.equal(view.requests[0].signal.aborted, true);
    mock.timers.tick(60_000);
    await view.settle();
    assert.equal(view.requests.length, 1);
    options.online = true;
    await view.settle();
    assert.deepEqual(view.feed().results, [{ id: "b" }]);
    options.accessToken = "t";
    await view.settle();
    assert.deepEqual(view.requests.map((request) => request.accessToken), [undefined, undefined, "t"]);
    assert.deepEqual(view.feed().results, [{ id: "c" }]);
  } finally {
    mock.timers.reset();
  }
});
